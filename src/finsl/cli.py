"""Command-line interface: ``finsl <command>``.

Every command prints one JSON document to standard output (its report) and writes the same
document to ``--out`` where it has one, so scripts and agents can consume results without
parsing prose. Diagnostics go to standard error. ``finsl demo`` is the exception: it opens a
window and prints each recognised sign as a line of text.

Exit codes: 0 success, 1 the command ran but part of its work failed, 2 usage or input
format error, 3 a required input is missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .config import load_config, override
from .errors import (
    EXIT_FAILED,
    EXIT_OK,
    ConfigError,
    DataFormatError,
    FinslError,
    InputMissingError,
)
from .io_utils import read_json, write_json


def _emit(doc: Any, out: Path | None = None) -> None:
    if out is not None:
        write_json(out, doc)
    sys.stdout.write(json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2) + "\n")


def _err(msg: str) -> None:
    sys.stderr.write(msg + "\n")


# ------------------------------------------------------------------------------ import


def cmd_import_cfinsl(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data import folds as fold_rules
    from .data.cfinsl import CfinslImporter
    from .data.manifest import (
        FOLDS_NAME,
        MANIFEST_NAME,
        merge_source,
        read_manifest,
        record_source,
        write_manifest,
    )
    from .data.signbank import INDEX_NAME

    settings = override(
        cfg["cfinsl"],
        part=args.part,
        source_version=args.source_version,
        licence=args.licence,
        privacy_notice_url=args.privacy_notice,
        signer_map=args.signer_map,
    )
    root: Path = args.out
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / INDEX_NAME
    index = read_json(index_path) if index_path.is_file() else None
    importer = CfinslImporter(settings, index)
    rows, report = importer.run(args.eaf, args.video)
    manifest_path = root / MANIFEST_NAME
    existing = read_manifest(manifest_path) if manifest_path.is_file() else []
    merged = merge_source(existing, rows, {importer.source})
    links = fold_rules.load_links(root / FOLDS_NAME)
    existing_folds = None if args.reassign_folds else fold_rules.load_folds(root / FOLDS_NAME)
    folds = fold_rules.assign_folds(merged, existing_folds, links=links)
    fold_rules.apply_folds(merged, folds)
    write_manifest(manifest_path, merged)
    fold_rules.write_folds(root / FOLDS_NAME, folds, merged, links)
    warning = fold_rules.balance_warning(merged, folds)
    if warning:
        _err(f"finsl: warning: {warning}")
    record_source(
        root,
        importer.source,
        {
            "video_root": str(args.video.resolve()) if args.video else None,
            "eaf_root": str(args.eaf.resolve()),
        },
    )
    report["manifest_rows_total"] = len(merged)
    report["signers"] = len({r["signer_id"] for r in rows})
    write_json(root / f"import_report_{importer.source}.json", report)
    _emit(report, root / "import_report.json")
    return EXIT_OK


def cmd_folds_assign(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Reassign all folds from scratch by recording group and links (finsl.folds/2)."""
    from .data import folds as fold_rules
    from .data.manifest import FOLDS_NAME, MANIFEST_NAME, read_manifest, write_manifest

    root: Path = args.root
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise InputMissingError(f"no manifest at {manifest_path}")
    rows = read_manifest(manifest_path)
    known = {r.get("signer_id") for r in rows if r.get("source") in fold_rules.CORPUS_SOURCES}
    links = [] if args.clear_links else fold_rules.load_links(root / FOLDS_NAME)
    links += [sorted({x.strip() for x in spec.split(",") if x.strip()}) for spec in args.link or []]
    for group in links:
        if len(group) < 2:
            raise ConfigError(f"a link needs at least two signer IDs: {group}")
        unknown = [x for x in group if x not in known]
        if unknown:
            raise ConfigError(f"linked signers not in the manifest: {unknown}")
    folds = fold_rules.assign_folds(rows, None, links=links)
    fold_rules.apply_folds(rows, folds)
    write_manifest(manifest_path, rows)
    fold_rules.write_folds(root / FOLDS_NAME, folds, rows, links)
    warning = fold_rules.balance_warning(rows, folds)
    if warning:
        _err(f"finsl: warning: {warning}")
    _emit(read_json(root / FOLDS_NAME))
    return EXIT_OK


def cmd_import_signbank(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data import folds as fold_rules
    from .data.manifest import (
        FOLDS_NAME,
        MANIFEST_NAME,
        merge_source,
        read_manifest,
        record_source,
        write_manifest,
    )
    from .data.signbank import INDEX_NAME, DictionaryImporter

    settings = override(
        cfg["signbank"],
        source=args.source_name,
        source_version=args.source_version,
        licence=args.licence,
    )
    root: Path = args.out
    root.mkdir(parents=True, exist_ok=True)
    importer = DictionaryImporter(settings)
    rows, report, index = importer.run(args.source)
    manifest_path = root / MANIFEST_NAME
    existing = read_manifest(manifest_path) if manifest_path.is_file() else []
    merged = merge_source(existing, rows, {importer.source})
    folds = fold_rules.load_folds(root / FOLDS_NAME)
    fold_rules.apply_folds(merged, folds)
    write_manifest(manifest_path, merged)
    if importer.source == "signbank":
        write_json(root / INDEX_NAME, index)
    source = args.source.resolve()
    record_source(
        root, importer.source, {"video_root": str(source if source.is_dir() else source.parent)}
    )
    report["manifest_rows_total"] = len(merged)
    write_json(root / f"import_report_{importer.source}.json", report)
    _emit(report, root / "import_report.json")
    return EXIT_OK


# --------------------------------------------------------------------------- landmarks


def _video_resolver(manifest: Path, overrides: list[str]) -> Any:
    from .data.manifest import read_sources

    roots = {
        source: record.get("video_root") for source, record in read_sources(manifest.parent).items()
    }
    for item in overrides or []:
        if "=" not in item:
            raise FinslError(f"--video-root expects SOURCE=PATH, got {item!r}")
        source, path = item.split("=", 1)
        roots[source] = path

    def resolve(row: dict[str, Any]) -> Path | None:
        video_path = row.get("video_path")
        if not video_path:
            return None
        relative = Path(video_path)
        if relative.is_absolute():
            return relative
        root = roots.get(row["source"])
        if not root:
            return None
        # Lexical check, so a video root that is itself a symlink keeps working.
        base = Path(os.path.normpath(os.path.abspath(root)))
        full = Path(os.path.normpath(base / relative))
        if not full.is_relative_to(base):
            raise DataFormatError(
                f"{row.get('clip_id')}: video_path {video_path!r} points outside the "
                "source's video root"
            )
        return full

    return resolve


def cmd_landmarks_extract(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data.manifest import read_manifest
    from .landmarks.backends import make_backend
    from .landmarks.cache import extract_units, units_from_manifest

    settings = override(cfg["landmarks"], backend=args.backend, model_path=args.model)
    rows = read_manifest(args.manifest)
    if args.source:
        rows = [r for r in rows if r["source"] in set(args.source)]
    units, no_video = units_from_manifest(rows, _video_resolver(args.manifest, args.video_root))
    if args.limit:
        units = units[: args.limit]
    backend = make_backend(settings)
    summary = extract_units(
        units, args.cache, backend, force=args.force, progress=None if args.quiet else _err
    )
    summary["skipped_no_video"] = no_video
    _emit(summary, args.out)
    return EXIT_OK if summary["failed"] == 0 else EXIT_FAILED


def cmd_landmarks_fetch_model(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .landmarks.backends import HOLISTIC_MODEL_SHA256, fetch_model

    path = fetch_model(args.dest)
    _emit({"model_path": str(path), "sha256": HOLISTIC_MODEL_SHA256})
    return EXIT_OK


# ------------------------------------------------------------------------------- audit


def cmd_audit(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .audit import run_audit
    from .data.manifest import read_manifest

    settings = override(cfg["audit"], min_tokens=args.min_tokens, min_signers=args.min_signers)
    rows = read_manifest(args.manifest)
    report = run_audit(
        rows,
        cache_dir=args.cache,
        min_tokens=int(settings["min_tokens"]),
        min_signers=int(settings["min_signers"]),
        manifest_path=args.manifest,
        backend_name=args.backend or str(cfg["landmarks"]["backend"]),
        video_resolver=_video_resolver(args.manifest, []),
    )
    _emit(report, args.out)
    return EXIT_OK


# --------------------------------------------------------------------------- benchmark


def cmd_benchmark(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .benchmark import benchmark, machine_spec
    from .landmarks.backends import make_backend

    backend = make_backend(override(cfg["landmarks"], backend=args.backend, model_path=args.model))
    result = benchmark(backend, _benchmark_frames(args, args.frames))
    _emit({"machine": machine_spec(backend.version), "benchmark": result}, args.out)
    return EXIT_OK


def _benchmark_frames(args: argparse.Namespace, n: int) -> list[tuple[int, Any]]:
    from itertools import islice

    from .landmarks.video import iter_frames

    if args.video is not None:
        if not args.video.is_file():
            raise InputMissingError(f"video not found: {args.video}")
        return list(islice(iter_frames(args.video), n))
    import time

    import cv2

    cap = cv2.VideoCapture(int(args.camera))
    if not cap.isOpened():
        raise InputMissingError(f"camera {args.camera} cannot be opened")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    out: list[tuple[int, Any]] = []
    t0 = time.perf_counter()
    try:
        while len(out) < n:
            ok, bgr = cap.read()
            if not ok:
                break
            out.append(
                (int((time.perf_counter() - t0) * 1000), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            )
    finally:
        cap.release()
    return out


# ------------------------------------------------------------------------------- model


def _progress(args: argparse.Namespace) -> Any:
    return None if getattr(args, "quiet", False) else _err


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {text}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be positive, not {text}")
    return value


def _probability(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, not {text}")
    return value


def _one_or_more(text: str) -> float:
    value = float(text)
    if not value >= 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, not {text}")
    return value


def _inside_unit_interval(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"must be above 0 and below 1, not {text}")
    return value


# How far a stream store reaches before a signer's first token and after the last.
STREAM_MARGIN_MS = 2000


def cmd_model_store_cache(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data.manifest import read_manifest
    from .io_utils import sha256_file
    from .landmarks.cache import find_backend_meta
    from .model.store import build_cache_store

    model_cfg = cfg["model"]
    rows = read_manifest(args.manifest)
    backend = cfg["landmarks"]["backend"]
    metas = [b for b in find_backend_meta(args.cache) if b.get("name") == backend]
    if len(metas) != 1:
        raise DataFormatError(
            f"{args.cache}: expected landmarks of one {backend} configuration, found {len(metas)}"
        )
    if args.store_kind == "streams":
        from .model.store import build_stream_store

        doc = build_stream_store(
            rows,
            args.cache,
            args.out,
            fps=float(model_cfg["fps"]),
            margin_ms=STREAM_MARGIN_MS,
            backend_meta=metas[0],
            manifest_sha256=sha256_file(args.manifest),
            progress=_progress(args),
        )
        _emit(doc)
        return EXIT_OK
    doc = build_cache_store(
        rows,
        args.cache,
        args.out,
        kind=args.store_kind,
        fps=float(model_cfg["fps"]),
        # Context is for boundary jitter on corpus tokens; citation clips are cut exactly.
        context_ms=int(model_cfg["context_ms"]) if args.store_kind == "corpus" else 0,
        backend_meta=metas[0],
        manifest_sha256=sha256_file(args.manifest),
        progress=_progress(args),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_store_gislr(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import build_gislr_store, estimate_gislr_aspect, open_store

    model_cfg = cfg["model"]
    if args.aspect is not None:
        aspect: dict[str, Any] = {"aspect": args.aspect, "method": "given"}
    else:
        reference = open_store(args.reference_store)
        ratio = (reference.meta.get("report") or {}).get("face_ratio_median")
        if reference.meta.get("source_kind") != "corpus" or not ratio:
            raise DataFormatError(f"{args.reference_store}: corpus store without a face ratio")
        aspect = estimate_gislr_aspect(args.source, float(ratio))
        _err(f"GISLR image aspect (width/height) estimated as {aspect['aspect']}")
    doc = build_gislr_store(
        args.source,
        args.out,
        fps=float(model_cfg["fps"]),
        source_fps=float(model_cfg["gislr_source_fps"]),
        aspect=aspect,
        limit=args.limit,
        progress=_progress(args),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_store_letters(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .io_utils import sha256_file
    from .model.letters import build_letter_store
    from .model.tagger import load_tagger

    doc = build_letter_store(
        args.sessions,
        load_tagger(args.tagger),
        args.out,
        tagger_sha256=sha256_file(args.tagger),
        progress=_progress(args),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_letters(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .io_utils import write_json
    from .model.letters import check, fit_letters
    from .model.store import open_store
    from .model.train import resolve_device

    store = open_store(args.store)
    device = resolve_device(args.device)
    if args.letters_command == "check":
        doc = check(store, seeds=tuple(args.seed or [0, 1, 2]), device=device, log=_progress(args))
        if args.out is not None:
            write_json(args.out, doc)
    else:
        doc = fit_letters(store, args.out, seed=(args.seed or [0])[0], device=device)
    _emit(doc)
    return EXIT_OK


def cmd_model_pretrain(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import open_store
    from .model.train import load_train_config, pretrain

    train_cfg = load_train_config(args.train_config)
    doc = pretrain(open_store(args.store), train_cfg, args.out, seed=args.seed, log=_progress(args))
    _emit(doc)
    return EXIT_OK


def _vocabulary(args: argparse.Namespace) -> list[str]:
    from .model.train import vocabulary_from_audit

    vocab = vocabulary_from_audit(read_json(args.audit))
    if args.vocabulary_size is not None:
        vocab = vocab[: args.vocabulary_size]
    return vocab


def cmd_model_cv(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import open_store
    from .model.train import cross_validate, load_train_config

    train_cfg = load_train_config(args.train_config)
    corpus = open_store(args.store)
    vocab = _vocabulary(args)
    arms: dict[str, Path | None] = {}
    if not args.skip_scratch:
        arms["scratch"] = None
    if args.backbone is not None:
        if not args.backbone.is_file():
            raise InputMissingError(f"backbone not found: {args.backbone}")
        arms["pretrained"] = args.backbone
    if not arms:
        raise DataFormatError("nothing to run: --skip-scratch without --backbone")
    dictionary = open_store(args.dictionary_store) if args.dictionary_store else None
    citation = open_store(args.citation_store) if args.citation_store else None
    args.out.mkdir(parents=True, exist_ok=True)
    runs = cross_validate(
        corpus,
        vocab,
        train_cfg,
        args.out,
        seeds=args.seed or [0],
        arms=arms,
        dictionary=dictionary,
        citation=citation,
        folds=args.fold,
        log=_progress(args),
    )
    _emit({"schema": "finsl.cv-runs/1", "runs": runs})
    return EXIT_OK


def cmd_model_tagger(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from dataclasses import replace

    from .model.store import open_store
    from .model.tagger import TaggerConfig, fit_tagger

    tagger_cfg = TaggerConfig()
    if args.epochs is not None:
        tagger_cfg = replace(tagger_cfg, epochs=args.epochs)
    if args.begin is not None:
        tagger_cfg = replace(tagger_cfg, begin=args.begin)
    for name in ("hand_miss", "one_hand", "edge_cut"):
        if getattr(args, name) is not None:
            tagger_cfg = replace(tagger_cfg, **{name: getattr(args, name)})
    doc = fit_tagger(
        open_store(args.streams),
        tagger_cfg,
        args.out,
        seed=args.seed,
        holdout_fold=args.holdout_fold,
        dictionary=open_store(args.dictionary_store) if args.dictionary_store else None,
        log=_progress(args),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_fit(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from dataclasses import replace

    from .model.store import open_store
    from .model.train import fit, load_train_config

    train_cfg = load_train_config(args.train_config)
    if args.lr is not None:
        train_cfg = replace(train_cfg, lr=args.lr, lr_candidates=())
    if args.epochs is not None:
        train_cfg = replace(train_cfg, epochs=args.epochs)
    if args.background is not None:
        train_cfg = replace(train_cfg, background=args.background)
    if args.spot_windows:
        train_cfg = replace(train_cfg, spot_windows=True)
    if args.other_signs_only:
        train_cfg = replace(train_cfg, background_windows=False)
    if args.both_views:
        train_cfg = replace(train_cfg, both_views=True)
    if args.dictionary_repeat is not None:
        train_cfg = replace(train_cfg, dictionary_repeat=args.dictionary_repeat)
    if args.backbone is not None and not args.backbone.is_file():
        raise InputMissingError(f"backbone not found: {args.backbone}")
    audit = read_json(args.audit)
    glosses = {
        candidate["sign_id"]: candidate["gloss"] for candidate in audit.get("candidates") or []
    }
    doc = fit(
        open_store(args.store),
        _vocabulary(args),
        glosses,
        train_cfg,
        args.out,
        seed=args.seed,
        backbone=args.backbone,
        dictionary=open_store(args.dictionary_store) if args.dictionary_store else None,
        background_store=open_store(args.background_store) if args.background_store else None,
        aux_stores=[open_store(p) for p in args.aux_store or []],
        log=_progress(args),
    )
    _emit(doc)
    return EXIT_OK


def cmd_demo(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .demo import Guide, guide_items, outside_items, programme_items, run
    from .landmarks.backends import make_backend
    from .model.train import load_models
    from .stream import Recogniser, Spotter, TagRecogniser, replay

    model = load_models(args.model)
    settings: dict[str, Any] = {
        "hand": args.hand,
        "min_confidence": args.min_confidence,
        "prior_correction": not args.no_prior_correction,
    }
    recogniser: Recogniser | Spotter | TagRecogniser
    if args.tagger is not None:
        from .model.tagger import load_tagger

        if args.min_signing is not None:
            settings["min_signing"] = args.min_signing
        recogniser = TagRecogniser(
            model, load_tagger(args.tagger), single=args.single_signs, **settings
        )
    elif args.min_signing is not None:
        raise ConfigError("--min-signing goes with --tagger")
    else:
        # A model with a "no sign" class finds the signs itself; another needs them cut.
        recogniser = (Spotter if model.background else Recogniser)(model, **settings)
    if args.replay is not None:
        if args.guide is not None or args.log is not None:
            raise ConfigError("--replay goes with neither --guide nor --log")
        replay(recogniser, args.replay)
        return EXIT_OK
    if args.rescore is not None:
        from .model.spot import first_signs, sign_numbers
        from .testset import attempts, heard, pooled, rescore, round_size, summary

        if not isinstance(recogniser, TagRecogniser) or not recogniser.single:
            raise ConfigError("--rescore needs --tagger with --single-signs")
        if len({s.name for s in args.rescore}) != len(args.rescore):
            raise ConfigError("--rescore: a session is named twice")
        if args.strict_lead is not None and not args.strict:
            raise ConfigError("--strict-lead goes with --strict")
        allowed = None
        sign_of = sign_numbers(model.glosses)
        if args.vocabulary is not None:
            if args.vocabulary > max(sign_of) + 1:
                raise ConfigError(f"--vocabulary: the model has {max(sign_of) + 1} signs")
            allowed = first_signs(sign_of, args.vocabulary)
        sessions, counts = [], []
        for folder in args.rescore:
            header = folder / "session.json"
            if not header.is_file():
                raise InputMissingError(f"no test recording at {folder}")
            # The signer's hand is a fact of the session, not a setting to measure with.
            session = json.loads(header.read_text(encoding="utf-8"))
            hand = session["hand"]
            # A recogniser of its own for every session: it keeps what it has seen.
            again = {**settings, "hand": hand, "single": True, "top": 5}
            fresh = TagRecogniser(model, recogniser.tagger, **again)
            kept = None
            if args.probs is not None:
                args.probs.mkdir(parents=True, exist_ok=True)
                kept = args.probs / f"{folder.name}.npz"
            events, probs = rescore(folder, fresh, model.signs, model.glosses, kept)
            rows = attempts(events)
            doc = {
                "session": folder.name,
                "signer": session.get("signer"),
                "hand": hand,
                "summary": summary(rows, known=set(model.signs)),
            }
            if allowed is not None:
                size = round_size(session, rows)
                doc["heard"] = heard(
                    rows,
                    probs,
                    model.signs,
                    allowed,
                    args.min_confidence,
                    args.strict,
                    size,
                    sign_of,
                    args.strict_lead or 1.0,
                )
                counts.append(doc["heard"])
            sessions.append({**doc, "attempts": rows})
        out: dict[str, Any] = {"sessions": sessions, "min_signing": recogniser.min_signing}
        if allowed is not None:
            out["listening"] = {
                "vocabulary": args.vocabulary,
                "variants": [model.glosses[i] for i in allowed],
                "threshold": args.min_confidence,
                "strict": args.strict,
                "strict_lead": args.strict_lead or 1.0,
            }
            out["pooled"] = pooled(counts)
        _emit(out)
        return EXIT_OK
    if args.probs is not None or args.vocabulary is not None or args.strict:
        raise ConfigError("--probs, --vocabulary and --strict go with --rescore")
    if args.strict_lead is not None:
        raise ConfigError("--strict-lead goes with --rescore and --strict")
    guide = None
    # A test recording goes through the signs three times unless told otherwise, each time
    # in another order: one try per sign says little about a signer.
    rounds = args.rounds or (3 if args.record is not None else 1)
    if args.guide is not None and args.guide_file is not None:
        raise ConfigError("give the signs as --guide or as --guide-file, not both")
    if args.outside_file is not None and args.guide is None and args.guide_file is None:
        raise ConfigError("--outside-file goes with the signs of a guided test")
    outside: list[tuple[str, Path]] = []
    outside_ids: dict[str, str] = {}
    if args.guide is not None or args.guide_file is not None:
        from .testset import read_programme

        if args.videos is None:
            raise ConfigError("a guided test needs --videos, the folder of reference videos")
        if args.guide_file is not None:
            items = programme_items(model, read_programme(args.guide_file), args.videos)
        else:
            glosses = [g.strip() for g in args.guide.split(",") if g.strip()]
            items = guide_items(model, glosses, args.videos)
        if args.outside_file is not None:
            listed = read_programme(args.outside_file)
            outside, outside_ids = outside_items(model, listed, args.videos)
        # The signs outside the model come once, after the last round.
        guide = Guide(items * rounds + outside, outside=outside_ids)
    record = None
    if args.record is not None:
        from .model.tagger import SINGLE_PAUSE_MS
        from .testset import Recording, file_hashes, programme_seed, shuffled

        if guide is None or not (args.tagger and args.single_signs) or args.signer is None:
            raise ConfigError(
                "--record needs --signer, the signs (--guide or --guide-file) and --tagger "
                "with --single-signs"
            )
        if args.log is not None:
            raise ConfigError("--record stores no pictures: it does not go with --log")
        record = Recording(args.record, args.signer, {})
        seed = programme_seed(args.signer, record.number())
        # The outside signs in an order of their own too, drawn after the rounds'.
        guide = Guide(
            shuffled(items, rounds, seed) + shuffled(outside, 1, seed + 1), outside=outside_ids
        )
        assert isinstance(recogniser, TagRecogniser)
        recogniser.top = 5
        record.header = {
            "hand": args.hand,
            "min_confidence": args.min_confidence,
            "prior_correction": not args.no_prior_correction,
            "single_signs": True,
            "pause_ms": SINGLE_PAUSE_MS,
            "min_signing": recogniser.min_signing,
            "models": file_hashes(args.model),
            "tagger": file_hashes([args.tagger])[0],
            "programme_seed": seed,
            "rounds": rounds,
            "programme": [
                [model.signs[model.glosses.index(gloss)], gloss, video.name]
                for gloss, video in items
            ],
        }
        if outside:
            record.header["outside"] = [
                [outside_ids[gloss], gloss, video.name] for gloss, video in outside
            ]
    run(
        make_backend(cfg["landmarks"]),
        recogniser,
        camera=args.camera or 0,
        video=args.video,
        log=args.log,
        guide=guide,
        record=record,
    )
    return EXIT_OK


def cmd_letters(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .landmarks.backends import make_backend
    from .letters import LETTERS, Programme, Session, run
    from .testset import programme_seed, shuffled

    session = Session(args.out, args.signer, {}, hand=args.hand)
    seed = programme_seed(args.signer, session.number())
    session.header = {
        **session.header,
        "programme_seed": seed,
        "rounds": args.rounds,
        "programme": LETTERS,
    }
    programme = Programme(shuffled(LETTERS, args.rounds, seed))
    run(make_backend(cfg["landmarks"]), session, programme, camera=args.camera)
    return EXIT_OK


def cmd_model_summarise(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import open_store
    from .model.train import load_train_config, summarise

    config: dict[str, Any] = {"model": cfg["model"]}
    if args.train_config is not None:
        config["train"] = load_train_config(args.train_config).to_dict()
    doc = summarise(
        open_store(args.store),
        _vocabulary(args),
        args.out,
        seeds=args.seed or [0, 1, 2],
        config=config,
    )
    _emit(doc)
    return EXIT_OK


def cmd_schema(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .schemas_api import SCHEMA_FILES, load_schema

    if args.name is None:
        _emit(sorted(SCHEMA_FILES))
    elif args.name in SCHEMA_FILES:
        _emit(load_schema(args.name))
    else:
        raise ConfigError(f"unknown schema {args.name!r}; known: {sorted(SCHEMA_FILES)}")
    return EXIT_OK


# ------------------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finsl",
        description=(
            "FinSL recognition: data import, landmark extraction, model training and a live demo."
        ),
    )
    parser.add_argument("--version", action="version", version=f"finsl {__version__}")
    parser.add_argument(
        "--config", type=Path, help="YAML configuration file; command-line flags override it"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    import_cmd = commands.add_parser("import", help="import a corpus or dictionary into a manifest")
    importers = import_cmd.add_subparsers(dest="importer", required=True)
    cfinsl = importers.add_parser("cfinsl", help="CFinSL ELAN annotations and video")
    cfinsl.add_argument(
        "--eaf", type=Path, required=True, help="directory of .eaf files (searched recursively)"
    )
    cfinsl.add_argument(
        "--video", type=Path, help="directory of corpus videos (searched recursively)"
    )
    cfinsl.add_argument(
        "--out", type=Path, required=True, help="data root: manifest.jsonl, folds.json, reports"
    )
    cfinsl.add_argument("--part", choices=["p1", "p2"])
    cfinsl.add_argument("--source-version")
    cfinsl.add_argument("--licence")
    cfinsl.add_argument("--privacy-notice", help="URL of the project's published privacy notice")
    cfinsl.add_argument("--signer-map", help="CSV eaf_stem,participant,signer_id")
    cfinsl.add_argument(
        "--reassign-folds",
        action="store_true",
        help="assign every fold afresh instead of keeping folds.json (keeps its links)",
    )
    cfinsl.set_defaults(func=cmd_import_cfinsl)
    signbank = importers.add_parser(
        "signbank", help="dictionary export in finsl.dictionary-entry/1 JSON Lines"
    )
    signbank.add_argument("--source", type=Path, required=True, help="export file (.jsonl)")
    signbank.add_argument("--out", type=Path, required=True)
    signbank.add_argument("--source-name", choices=["signbank", "suvi", "spot"])
    signbank.add_argument("--source-version")
    signbank.add_argument("--licence")
    signbank.set_defaults(func=cmd_import_signbank)

    landmarks = commands.add_parser("landmarks", help="landmark extraction and cache")
    landmark_commands = landmarks.add_subparsers(dest="lm_command", required=True)
    extract = landmark_commands.add_parser(
        "extract", help="extract landmarks once per video into the cache"
    )
    extract.add_argument("--manifest", type=Path, required=True)
    extract.add_argument("--cache", type=Path, required=True)
    extract.add_argument("--backend", choices=["mediapipe-holistic", "synthetic"])
    extract.add_argument("--model", help="Holistic Landmarker .task file")
    extract.add_argument(
        "--video-root",
        action="append",
        metavar="SOURCE=PATH",
        help="override a source's video directory",
    )
    extract.add_argument("--source", action="append", help="only rows of this source (repeatable)")
    extract.add_argument("--limit", type=int, help="process at most N videos")
    extract.add_argument("--force", action="store_true", help="re-extract cached videos")
    extract.add_argument("--quiet", action="store_true")
    extract.add_argument("--out", type=Path, help="also write the summary here")
    extract.set_defaults(func=cmd_landmarks_extract)
    fetch_model = landmark_commands.add_parser(
        "fetch-model", help="download the pinned Holistic Landmarker model"
    )
    fetch_model.add_argument("--dest", type=Path)
    fetch_model.set_defaults(func=cmd_landmarks_fetch_model)

    audit = commands.add_parser("audit", help="data audit report")
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--cache", type=Path)
    audit.add_argument("--out", type=Path)
    audit.add_argument("--min-tokens", type=int)
    audit.add_argument("--min-signers", type=int)
    audit.add_argument(
        "--backend",
        choices=["mediapipe-holistic", "synthetic"],
        help="landmark backend to read from the cache (default: landmarks.backend in the config)",
    )
    audit.set_defaults(func=cmd_audit)

    bench = commands.add_parser(
        "benchmark", help="measure the speed of landmark extraction on this machine"
    )
    bench_input = bench.add_mutually_exclusive_group(required=True)
    bench_input.add_argument("--video", type=Path, help="video file to feed the backend")
    bench_input.add_argument("--camera", type=int, help="camera index to feed the backend")
    bench.add_argument(
        "--frames",
        type=_positive_int,
        default=300,
        help="frames to read (default 300); the first 10 warm the backend up and are not timed",
    )
    bench.add_argument("--backend", choices=["mediapipe-holistic", "synthetic"])
    bench.add_argument("--model", help="Holistic Landmarker .task file")
    bench.add_argument("--out", type=Path, help="also write the report here")
    bench.set_defaults(func=cmd_benchmark)

    model = commands.add_parser("model", help="feature stores, pretraining and cross-validation")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    store = model_commands.add_parser("store", help="featurise clips into a feature store")
    store_kinds = store.add_subparsers(dest="store_kind", required=True)
    for kind, helptext in (
        ("corpus", "corpus tokens with a Signbank ID, from the cache"),
        ("dictionary", "dictionary citation clips (training only), from the cache"),
        ("streams", "whole corpus recordings with their tokens, from the cache"),
    ):
        from_cache = store_kinds.add_parser(kind, help=helptext)
        from_cache.add_argument("--manifest", type=Path, required=True)
        from_cache.add_argument("--cache", type=Path, required=True)
        from_cache.add_argument("--out", type=Path, required=True, help="store directory")
        from_cache.add_argument("--quiet", action="store_true")
        from_cache.set_defaults(func=cmd_model_store_cache)
    gislr = store_kinds.add_parser("gislr", help="Google Isolated Sign Language Recognition files")
    gislr.add_argument("--source", type=Path, required=True, help="competition zip or directory")
    gislr.add_argument("--out", type=Path, required=True, help="store directory")
    aspect = gislr.add_mutually_exclusive_group(required=True)
    aspect.add_argument("--aspect", type=_positive_float, help="video width / height, if known")
    aspect.add_argument(
        "--reference-store",
        type=Path,
        help="corpus store whose face shape ratio is used to estimate the aspect",
    )
    gislr.add_argument("--limit", type=_positive_int, help="first N sequences only")
    gislr.add_argument("--quiet", action="store_true")
    gislr.set_defaults(func=cmd_model_store_gislr)
    letter_store = store_kinds.add_parser(
        "letters", help="letter samples recorded with the demo's capture mode"
    )
    letter_store.add_argument(
        "--sessions", type=Path, nargs="+", required=True, help="capture session folders"
    )
    letter_store.add_argument(
        "--tagger", type=Path, required=True, help="tagger.pt that cuts each letter"
    )
    letter_store.add_argument("--out", type=Path, required=True, help="store directory")
    letter_store.add_argument("--quiet", action="store_true")
    letter_store.set_defaults(func=cmd_model_store_letters)
    letters = model_commands.add_parser("letters", help="the classifier of fingerspelled letters")
    letters_commands = letters.add_subparsers(dest="letters_command", required=True)
    for name, helptext, out_help in (
        (
            "check",
            "leave each person out in turn and name their letters with a model of the others",
            "file for the report",
        ),
        ("fit", "train on every sample and save letters.pt", "directory for the model"),
    ):
        letters_cmd = letters_commands.add_parser(name, help=helptext)
        letters_cmd.add_argument("--store", type=Path, required=True, help="letter store")
        letters_cmd.add_argument("--out", type=Path, required=name == "fit", help=out_help)
        letters_cmd.add_argument(
            "--seed",
            type=_non_negative_int,
            action="append",
            help="repeatable for check (default 0, 1 and 2); fit takes the first (default 0)",
        )
        letters_cmd.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
        letters_cmd.add_argument("--quiet", action="store_true")
        letters_cmd.set_defaults(func=cmd_model_letters)
    pretrain = model_commands.add_parser(
        "pretrain", help="pretrain the backbone on a pretraining store"
    )
    pretrain.add_argument("--store", type=Path, required=True)
    pretrain.add_argument("--train-config", type=Path, help="YAML training settings")
    pretrain.add_argument("--seed", type=_non_negative_int, default=0)
    pretrain.add_argument("--out", type=Path, required=True)
    pretrain.add_argument("--quiet", action="store_true")
    pretrain.set_defaults(func=cmd_model_pretrain)
    for name, helptext, func in (
        ("cv", "cross-validation by signer, with and without pretraining", cmd_model_cv),
        ("summarise", "rebuild cv-results.json from finished runs", cmd_model_summarise),
    ):
        cv_parser = model_commands.add_parser(name, help=helptext)
        cv_parser.add_argument("--store", type=Path, required=True, help="corpus feature store")
        cv_parser.add_argument(
            "--audit", type=Path, required=True, help="finsl.audit/1 (candidates)"
        )
        cv_parser.add_argument(
            "--vocabulary-size", type=_positive_int, help="first N candidates (default all)"
        )
        cv_parser.add_argument("--out", type=Path, required=True)
        cv_parser.add_argument("--train-config", type=Path)
        cv_parser.add_argument(
            "--seed",
            type=_non_negative_int,
            action="append",
            help="repeatable; cv default 0, summarise default 0 1 2 (the expected seeds)",
        )
        if name == "cv":
            cv_parser.add_argument("--backbone", type=Path, help="pretrained backbone.pt")
            cv_parser.add_argument("--skip-scratch", action="store_true")
            cv_parser.add_argument(
                "--dictionary-store", type=Path, help="training-only citation clips"
            )
            cv_parser.add_argument(
                "--citation-store",
                type=Path,
                help="held-out citation clips that every run's model is also tested on",
            )
            cv_parser.add_argument("--fold", type=int, action="append", choices=range(5))
            cv_parser.add_argument("--quiet", action="store_true")
        cv_parser.set_defaults(func=func)

    fit = model_commands.add_parser(
        "fit", help="train one model on every fold and save it for recognition (finsl demo)"
    )
    fit.add_argument("--store", type=Path, required=True, help="corpus feature store")
    fit.add_argument("--audit", type=Path, required=True, help="finsl.audit/1 (candidates)")
    fit.add_argument(
        "--vocabulary-size", type=_positive_int, help="first N candidates (default all)"
    )
    fit.add_argument("--out", type=Path, required=True, help="directory for model.pt and fit.json")
    fit.add_argument("--train-config", type=Path)
    fit.add_argument("--lr", type=_positive_float, help="the rate cross-validation chose")
    fit.add_argument("--epochs", type=_positive_int)
    fit.add_argument("--seed", type=_non_negative_int, default=0)
    fit.add_argument("--backbone", type=Path, help="pretrained backbone.pt")
    fit.add_argument("--dictionary-store", type=Path, help="citation clips to train on as well")
    fit.add_argument(
        "--background",
        type=float,
        help='train a "no sign" class on this many examples per sign example (such as 1), '
        "so that the demo finds the signs itself",
    )
    fit.add_argument(
        "--background-store",
        type=Path,
        help="a corpus store of what is not a sign: a fixed share of such examples",
    )
    fit.add_argument(
        "--aux-store",
        type=Path,
        action="append",
        help="a second training task: a store of labelled single signs (such as another sign "
        "language) trained in the same batches through an output layer of its own, which is "
        "not saved with the model; repeatable",
    )
    fit.add_argument(
        "--spot-windows",
        action="store_true",
        help="with --background: cut training windows as the demo cuts the stream",
    )
    fit.add_argument(
        "--other-signs-only",
        action="store_true",
        help="with --background: the extra class is trained on whole signs outside the "
        "vocabulary only, for a classifier behind a tagger",
    )
    fit.add_argument(
        "--both-views",
        action="store_true",
        help="train on every clip as made and mirrored, so that recognition needs no "
        "decision about the signer's dominant hand",
    )
    fit.add_argument(
        "--dictionary-repeat",
        type=int,
        metavar="N",
        help="show each dictionary clip N times an epoch (signs made one at a time are "
        "few next to corpus tokens)",
    )
    fit.add_argument("--quiet", action="store_true")
    fit.set_defaults(func=cmd_model_fit)

    tagger = model_commands.add_parser(
        "tagger", help="train the model that finds where signs are in a stream (tagger.pt)"
    )
    tagger.add_argument("--streams", type=Path, required=True, help="stream store")
    tagger.add_argument("--out", type=Path, required=True)
    tagger.add_argument("--epochs", type=_positive_int)
    tagger.add_argument("--seed", type=_non_negative_int, default=0)
    tagger.add_argument(
        "--begin",
        type=_positive_float,
        help="begin probability above which a sign is split, saved with the tagger",
    )
    tagger.add_argument(
        "--holdout-fold",
        type=_non_negative_int,
        help="leave this fold's signers out of training and score the tagger on them",
    )
    tagger.add_argument(
        "--dictionary-store",
        type=Path,
        help="dictionary clips to train on as well: one sign between two rests",
    )
    tagger.add_argument(
        "--hand-miss",
        type=float,
        help="train with a hand lost for runs of frames, in up to this share of the frames",
    )
    tagger.add_argument(
        "--one-hand",
        type=float,
        help="train this share of the examples with one hand missing throughout",
    )
    tagger.add_argument(
        "--edge-cut",
        type=float,
        help="train this share of the examples as if the picture ended early, below or above",
    )
    tagger.add_argument("--quiet", action="store_true")
    tagger.set_defaults(func=cmd_model_tagger)

    demo = commands.add_parser(
        "demo", help="live recognition: camera, landmarks and the recognised sign in a window"
    )
    demo.add_argument(
        "--model",
        type=Path,
        required=True,
        nargs="+",
        help="model.pt from `finsl model fit`; several fits of one model (other seeds) are "
        "averaged, which gives fewer wrong answers",
    )
    demo.add_argument(
        "--tagger",
        type=Path,
        help="tagger.pt from `finsl model tagger`: it marks where the signs are in the "
        "stream and the model names each one",
    )
    demo.add_argument(
        "--single-signs",
        action="store_true",
        help="with --tagger: the signs come one at a time with a pause between them, so "
        "a sign is never split and ends after 0.6 s without signing",
    )
    demo_input = demo.add_mutually_exclusive_group()
    demo_input.add_argument("--camera", type=_non_negative_int, help="camera number (default 0)")
    demo_input.add_argument("--video", type=Path, help="a video file instead of the camera")
    demo_input.add_argument(
        "--replay",
        type=Path,
        help="a stream-NNN.npz saved with --log: report its signs again, without a window",
    )
    demo.add_argument(
        "--hand",
        choices=("auto", "right", "left"),
        default="right",
        help="the signer's dominant hand; auto takes the hand that moves more in each sign, "
        "which is wrong for about a third of signs",
    )
    demo.add_argument(
        "--min-confidence",
        type=_probability,
        default=0.5,
        help="show a sign only at this probability or more (default 0.5)",
    )
    demo.add_argument(
        "--min-signing",
        type=_inside_unit_interval,
        help="with --tagger: a frame belongs to a sign when the tagger's probability of a "
        "sign is above this (default 0.5); lower finds signs it is less sure of, such as "
        "signs whose hands leave the picture at the bottom, and cuts more movements that "
        "are no sign",
    )
    demo.add_argument(
        "--log",
        type=Path,
        metavar="DIR",
        help="save the landmarks and answer of every sign, and a picture of the window, here",
    )
    demo.add_argument(
        "--guide",
        metavar="GLOSS,GLOSS,...",
        help="guided test: show which sign to make, with its reference video, and score "
        "the answers",
    )
    demo.add_argument("--videos", type=Path, help="folder of Signbank reference videos (--guide)")
    demo.add_argument(
        "--rounds",
        type=_positive_int,
        help="times through the signs of a guided test (default 1, with --record 3)",
    )
    demo.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        help="keep the guided session as a test recording in DIR/<signer>-NNN: landmarks, "
        "prompts and cuts, no picture (personal data); the programme is in an order of "
        "the signer's own",
    )
    demo.add_argument("--signer", help="a code for the signer of --record, not a name")
    demo.add_argument(
        "--guide-file",
        type=Path,
        metavar="TSV",
        help="the signs of a guided test from a file instead of --guide: tab-separated "
        "with the columns sign_id, gloss, video (file name of the reference video)",
    )
    demo.add_argument(
        "--outside-file",
        type=Path,
        metavar="TSV",
        help="with the signs of a guided test: signs that are no sign of the model, in a "
        "file with the columns of --guide-file, each prompted once after the last round "
        "(with --record in an order of the signer's own); they test that nothing is "
        "answered",
    )
    demo.add_argument(
        "--probs",
        type=Path,
        metavar="DIR",
        help="with --rescore: also write the probability of every sign for every cut, as "
        "DIR/<session>.npz",
    )
    demo.add_argument(
        "--rescore",
        type=Path,
        nargs="+",
        metavar="SESSION",
        help="measure this model and tagger on session folders of --record: their "
        "landmarks are cut and named again against the recorded prompts",
    )
    demo.add_argument(
        "--vocabulary",
        type=_positive_int,
        metavar="N",
        help="with --rescore: also count answered and right prompts for a caller that "
        "listens for the model's first N signs (the variants of a sign count as one) and "
        "takes an answer at --min-confidence",
    )
    demo.add_argument(
        "--strict",
        action="store_true",
        help="with --vocabulary: no answer either when a sign outside the N leads",
    )
    demo.add_argument(
        "--strict-lead",
        type=_one_or_more,
        metavar="K",
        help="with --strict: the sign outside the N must be more than K times as likely as "
        "the best of the N (default 1: any lead counts)",
    )
    demo.add_argument(
        "--no-prior-correction",
        action="store_true",
        help="keep the model's bias towards signs that were frequent in training",
    )
    demo.set_defaults(func=cmd_demo)

    letters = commands.add_parser(
        "letters",
        help="record samples of the letters of the manual alphabet from one person at the "
        "camera, to train a letter recogniser",
    )
    letters.add_argument(
        "--out",
        type=Path,
        required=True,
        metavar="DIR",
        help="keep the session in DIR/<signer>-NNN: landmarks and prompts, no picture "
        "(personal data)",
    )
    letters.add_argument("--signer", required=True, help="a code for the person, not a name")
    letters.add_argument(
        "--hand",
        choices=["right", "left"],
        default="right",
        help="the hand the person makes the letters with (default right)",
    )
    letters.add_argument(
        "--rounds",
        type=_positive_int,
        default=3,
        help="times through the alphabet, each in another order (default 3)",
    )
    letters.add_argument(
        "--camera", type=_non_negative_int, default=0, help="camera number (default 0)"
    )
    letters.set_defaults(func=cmd_letters)

    folds = commands.add_parser("folds", help="cross-validation folds")
    folds_commands = folds.add_subparsers(dest="folds_command", required=True)
    assign = folds_commands.add_parser(
        "assign", help="reassign every fold by recording group (signers recorded together)"
    )
    assign.add_argument("--root", type=Path, required=True, help="data root with manifest.jsonl")
    assign.add_argument(
        "--link",
        action="append",
        metavar="ID,ID[,ID...]",
        help="signer IDs that may be the same person; kept in one fold (repeatable; added "
        "to the links already recorded in folds.json)",
    )
    assign.add_argument("--clear-links", action="store_true", help="drop the recorded links first")
    assign.set_defaults(func=cmd_folds_assign)

    schema = commands.add_parser("schema", help="print a packaged JSON Schema, or list them")
    schema.add_argument("name", nargs="?")
    schema.set_defaults(func=cmd_schema)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        return int(args.func(args, cfg))
    except FinslError as error:
        _err(f"finsl: error: {error}")
        return error.exit_code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
