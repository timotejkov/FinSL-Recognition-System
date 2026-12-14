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


def cmd_import_cfinsl(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data import folds as F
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

    c = override(
        cfg["cfinsl"],
        part=a.part,
        source_version=a.source_version,
        licence=a.licence,
        privacy_notice_url=a.privacy_notice,
        signer_map=a.signer_map,
    )
    root: Path = a.out
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / INDEX_NAME
    index = read_json(index_path) if index_path.is_file() else None
    importer = CfinslImporter(c, index)
    rows, report = importer.run(a.eaf, a.video)
    manifest_path = root / MANIFEST_NAME
    existing = read_manifest(manifest_path) if manifest_path.is_file() else []
    merged = merge_source(existing, rows, {importer.source})
    links = F.load_links(root / FOLDS_NAME)
    existing_folds = None if a.reassign_folds else F.load_folds(root / FOLDS_NAME)
    folds = F.assign_folds(merged, existing_folds, links=links)
    F.apply_folds(merged, folds)
    write_manifest(manifest_path, merged)
    F.write_folds(root / FOLDS_NAME, folds, merged, links)
    warning = F.balance_warning(merged, folds)
    if warning:
        _err(f"finsl: warning: {warning}")
    record_source(
        root,
        importer.source,
        {
            "video_root": str(a.video.resolve()) if a.video else None,
            "eaf_root": str(a.eaf.resolve()),
        },
    )
    report["manifest_rows_total"] = len(merged)
    report["signers"] = len({r["signer_id"] for r in rows})
    write_json(root / f"import_report_{importer.source}.json", report)
    _emit(report, root / "import_report.json")
    return EXIT_OK


def cmd_folds_assign(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    """Reassign all folds from scratch by recording group and links (finsl.folds/2)."""
    from .data import folds as F
    from .data.manifest import FOLDS_NAME, MANIFEST_NAME, read_manifest, write_manifest

    root: Path = a.root
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise InputMissingError(f"no manifest at {manifest_path}")
    rows = read_manifest(manifest_path)
    known = {r.get("signer_id") for r in rows if r.get("source") in F.CORPUS_SOURCES}
    links = [] if a.clear_links else F.load_links(root / FOLDS_NAME)
    links += [sorted({x.strip() for x in spec.split(",") if x.strip()}) for spec in a.link or []]
    for group in links:
        if len(group) < 2:
            raise ConfigError(f"a link needs at least two signer IDs: {group}")
        unknown = [x for x in group if x not in known]
        if unknown:
            raise ConfigError(f"linked signers not in the manifest: {unknown}")
    folds = F.assign_folds(rows, None, links=links)
    F.apply_folds(rows, folds)
    write_manifest(manifest_path, rows)
    F.write_folds(root / FOLDS_NAME, folds, rows, links)
    warning = F.balance_warning(rows, folds)
    if warning:
        _err(f"finsl: warning: {warning}")
    _emit(read_json(root / FOLDS_NAME))
    return EXIT_OK


def cmd_import_signbank(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data import folds as F
    from .data.manifest import (
        FOLDS_NAME,
        MANIFEST_NAME,
        merge_source,
        read_manifest,
        record_source,
        write_manifest,
    )
    from .data.signbank import INDEX_NAME, DictionaryImporter

    c = override(
        cfg["signbank"], source=a.source_name, source_version=a.source_version, licence=a.licence
    )
    root: Path = a.out
    root.mkdir(parents=True, exist_ok=True)
    importer = DictionaryImporter(c)
    rows, report, index = importer.run(a.source)
    manifest_path = root / MANIFEST_NAME
    existing = read_manifest(manifest_path) if manifest_path.is_file() else []
    merged = merge_source(existing, rows, {importer.source})
    folds = F.load_folds(root / FOLDS_NAME)
    F.apply_folds(merged, folds)
    write_manifest(manifest_path, merged)
    if importer.source == "signbank":
        write_json(root / INDEX_NAME, index)
    src = a.source.resolve()
    record_source(root, importer.source, {"video_root": str(src if src.is_dir() else src.parent)})
    report["manifest_rows_total"] = len(merged)
    write_json(root / f"import_report_{importer.source}.json", report)
    _emit(report, root / "import_report.json")
    return EXIT_OK


# --------------------------------------------------------------------------- landmarks


def _video_resolver(manifest: Path, overrides: list[str]) -> Any:
    from .data.manifest import read_sources

    roots = {k: v.get("video_root") for k, v in read_sources(manifest.parent).items()}
    for item in overrides or []:
        if "=" not in item:
            raise FinslError(f"--video-root expects SOURCE=PATH, got {item!r}")
        k, v = item.split("=", 1)
        roots[k] = v

    def resolve(row: dict[str, Any]) -> Path | None:
        vp = row.get("video_path")
        if not vp:
            return None
        p = Path(vp)
        if p.is_absolute():
            return p
        root = roots.get(row["source"])
        if not root:
            return None
        # Lexical check, so a video root that is itself a symlink keeps working.
        base = Path(os.path.normpath(os.path.abspath(root)))
        full = Path(os.path.normpath(base / p))
        if not full.is_relative_to(base):
            raise DataFormatError(
                f"{row.get('clip_id')}: video_path {vp!r} points outside the source's video root"
            )
        return full

    return resolve


def cmd_landmarks_extract(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data.manifest import read_manifest
    from .landmarks.backends import make_backend
    from .landmarks.cache import extract_units, units_from_manifest

    c = override(cfg["landmarks"], backend=a.backend, model_path=a.model)
    rows = read_manifest(a.manifest)
    if a.source:
        rows = [r for r in rows if r["source"] in set(a.source)]
    units, no_video = units_from_manifest(rows, _video_resolver(a.manifest, a.video_root))
    if a.limit:
        units = units[: a.limit]
    backend = make_backend(c)
    summary = extract_units(
        units, a.cache, backend, force=a.force, progress=None if a.quiet else _err
    )
    summary["skipped_no_video"] = no_video
    _emit(summary, a.out)
    return EXIT_OK if summary["failed"] == 0 else EXIT_FAILED


def cmd_landmarks_fetch_model(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .landmarks.backends import HOLISTIC_MODEL_SHA256, fetch_model

    path = fetch_model(a.dest)
    _emit({"model_path": str(path), "sha256": HOLISTIC_MODEL_SHA256})
    return EXIT_OK


# ------------------------------------------------------------------------------- audit


def cmd_audit(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .audit import run_audit
    from .data.manifest import read_manifest

    c = override(cfg["audit"], min_tokens=a.min_tokens, min_signers=a.min_signers)
    rows = read_manifest(a.manifest)
    report = run_audit(
        rows,
        cache_dir=a.cache,
        min_tokens=int(c["min_tokens"]),
        min_signers=int(c["min_signers"]),
        manifest_path=a.manifest,
        backend_name=a.backend or str(cfg["landmarks"]["backend"]),
        video_resolver=_video_resolver(a.manifest, []),
    )
    _emit(report, a.out)
    return EXIT_OK


# --------------------------------------------------------------------------- benchmark


def cmd_benchmark(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .benchmark import benchmark, machine_spec
    from .landmarks.backends import make_backend

    backend = make_backend(override(cfg["landmarks"], backend=a.backend, model_path=a.model))
    result = benchmark(backend, _benchmark_frames(a, a.frames))
    _emit({"machine": machine_spec(backend.version), "benchmark": result}, a.out)
    return EXIT_OK


def _benchmark_frames(a: argparse.Namespace, n: int) -> list[tuple[int, Any]]:
    from itertools import islice

    from .landmarks.video import iter_frames

    if a.video is not None:
        if not a.video.is_file():
            raise InputMissingError(f"video not found: {a.video}")
        return list(islice(iter_frames(a.video), n))
    import time

    import cv2

    cap = cv2.VideoCapture(int(a.camera))
    if not cap.isOpened():
        raise InputMissingError(f"camera {a.camera} cannot be opened")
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


def _progress(a: argparse.Namespace) -> Any:
    return None if getattr(a, "quiet", False) else _err


def _positive_int(text: str) -> int:
    v = int(text)
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text}")
    return v


def _non_negative_int(text: str) -> int:
    v = int(text)
    if v < 0:
        raise argparse.ArgumentTypeError(f"must not be negative: {text}")
    return v


def _positive_float(text: str) -> float:
    v = float(text)
    if not v > 0:
        raise argparse.ArgumentTypeError(f"must be positive, not {text}")
    return v


def _probability(text: str) -> float:
    v = float(text)
    if not 0 <= v <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, not {text}")
    return v


# How far a stream store reaches before a signer's first token and after the last.
STREAM_MARGIN_MS = 2000


def cmd_model_store_corpus(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .data.manifest import read_manifest
    from .io_utils import sha256_file
    from .landmarks.cache import find_backend_meta
    from .model.store import build_cache_store

    m = cfg["model"]
    rows = read_manifest(a.manifest)
    backend = cfg["landmarks"]["backend"]
    metas = [b for b in find_backend_meta(a.cache) if b.get("name") == backend]
    if len(metas) != 1:
        raise DataFormatError(
            f"{a.cache}: expected landmarks of one {backend} configuration, found {len(metas)}"
        )
    if a.store_kind == "streams":
        from .model.store import build_stream_store

        doc = build_stream_store(
            rows,
            a.cache,
            a.out,
            fps=float(m["fps"]),
            margin_ms=STREAM_MARGIN_MS,
            backend_meta=metas[0],
            manifest_sha256=sha256_file(a.manifest),
            progress=_progress(a),
        )
        _emit(doc)
        return EXIT_OK
    doc = build_cache_store(
        rows,
        a.cache,
        a.out,
        kind=a.store_kind,
        fps=float(m["fps"]),
        # Context is for boundary jitter on corpus tokens; citation clips are cut exactly.
        context_ms=int(m["context_ms"]) if a.store_kind == "corpus" else 0,
        backend_meta=metas[0],
        manifest_sha256=sha256_file(a.manifest),
        progress=_progress(a),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_store_gislr(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import build_gislr_store, estimate_gislr_aspect, open_store

    m = cfg["model"]
    if a.aspect is not None:
        aspect: dict[str, Any] = {"aspect": a.aspect, "method": "given"}
    else:
        ref = open_store(a.reference_store)
        ratio = (ref.meta.get("report") or {}).get("face_ratio_median")
        if ref.meta.get("source_kind") != "corpus" or not ratio:
            raise DataFormatError(f"{a.reference_store}: corpus store without a face ratio")
        aspect = estimate_gislr_aspect(a.source, float(ratio))
        _err(f"GISLR image aspect (width/height) estimated as {aspect['aspect']}")
    doc = build_gislr_store(
        a.source,
        a.out,
        fps=float(m["fps"]),
        source_fps=float(m["gislr_source_fps"]),
        aspect=aspect,
        limit=a.limit,
        progress=_progress(a),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_pretrain(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import open_store
    from .model.train import load_train_config, pretrain

    tc = load_train_config(a.train_config)
    doc = pretrain(open_store(a.store), tc, a.out, seed=a.seed, log=_progress(a))
    _emit(doc)
    return EXIT_OK


def _vocabulary(a: argparse.Namespace) -> list[str]:
    from .model.train import vocabulary_from_audit

    vocab = vocabulary_from_audit(read_json(a.audit))
    if a.vocabulary_size is not None:
        vocab = vocab[: a.vocabulary_size]
    return vocab


def cmd_model_cv(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import open_store
    from .model.train import cross_validate, load_train_config

    tc = load_train_config(a.train_config)
    corpus = open_store(a.store)
    vocab = _vocabulary(a)
    arms: dict[str, Path | None] = {}
    if not a.skip_scratch:
        arms["scratch"] = None
    if a.backbone is not None:
        if not a.backbone.is_file():
            raise InputMissingError(f"backbone not found: {a.backbone}")
        arms["pretrained"] = a.backbone
    if not arms:
        raise DataFormatError("nothing to run: --skip-scratch without --backbone")
    dictionary = open_store(a.dictionary_store) if a.dictionary_store else None
    citation = open_store(a.citation_store) if a.citation_store else None
    a.out.mkdir(parents=True, exist_ok=True)
    runs = cross_validate(
        corpus,
        vocab,
        tc,
        a.out,
        seeds=a.seed or [0],
        arms=arms,
        dictionary=dictionary,
        citation=citation,
        folds=a.fold,
        log=_progress(a),
    )
    _emit({"schema": "finsl.cv-runs/1", "runs": runs})
    return EXIT_OK


def cmd_model_tagger(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from dataclasses import replace

    from .model.store import open_store
    from .model.tagger import TaggerConfig, fit_tagger

    tc = TaggerConfig()
    if a.epochs is not None:
        tc = replace(tc, epochs=a.epochs)
    if a.begin is not None:
        tc = replace(tc, begin=a.begin)
    doc = fit_tagger(
        open_store(a.streams),
        tc,
        a.out,
        seed=a.seed,
        holdout_fold=a.holdout_fold,
        dictionary=open_store(a.dictionary_store) if a.dictionary_store else None,
        log=_progress(a),
    )
    _emit(doc)
    return EXIT_OK


def cmd_model_fit(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from dataclasses import replace

    from .model.store import open_store
    from .model.train import fit, load_train_config

    tc = load_train_config(a.train_config)
    if a.lr is not None:
        tc = replace(tc, lr=a.lr, lr_candidates=())
    if a.epochs is not None:
        tc = replace(tc, epochs=a.epochs)
    if a.background is not None:
        tc = replace(tc, background=a.background)
    if a.spot_windows:
        tc = replace(tc, spot_windows=True)
    if a.other_signs_only:
        tc = replace(tc, background_windows=False)
    if a.both_views:
        tc = replace(tc, both_views=True)
    if a.dictionary_repeat is not None:
        tc = replace(tc, dictionary_repeat=a.dictionary_repeat)
    if a.backbone is not None and not a.backbone.is_file():
        raise InputMissingError(f"backbone not found: {a.backbone}")
    audit = read_json(a.audit)
    glosses = {c["sign_id"]: c["gloss"] for c in audit.get("candidates") or []}
    doc = fit(
        open_store(a.store),
        _vocabulary(a),
        glosses,
        tc,
        a.out,
        seed=a.seed,
        backbone=a.backbone,
        dictionary=open_store(a.dictionary_store) if a.dictionary_store else None,
        background_store=open_store(a.background_store) if a.background_store else None,
        log=_progress(a),
    )
    _emit(doc)
    return EXIT_OK


def cmd_demo(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .demo import (
        Guide,
        Recogniser,
        Spotter,
        TagRecogniser,
        guide_items,
        programme_items,
        replay,
        run,
    )
    from .landmarks.backends import make_backend
    from .model.train import load_models

    model = load_models(a.model)
    settings: dict[str, Any] = {
        "hand": a.hand,
        "min_confidence": a.min_confidence,
        "prior_correction": not a.no_prior_correction,
    }
    recogniser: Recogniser | Spotter | TagRecogniser
    if a.tagger is not None:
        from .model.tagger import load_tagger

        recogniser = TagRecogniser(model, load_tagger(a.tagger), single=a.single_signs, **settings)
    else:
        # A model with a "no sign" class finds the signs itself; another needs them cut.
        recogniser = (Spotter if model.background else Recogniser)(model, **settings)
    if a.replay is not None:
        if a.guide is not None or a.log is not None:
            raise ConfigError("--replay goes with neither --guide nor --log")
        replay(recogniser, a.replay)
        return EXIT_OK
    if a.rescore is not None:
        from .testset import attempts, heard, pooled, rescore, summary

        if not isinstance(recogniser, TagRecogniser) or not recogniser.single:
            raise ConfigError("--rescore needs --tagger with --single-signs")
        if len({s.name for s in a.rescore}) != len(a.rescore):
            raise ConfigError("--rescore: a session is named twice")
        allowed = None
        if a.vocabulary is not None:
            if a.vocabulary > len(model.signs):
                raise ConfigError(f"--vocabulary: the model has {len(model.signs)} signs")
            allowed = list(range(a.vocabulary))
        sessions, counts = [], []
        for folder in a.rescore:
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
            if a.probs is not None:
                a.probs.mkdir(parents=True, exist_ok=True)
                kept = a.probs / f"{folder.name}.npz"
            events, probs = rescore(folder, fresh, model.signs, model.glosses, kept)
            rows = attempts(events)
            doc = {
                "session": folder.name,
                "signer": session.get("signer"),
                "hand": hand,
                "summary": summary(rows),
            }
            if allowed is not None:
                size = len(session["programme"]) if session.get("programme") else None
                doc["heard"] = heard(
                    rows, probs, model.signs, allowed, a.min_confidence, a.strict, size
                )
                counts.append(doc["heard"])
            sessions.append({**doc, "attempts": rows})
        out: dict[str, Any] = {"sessions": sessions}
        if allowed is not None:
            out["listening"] = {
                "vocabulary": a.vocabulary,
                "threshold": a.min_confidence,
                "strict": a.strict,
            }
            out["pooled"] = pooled(counts)
        _emit(out)
        return EXIT_OK
    if a.probs is not None or a.vocabulary is not None or a.strict:
        raise ConfigError("--probs, --vocabulary and --strict go with --rescore")
    guide = None
    # A test recording goes through the signs three times unless told otherwise, each time
    # in another order: one try per sign says little about a signer.
    rounds = a.rounds or (3 if a.record is not None else 1)
    if a.guide is not None and a.guide_file is not None:
        raise ConfigError("give the signs as --guide or as --guide-file, not both")
    if a.guide is not None or a.guide_file is not None:
        if a.videos is None:
            raise ConfigError("a guided test needs --videos, the folder of reference videos")
        if a.guide_file is not None:
            from .testset import read_programme

            items = programme_items(model, read_programme(a.guide_file), a.videos)
        else:
            glosses = [g.strip() for g in a.guide.split(",") if g.strip()]
            items = guide_items(model, glosses, a.videos)
        guide = Guide(items * rounds)
    record = None
    if a.record is not None:
        from .model.tagger import SINGLE_PAUSE_MS
        from .testset import Recording, file_hashes, programme_seed, shuffled

        if guide is None or not (a.tagger and a.single_signs) or a.signer is None:
            raise ConfigError(
                "--record needs --signer, the signs (--guide or --guide-file) and --tagger "
                "with --single-signs"
            )
        if a.log is not None:
            raise ConfigError("--record stores no pictures: it does not go with --log")
        record = Recording(a.record, a.signer, {})
        seed = programme_seed(a.signer, record.number())
        guide = Guide(shuffled(items, rounds, seed))
        assert isinstance(recogniser, TagRecogniser)
        recogniser.top = 5
        record.header = {
            "hand": a.hand,
            "min_confidence": a.min_confidence,
            "prior_correction": not a.no_prior_correction,
            "single_signs": True,
            "pause_ms": SINGLE_PAUSE_MS,
            "models": file_hashes(a.model),
            "tagger": file_hashes([a.tagger])[0],
            "programme_seed": seed,
            "rounds": rounds,
            "programme": [
                [model.signs[model.glosses.index(gloss)], gloss, video.name]
                for gloss, video in items
            ],
        }
    run(
        make_backend(cfg["landmarks"]),
        recogniser,
        camera=a.camera or 0,
        video=a.video,
        log=a.log,
        guide=guide,
        record=record,
    )
    return EXIT_OK


def cmd_model_summarise(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .model.store import open_store
    from .model.train import load_train_config, summarise

    config: dict[str, Any] = {"model": cfg["model"]}
    if a.train_config is not None:
        config["train"] = load_train_config(a.train_config).to_dict()
    doc = summarise(
        open_store(a.store),
        _vocabulary(a),
        a.out,
        seeds=a.seed or [0, 1, 2],
        config=config,
    )
    _emit(doc)
    return EXIT_OK


def cmd_schema(a: argparse.Namespace, cfg: dict[str, Any]) -> int:
    from .schemas_api import SCHEMA_FILES, load_schema

    if a.name is None:
        _emit(sorted(SCHEMA_FILES))
    else:
        _emit(load_schema(a.name))
    return EXIT_OK


# ------------------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="finsl",
        description="FinSL recognition: data import, landmark extraction, model training and a live demo.",
    )
    p.add_argument("--version", action="version", version=f"finsl {__version__}")
    p.add_argument(
        "--config", type=Path, help="YAML configuration file; command-line flags override it"
    )
    sub = p.add_subparsers(dest="command", required=True)

    imp = sub.add_parser("import", help="import a corpus or dictionary into a manifest")
    isub = imp.add_subparsers(dest="importer", required=True)
    c = isub.add_parser("cfinsl", help="CFinSL ELAN annotations and video")
    c.add_argument(
        "--eaf", type=Path, required=True, help="directory of .eaf files (searched recursively)"
    )
    c.add_argument("--video", type=Path, help="directory of corpus videos (searched recursively)")
    c.add_argument(
        "--out", type=Path, required=True, help="data root: manifest.jsonl, folds.json, reports"
    )
    c.add_argument("--part", choices=["p1", "p2"])
    c.add_argument("--source-version")
    c.add_argument("--licence")
    c.add_argument("--privacy-notice", help="URL of the project's published privacy notice")
    c.add_argument("--signer-map", help="CSV eaf_stem,participant,signer_id")
    c.add_argument(
        "--reassign-folds",
        action="store_true",
        help="assign every fold afresh instead of keeping folds.json (keeps its links)",
    )
    c.set_defaults(func=cmd_import_cfinsl)
    s = isub.add_parser("signbank", help="dictionary export in finsl.dictionary-entry/1 JSON Lines")
    s.add_argument("--source", type=Path, required=True, help="export file (.jsonl)")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--source-name", choices=["signbank", "suvi", "spot"])
    s.add_argument("--source-version")
    s.add_argument("--licence")
    s.set_defaults(func=cmd_import_signbank)

    lm = sub.add_parser("landmarks", help="landmark extraction and cache")
    lsub = lm.add_subparsers(dest="lm_command", required=True)
    e = lsub.add_parser("extract", help="extract landmarks once per video into the cache")
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--cache", type=Path, required=True)
    e.add_argument("--backend", choices=["mediapipe-holistic", "synthetic"])
    e.add_argument("--model", help="Holistic Landmarker .task file")
    e.add_argument(
        "--video-root",
        action="append",
        metavar="SOURCE=PATH",
        help="override a source's video directory",
    )
    e.add_argument("--source", action="append", help="only rows of this source (repeatable)")
    e.add_argument("--limit", type=int, help="process at most N videos")
    e.add_argument("--force", action="store_true", help="re-extract cached videos")
    e.add_argument("--quiet", action="store_true")
    e.add_argument("--out", type=Path, help="also write the summary here")
    e.set_defaults(func=cmd_landmarks_extract)
    fm = lsub.add_parser("fetch-model", help="download the pinned Holistic Landmarker model")
    fm.add_argument("--dest", type=Path)
    fm.set_defaults(func=cmd_landmarks_fetch_model)

    au = sub.add_parser("audit", help="data audit report")
    au.add_argument("--manifest", type=Path, required=True)
    au.add_argument("--cache", type=Path)
    au.add_argument("--out", type=Path)
    au.add_argument("--min-tokens", type=int)
    au.add_argument("--min-signers", type=int)
    au.add_argument(
        "--backend",
        choices=["mediapipe-holistic", "synthetic"],
        help="landmark backend to read from the cache (default: landmarks.backend in the config)",
    )
    au.set_defaults(func=cmd_audit)

    bm = sub.add_parser(
        "benchmark", help="measure the speed of landmark extraction on this machine"
    )
    bsrc = bm.add_mutually_exclusive_group(required=True)
    bsrc.add_argument("--video", type=Path, help="video file to feed the backend")
    bsrc.add_argument("--camera", type=int, help="camera index to feed the backend")
    bm.add_argument(
        "--frames",
        type=_positive_int,
        default=300,
        help="frames to read (default 300); the first 10 warm the backend up and are not timed",
    )
    bm.add_argument("--backend", choices=["mediapipe-holistic", "synthetic"])
    bm.add_argument("--model", help="Holistic Landmarker .task file")
    bm.add_argument("--out", type=Path, help="also write the report here")
    bm.set_defaults(func=cmd_benchmark)

    md = sub.add_parser("model", help="feature stores, pretraining and cross-validation")
    msub = md.add_subparsers(dest="model_command", required=True)
    st = msub.add_parser("store", help="featurise clips into a feature store")
    ssub = st.add_subparsers(dest="store_kind", required=True)
    for kind, helptext in (
        ("corpus", "corpus tokens with a Signbank ID, from the cache"),
        ("dictionary", "dictionary citation clips (training only), from the cache"),
        ("streams", "whole corpus recordings with their tokens, from the cache"),
    ):
        sc_ = ssub.add_parser(kind, help=helptext)
        sc_.add_argument("--manifest", type=Path, required=True)
        sc_.add_argument("--cache", type=Path, required=True)
        sc_.add_argument("--out", type=Path, required=True, help="store directory")
        sc_.add_argument("--quiet", action="store_true")
        sc_.set_defaults(func=cmd_model_store_corpus)
    sg = ssub.add_parser("gislr", help="Google Isolated Sign Language Recognition files")
    sg.add_argument("--source", type=Path, required=True, help="competition zip or directory")
    sg.add_argument("--out", type=Path, required=True, help="store directory")
    asp = sg.add_mutually_exclusive_group(required=True)
    asp.add_argument("--aspect", type=_positive_float, help="video width / height, if known")
    asp.add_argument(
        "--reference-store",
        type=Path,
        help="corpus store whose face shape ratio is used to estimate the aspect",
    )
    sg.add_argument("--limit", type=_positive_int, help="first N sequences only")
    sg.add_argument("--quiet", action="store_true")
    sg.set_defaults(func=cmd_model_store_gislr)
    pt = msub.add_parser("pretrain", help="pretrain the backbone on a pretraining store")
    pt.add_argument("--store", type=Path, required=True)
    pt.add_argument("--train-config", type=Path, help="YAML training settings")
    pt.add_argument("--seed", type=_non_negative_int, default=0)
    pt.add_argument("--out", type=Path, required=True)
    pt.add_argument("--quiet", action="store_true")
    pt.set_defaults(func=cmd_model_pretrain)
    for name, helptext, func in (
        ("cv", "cross-validation by signer, with and without pretraining", cmd_model_cv),
        ("summarise", "rebuild cv-results.json from finished runs", cmd_model_summarise),
    ):
        cv = msub.add_parser(name, help=helptext)
        cv.add_argument("--store", type=Path, required=True, help="corpus feature store")
        cv.add_argument("--audit", type=Path, required=True, help="finsl.audit/1 (candidates)")
        cv.add_argument(
            "--vocabulary-size", type=_positive_int, help="first N candidates (default all)"
        )
        cv.add_argument("--out", type=Path, required=True)
        cv.add_argument("--train-config", type=Path)
        cv.add_argument(
            "--seed",
            type=_non_negative_int,
            action="append",
            help="repeatable; cv default 0, summarise default 0 1 2 (the expected seeds)",
        )
        if name == "cv":
            cv.add_argument("--backbone", type=Path, help="pretrained backbone.pt")
            cv.add_argument("--skip-scratch", action="store_true")
            cv.add_argument("--dictionary-store", type=Path, help="training-only citation clips")
            cv.add_argument(
                "--citation-store",
                type=Path,
                help="held-out citation clips that every run's model is also tested on",
            )
            cv.add_argument("--fold", type=int, action="append", choices=range(5))
            cv.add_argument("--quiet", action="store_true")
        cv.set_defaults(func=func)

    ft = msub.add_parser(
        "fit", help="train one model on every fold and save it for recognition (finsl demo)"
    )
    ft.add_argument("--store", type=Path, required=True, help="corpus feature store")
    ft.add_argument("--audit", type=Path, required=True, help="finsl.audit/1 (candidates)")
    ft.add_argument(
        "--vocabulary-size", type=_positive_int, help="first N candidates (default all)"
    )
    ft.add_argument("--out", type=Path, required=True, help="directory for model.pt and fit.json")
    ft.add_argument("--train-config", type=Path)
    ft.add_argument("--lr", type=_positive_float, help="the rate cross-validation chose")
    ft.add_argument("--epochs", type=_positive_int)
    ft.add_argument("--seed", type=_non_negative_int, default=0)
    ft.add_argument("--backbone", type=Path, help="pretrained backbone.pt")
    ft.add_argument("--dictionary-store", type=Path, help="citation clips to train on as well")
    ft.add_argument(
        "--background",
        type=float,
        help='train a "no sign" class on this many examples per sign example (such as 1), '
        "so that the demo finds the signs itself",
    )
    ft.add_argument(
        "--background-store",
        type=Path,
        help="a corpus store of what is not a sign: a fixed share of such examples",
    )
    ft.add_argument(
        "--spot-windows",
        action="store_true",
        help="with --background: cut training windows as the demo cuts the stream",
    )
    ft.add_argument(
        "--other-signs-only",
        action="store_true",
        help="with --background: the extra class is trained on whole signs outside the "
        "vocabulary only, for a classifier behind a tagger",
    )
    ft.add_argument(
        "--both-views",
        action="store_true",
        help="train on every clip as made and mirrored, so that recognition needs no "
        "decision about the signer's dominant hand",
    )
    ft.add_argument(
        "--dictionary-repeat",
        type=int,
        metavar="N",
        help="show each dictionary clip N times an epoch (signs made one at a time are "
        "few next to corpus tokens)",
    )
    ft.add_argument("--quiet", action="store_true")
    ft.set_defaults(func=cmd_model_fit)

    tg = msub.add_parser(
        "tagger", help="train the model that finds where signs are in a stream (tagger.pt)"
    )
    tg.add_argument("--streams", type=Path, required=True, help="stream store")
    tg.add_argument("--out", type=Path, required=True)
    tg.add_argument("--epochs", type=_positive_int)
    tg.add_argument("--seed", type=_non_negative_int, default=0)
    tg.add_argument(
        "--begin",
        type=_positive_float,
        help="begin probability above which a sign is split, saved with the tagger",
    )
    tg.add_argument(
        "--holdout-fold",
        type=_non_negative_int,
        help="leave this fold's signers out of training and score the tagger on them",
    )
    tg.add_argument(
        "--dictionary-store",
        type=Path,
        help="dictionary clips to train on as well: one sign between two rests",
    )
    tg.add_argument("--quiet", action="store_true")
    tg.set_defaults(func=cmd_model_tagger)

    dm = sub.add_parser(
        "demo", help="live recognition: camera, landmarks and the recognised sign in a window"
    )
    dm.add_argument(
        "--model",
        type=Path,
        required=True,
        nargs="+",
        help="model.pt from `finsl model fit`; several fits of one model (other seeds) are "
        "averaged, which gives fewer wrong answers",
    )
    dm.add_argument(
        "--tagger",
        type=Path,
        help="tagger.pt from `finsl model tagger`: it marks where the signs are in the "
        "stream and the model names each one",
    )
    dm.add_argument(
        "--single-signs",
        action="store_true",
        help="with --tagger: the signs come one at a time with a pause between them, so "
        "a sign is never split and ends after 0.6 s without signing",
    )
    src = dm.add_mutually_exclusive_group()
    src.add_argument("--camera", type=_non_negative_int, help="camera number (default 0)")
    src.add_argument("--video", type=Path, help="a video file instead of the camera")
    src.add_argument(
        "--replay",
        type=Path,
        help="a stream-NNN.npz saved with --log: report its signs again, without a window",
    )
    dm.add_argument(
        "--hand",
        choices=("auto", "right", "left"),
        default="right",
        help="the signer's dominant hand; auto takes the hand that moves more in each sign, "
        "which is wrong for about a third of signs",
    )
    dm.add_argument(
        "--min-confidence",
        type=_probability,
        default=0.5,
        help="show a sign only at this probability or more (default 0.5)",
    )
    dm.add_argument(
        "--log",
        type=Path,
        metavar="DIR",
        help="save the landmarks and answer of every sign, and a picture of the window, here",
    )
    dm.add_argument(
        "--guide",
        metavar="GLOSS,GLOSS,...",
        help="guided test: show which sign to make, with its reference video, and score "
        "the answers",
    )
    dm.add_argument("--videos", type=Path, help="folder of Signbank reference videos (--guide)")
    dm.add_argument(
        "--rounds",
        type=_positive_int,
        help="times through the signs of a guided test (default 1, with --record 3)",
    )
    dm.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        help="keep the guided session as a test recording in DIR/<signer>-NNN: landmarks, "
        "prompts and cuts, no picture (personal data); the programme is in an order of "
        "the signer's own",
    )
    dm.add_argument("--signer", help="a code for the signer of --record, not a name")
    dm.add_argument(
        "--guide-file",
        type=Path,
        metavar="TSV",
        help="the signs of a guided test from a file instead of --guide: tab-separated "
        "with the columns sign_id, gloss, video (file name of the reference video)",
    )
    dm.add_argument(
        "--probs",
        type=Path,
        metavar="DIR",
        help="with --rescore: also write the probability of every sign for every cut, as "
        "DIR/<session>.npz",
    )
    dm.add_argument(
        "--rescore",
        type=Path,
        nargs="+",
        metavar="SESSION",
        help="measure this model and tagger on session folders of --record: their "
        "landmarks are cut and named anew against the recorded prompts",
    )
    dm.add_argument(
        "--vocabulary",
        type=_positive_int,
        metavar="N",
        help="with --rescore: also count answered and right prompts for a caller that "
        "listens for the model's first N signs and takes an answer at --min-confidence",
    )
    dm.add_argument(
        "--strict",
        action="store_true",
        help="with --vocabulary: no answer either when a sign outside the N leads",
    )
    dm.add_argument(
        "--no-prior-correction",
        action="store_true",
        help="keep the model's bias towards signs that were frequent in training",
    )
    dm.set_defaults(func=cmd_demo)

    fo = sub.add_parser("folds", help="cross-validation folds")
    fosub = fo.add_subparsers(dest="folds_command", required=True)
    fa = fosub.add_parser(
        "assign", help="reassign every fold by recording group (signers recorded together)"
    )
    fa.add_argument("--root", type=Path, required=True, help="data root with manifest.jsonl")
    fa.add_argument(
        "--link",
        action="append",
        metavar="ID,ID[,ID...]",
        help="signer IDs that may be the same person; kept in one fold (repeatable; added "
        "to the links already recorded in folds.json)",
    )
    fa.add_argument("--clear-links", action="store_true", help="drop the recorded links first")
    fa.set_defaults(func=cmd_folds_assign)

    sc = sub.add_parser("schema", help="print a packaged JSON Schema, or list them")
    sc.add_argument("name", nargs="?")
    sc.set_defaults(func=cmd_schema)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        cfg = load_config(a.config)
        return int(a.func(a, cfg))
    except FinslError as e:
        _err(f"finsl: error: {e}")
        return e.exit_code
    except KeyError as e:
        _err(f"finsl: error: {e}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
