"""Steps for corpus import, dictionary import and the landmark cache."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from pytest_bdd import given, parsers, then, when

from ..builders import Annotation, Session, SignerTrack, read_jsonl, sha256_file, write_signbank_export
from .common import last, load_json, validate


LEXICAL_GLOSSES = ["TALO", "KOIRA", "KISSA", "AUTO", "KOULU", "ÄITI", "ISÄ", "VESI"]


# --------------------------------------------------------------------------- helpers


def manifest_rows(ctx: dict) -> list[dict]:
    path: Path = ctx["manifest"]
    assert path.exists(), f"no manifest at {path}"
    return read_jsonl(path)


def rows_of(ctx: dict, signer: str) -> list[dict]:
    return [r for r in manifest_rows(ctx) if r.get("signer_id") == signer]


def resolve_video(ctx: dict, row: dict) -> Path:
    if not row.get("video_path"):
        raise AssertionError(f"{row['clip_id']} has no video")
    p = Path(row["video_path"])
    for candidate in (p, ctx["root"] / p, ctx["video_dir"] / p, ctx["video_dir"] / p.name):
        if candidate.is_absolute() and candidate.exists():
            return candidate
    raise AssertionError(f"video {row['video_path']} of {row['clip_id']} not found")


def video_duration_ms(path: Path) -> int:
    if shutil.which("ffprobe"):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
        return int(float(json.loads(out)["format"]["duration"]) * 1000)
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(path))
    frames, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return int(frames / fps * 1000)


def table_dicts(datatable: list[list[str]]) -> list[dict]:
    header, *rows = datatable
    return [dict(zip(header, row)) for row in rows]


def write_corpus(ctx: dict) -> None:
    for name, session in ctx["sessions"].items():
        if not (ctx["eaf_dir"] / f"{name}.eaf").exists():
            session.write(ctx["eaf_dir"], ctx["video_dir"])
        else:  # annotations may have changed after the first write
            from ..builders import build_eaf

            media = [session.video_name(s.participant) for s in session.signers]
            if session.has_overview_video:
                media.append(session.video_name(None))
            (ctx["eaf_dir"] / f"{name}.eaf").write_bytes(build_eaf(session, media))
    for signer in ctx.get("missing_videos", []):
        session = ctx["signers"][signer][0]
        (ctx["video_dir"] / session.video_name(signer)).unlink(missing_ok=True)


def run_import_cfinsl(ctx: dict, finsl) -> None:
    write_corpus(ctx)
    result = finsl.import_cfinsl(ctx["eaf_dir"], ctx["video_dir"], ctx["root"])
    ctx["results"].append(result)
    if "first_manifest" not in ctx["snapshots"] and ctx["manifest"].exists():
        ctx["snapshots"]["first_manifest"] = ctx["manifest"].read_bytes()
        folds = ctx["root"] / "folds.json"
        ctx["snapshots"]["first_folds"] = folds.read_bytes() if folds.exists() else None


def folds_from_json(data: object) -> dict[str, int]:
    if isinstance(data, dict):
        for key in ("signers", "folds", "signer_folds"):
            if isinstance(data.get(key), dict):
                return {str(k): int(v) for k, v in data[key].items()}
        if all(isinstance(v, int) for v in data.values()):
            return {str(k): int(v) for k, v in data.items()}
    raise AssertionError(f"cannot read a signer-to-fold mapping from folds.json: {str(data)[:300]}")


def cache_files(ctx: dict) -> list[Path]:
    return sorted(p for p in ctx["cache"].rglob("*") if p.is_file())


def snapshot_cache(ctx: dict) -> dict[str, str]:
    return {str(p.relative_to(ctx["cache"])): sha256_file(p) + f":{p.stat().st_mtime_ns}" for p in cache_files(ctx)}


# --------------------------------------------------------------------------- corpus import


@given(parsers.parse('a CFinSL session "{name}" with signers "{a}" and "{b}"'))
def session_with_two_signers(ctx: dict, name: str, a: str, b: str) -> None:
    tracks = [SignerTrack(a, 1), SignerTrack(b, 2)]
    session = Session(name, tracks)
    ctx["sessions"][name] = session
    for t in tracks:
        ctx["signers"][t.participant] = (session, t)


@given(parsers.parse('signer "{signer}" has annotations:'))
def signer_has_annotations(ctx: dict, signer: str, datatable: list[list[str]]) -> None:
    _, track = ctx["signers"][signer]
    for row in table_dicts(datatable):
        track.annotations.append(
            Annotation(row["hand"], int(row["start_ms"]), int(row["end_ms"]), row["gloss"], row.get("child") or None)
        )


@given(parsers.parse("{n:d} further CFinSL sessions with 2 signers each and {k:d} lexical tokens per signer"))
def further_sessions(ctx: dict, n: int, k: int) -> None:
    for i in range(n):
        name = f"B{i + 1:02d}"
        tracks = [SignerTrack(f"S{100 + 2 * i}", 1), SignerTrack(f"S{101 + 2 * i}", 2)]
        for t in tracks:
            for j in range(k):
                start = 300 + j * 900
                t.annotations.append(Annotation("right", start, start + 500, LEXICAL_GLOSSES[(i + j) % len(LEXICAL_GLOSSES)]))
        session = Session(name, tracks)
        ctx["sessions"][name] = session
        for t in tracks:
            ctx["signers"][t.participant] = (session, t)


@given(parsers.parse('the video of signer "{signer}" is missing'))
def video_missing(ctx: dict, signer: str) -> None:
    ctx.setdefault("missing_videos", []).append(signer)


@when("I import the CFinSL corpus")
def import_cfinsl(ctx: dict, finsl) -> None:
    run_import_cfinsl(ctx, finsl)


@when("I import the CFinSL corpus again")
def import_cfinsl_again(ctx: dict, finsl) -> None:
    run_import_cfinsl(ctx, finsl)


@given("I have imported the CFinSL corpus")
def have_imported_cfinsl(ctx: dict, finsl) -> None:
    run_import_cfinsl(ctx, finsl)
    assert last(ctx).code == 0, last(ctx).describe()


@then("the import succeeds")
def import_succeeds(ctx: dict) -> None:
    r = last(ctx)
    assert r.code == 0, r.describe()
    assert ctx["manifest"].exists(), f"import succeeded but wrote no manifest at {ctx['manifest']}"


@then(parsers.re(r'signer "(?P<signer>[^"]+)" has (?P<n>\d+) segments?'))
def signer_segment_count(ctx: dict, signer: str, n: str) -> None:
    rows = rows_of(ctx, signer)
    assert len(rows) == int(n), f"expected {n} segments for {signer}, got {len(rows)}: {[r['gloss'] for r in rows]}"


@then(parsers.parse('the segment of signer "{signer}" with gloss "{gloss}" has hands "{hands}", start {start:d} ms and end {end:d} ms'))
def segment_hands_and_times(ctx: dict, signer: str, gloss: str, hands: str, start: int, end: int) -> None:
    rows = [r for r in rows_of(ctx, signer) if r["gloss"] == gloss]
    assert len(rows) == 1, f"expected one {gloss} segment for {signer}, got {rows}"
    r = rows[0]
    assert (r["hands"], r["start_ms"], r["end_ms"]) == (hands, start, end), r


@then(parsers.parse('the segment of signer "{signer}" uses the video of "{owner}"'))
def segment_uses_video(ctx: dict, signer: str, owner: str) -> None:
    session, _ = ctx["signers"][owner]
    expected = session.video_name(owner)
    rows = rows_of(ctx, signer)
    assert rows, f"no segments for {signer}"
    for r in rows:
        assert Path(r["video_path"]).name == expected, f"{r['clip_id']} uses {r['video_path']}, expected {expected}"


@then(parsers.parse('the segment of signer "{signer}" has category "{category}"'))
def segment_category(ctx: dict, signer: str, category: str) -> None:
    rows = rows_of(ctx, signer)
    assert len(rows) == 1, f"expected one segment for {signer}, got {rows}"
    assert rows[0]["category"] == category, f"gloss {rows[0]['gloss']!r}: category {rows[0]['category']!r}, expected {category!r}"


@then(parsers.parse('no segment of signer "{signer}" has category "{category}"'))
def no_segment_category(ctx: dict, signer: str, category: str) -> None:
    bad = [r for r in rows_of(ctx, signer) if r["category"] == category]
    assert not bad, f"unexpected {category} segments: {bad}"


@then("every manifest row matches the manifest contract")
def rows_match_contract(ctx: dict) -> None:
    rows = manifest_rows(ctx)
    assert rows, "manifest is empty"
    for r in rows:
        validate("manifest_row", r)
        if r["end_ms"] is not None:
            assert r["start_ms"] < r["end_ms"], r


@then(parsers.parse('every manifest row has source "{source}" and licence "{licence}"'))
def rows_source_licence(ctx: dict, source: str, licence: str) -> None:
    for r in manifest_rows(ctx):
        assert (r["source"], r["licence"]) == (source, licence), r


@then("every manifest row's video_sha256 matches its video file")
def rows_sha256(ctx: dict) -> None:
    for r in manifest_rows(ctx):
        assert sha256_file(resolve_video(ctx, r)) == r["video_sha256"], r["clip_id"]


@then("every segment lies within its video")
def segments_within_video(ctx: dict) -> None:
    durations: dict[Path, int] = {}
    for r in manifest_rows(ctx):
        v = resolve_video(ctx, r)
        durations.setdefault(v, video_duration_ms(v))
        assert 0 <= r["start_ms"] < r["end_ms"] <= durations[v] + 40, (r, durations[v])


@then("every signer's segments are in exactly one fold")
def one_fold_per_signer(ctx: dict) -> None:
    folds: dict[str, set] = defaultdict(set)
    for r in manifest_rows(ctx):
        if r["source"].startswith("cfinsl"):
            folds[r["signer_id"]].add(r["fold"])
    split = {s: f for s, f in folds.items() if len(f) != 1 or None in f}
    assert folds and not split, f"signers in more than one fold or without a fold: {split}"


@then("the folds are numbered 0 to 4 and none is empty")
def folds_numbered(ctx: dict) -> None:
    used = {r["fold"] for r in manifest_rows(ctx) if r["source"].startswith("cfinsl")}
    assert used == {0, 1, 2, 3, 4}, f"folds in use: {sorted(used)}"


@then("folds.json agrees with the manifest")
def folds_json_agrees(ctx: dict) -> None:
    mapping = folds_from_json(load_json(ctx["root"] / "folds.json"))
    for r in manifest_rows(ctx):
        if r["source"].startswith("cfinsl"):
            assert mapping.get(r["signer_id"]) == r["fold"], (r["signer_id"], mapping.get(r["signer_id"]), r["fold"])


@then("the manifest is byte-identical to the first import")
def manifest_identical(ctx: dict) -> None:
    assert ctx["manifest"].read_bytes() == ctx["snapshots"]["first_manifest"]


@then("folds.json is byte-identical to the first import")
def folds_identical(ctx: dict) -> None:
    assert (ctx["root"] / "folds.json").read_bytes() == ctx["snapshots"]["first_folds"]


@then(parsers.parse('the import report lists the missing video of signer "{signer}"'))
def report_lists_missing(ctx: dict, signer: str) -> None:
    session, _ = ctx["signers"][signer]
    report = ctx["root"] / "import_report.json"
    assert report.exists(), "no import_report.json"
    assert session.video_name(signer) in report.read_text(encoding="utf-8"), "missing video not named in import_report.json"


@then("no manifest row refers to the missing video")
def no_row_missing_video(ctx: dict) -> None:
    missing = {ctx["signers"][s][0].video_name(s) for s in ctx.get("missing_videos", [])}
    rows = manifest_rows(ctx) if ctx["manifest"].exists() else []
    # A segment without its video cannot be trained on, so it must not enter the
    # manifest, where the audit would count it toward candidate signs (FR-DAT-04).
    bad = [r for r in rows if not r.get("video_path") or Path(r["video_path"]).name in missing]
    assert not bad, f"manifest rows without a usable video: {[r['clip_id'] for r in bad]}"


# --------------------------------------------------------------------------- dictionary import


@given("a Signbank export with entries:")
def signbank_export(ctx: dict, datatable: list[list[str]]) -> None:
    entries = table_dicts(datatable)
    ctx["signbank_ids"] = {e["id"] for e in entries}
    ctx["signbank_source"] = write_signbank_export(ctx["tmp"] / "signbank", entries)


@when("I import the Signbank export")
def import_signbank(ctx: dict, finsl) -> None:
    ctx["results"].append(finsl.import_signbank(ctx["signbank_source"], ctx["root"]))


@when("I import the Signbank export again")
def import_signbank_again(ctx: dict, finsl) -> None:
    ctx["results"].append(finsl.import_signbank(ctx["signbank_source"], ctx["root"]))


@then(parsers.parse('the manifest has {n:d} rows with source "{source}"'))
def rows_with_source(ctx: dict, n: int, source: str) -> None:
    for r in ctx["results"]:
        assert r.code == 0, r.describe()
    got = [r for r in manifest_rows(ctx) if r["source"] == source]
    assert len(got) == n, f"{len(got)} {source} rows, expected {n}"


@then(parsers.parse('every "{source}" row has a sign_id of the form "signbank:<id>"'))
def rows_signbank_ids(ctx: dict, source: str) -> None:
    ids = {r["sign_id"] for r in manifest_rows(ctx) if r["source"] == source}
    assert ids == {f"signbank:{i}" for i in ctx["signbank_ids"]}, ids


@then(parsers.parse('every "{source}" row has fold null'))
def rows_fold_null(ctx: dict, source: str) -> None:
    assert all(r["fold"] is None for r in manifest_rows(ctx) if r["source"] == source)


@then(parsers.parse('every "{source}" row has licence "{licence}"'))
def rows_licence(ctx: dict, source: str, licence: str) -> None:
    assert all(r["licence"] == licence for r in manifest_rows(ctx) if r["source"] == source)


@then("clip_id values are unique")
def clip_ids_unique(ctx: dict) -> None:
    ids = [r["clip_id"] for r in manifest_rows(ctx)]
    assert len(ids) == len(set(ids))


# --------------------------------------------------------------------------- landmark cache


def run_extract(ctx: dict, finsl) -> None:
    if ctx["cache"].exists():
        ctx["snapshots"]["cache_before"] = snapshot_cache(ctx)
    result = finsl.extract(ctx["manifest"], ctx["cache"])
    ctx["results"].append(result)
    assert result.code == 0, result.describe()
    ctx["extract_summary"] = result.json()


@when("I extract landmarks")
def extract(ctx: dict, finsl) -> None:
    run_extract(ctx, finsl)


@when("I extract landmarks again")
def extract_again(ctx: dict, finsl) -> None:
    run_extract(ctx, finsl)


@then("the extraction summary matches the extract contract")
def extract_contract(ctx: dict) -> None:
    validate("extract", ctx["extract_summary"])


@then(parsers.parse("the extraction summary reports {videos:d} videos, {extracted:d} extracted, {cached:d} cached and {failed:d} failed"))
def extract_counts(ctx: dict, videos: int, extracted: int, cached: int, failed: int) -> None:
    s = ctx["extract_summary"]
    got = (s["videos_total"], s["extracted"], s["cached"], s["failed"])
    assert got == (videos, extracted, cached, failed), s


@then("no cache file changed between the two runs")
def cache_unchanged(ctx: dict) -> None:
    assert ctx["snapshots"]["cache_before"] == snapshot_cache(ctx)


@then("every cache file names the landmark backend and its version")
def cache_names_backend(ctx: dict) -> None:
    files = [p for p in cache_files(ctx) if p.suffix == ".npz"]
    assert files, f"no .npz files under {ctx['cache']}"
    version = re.compile(r"\d+\.\d+")
    for p in files:
        with np.load(p, allow_pickle=False) as data:
            text = " ".join(
                f"{k}={data[k].item() if data[k].shape == () else ''}" for k in data.files
                if data[k].dtype.kind in "US" or "backend" in k or "meta" in k
            )
        sidecar = p.with_suffix(".json")
        if sidecar.exists():
            text += sidecar.read_text(encoding="utf-8")
        assert "mediapipe" in text.lower() and version.search(text), f"{p.name}: backend name and version not found in {text[:300]!r}"
