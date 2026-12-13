"""Features, feature stores, network and cross-validation (M1) on synthetic signers."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finsl.errors import ConfigError, DataFormatError
from finsl.landmarks.cache import cache_key, entry_path
from finsl.landmarks.format import LandmarkSequence
from finsl.model import features as F
from finsl.model.segment import signing_span, span_rule
from finsl.model.store import (
    build_cache_store,
    build_gislr_store,
    estimate_gislr_aspect,
    gislr_frames,
    open_store,
)

BACKEND = {"name": "mediapipe-holistic", "version": "test", "config": {"swap_hands": False}}
FPS = 25.0


def _signer_frames(
    n: int, cls: int, rng: np.random.Generator, left_dominant: bool = False
) -> dict[str, np.ndarray]:
    """A signer facing the camera: their right side is image left (small x).

    The dominant hand traces a class-specific path; the other rests at the hip.
    """
    pose = np.full((n, 33, 4), np.nan, np.float32)
    face = np.full((n, 478, 3), np.nan, np.float32)
    jitter = rng.normal(0, 0.003, size=(n, 1, 2)).astype(np.float32)
    # Anatomical labels: pose 11 / 15 are the left shoulder / wrist (image right).
    base = {
        11: (0.60, 0.40),
        12: (0.40, 0.40),
        13: (0.65, 0.55),
        14: (0.35, 0.55),
        23: (0.58, 0.80),
        24: (0.42, 0.80),
        0: (0.50, 0.25),
    }
    for i in range(25):
        x, y = base.get(i, (0.5, 0.3 + 0.01 * i))
        pose[:, i, 0], pose[:, i, 1], pose[:, i, 2], pose[:, i, 3] = x, y, 0.0, 1.0
    for k, p in enumerate(F.LIP_POINTS):
        face[:, p, :2] = (0.48 + 0.0005 * k, 0.30)
        face[:, p, 2] = 0
    t = np.linspace(0, 1, n)
    angle = 2 * np.pi * (cls + 1) * t / 3.0
    moving = np.stack([0.40 + 0.08 * np.cos(angle), 0.45 + 0.08 * np.sin(angle)], 1)
    resting = np.tile([[0.62, 0.78]], (n, 1))
    right_xy, left_xy = moving, resting
    if left_dominant:
        right_xy = np.tile([[0.38, 0.78]], (n, 1))
        left_xy = np.stack([1.0 - moving[:, 0], moving[:, 1]], 1)
    hands = {}
    for name, xy in (("right_hand", right_xy), ("left_hand", left_xy)):
        h = np.zeros((n, 21, 3), np.float32)
        h[:, :, :2] = xy[:, None, :] + np.linspace(0, 0.03, 21)[None, :, None]
        hands[name] = h
    pose[:, 16, :2] = right_xy
    pose[:, 15, :2] = left_xy
    pose[:, :, :2] += jitter
    return {"pose": pose, "face": face, **hands}


def _raw(parts: dict[str, np.ndarray], fps: float = FPS) -> F.RawFrames:
    n = len(parts["pose"])
    return F.RawFrames(
        t_ms=(np.arange(n) * 1000 / fps).astype(np.int64),
        pose=parts["pose"],
        face=parts["face"],
        left_hand=parts["left_hand"],
        right_hand=parts["right_hand"],
    )


# ------------------------------------------------------------------------------ features


def test_mirror_index_is_an_involution_that_swaps_hands() -> None:
    assert (F.MIRROR_INDEX[F.MIRROR_INDEX] == np.arange(F.N_POINTS)).all()
    rh, lh = F.SLICES["right_hand"], F.SLICES["left_hand"]
    assert (F.MIRROR_INDEX[rh] == np.arange(lh.start, lh.stop)).all()
    pose0 = F.SLICES["pose"].start
    ls, rs = pose0 + F.POSE_POINTS.index(11), pose0 + F.POSE_POINTS.index(12)
    assert F.MIRROR_INDEX[ls] == rs


def test_normalise_centres_on_shoulders_and_scales_by_their_width() -> None:
    rng = np.random.default_rng(0)
    pts = F.select_points(_raw(_signer_frames(10, 0, rng)))
    norm = F.normalise(pts)
    assert norm is not None
    pose0 = F.SLICES["pose"].start
    ls = norm[:, pose0 + F.POSE_POINTS.index(11)]
    rs = norm[:, pose0 + F.POSE_POINTS.index(12)]
    assert np.allclose((ls + rs) / 2, 0, atol=0.05)
    assert np.allclose(np.linalg.norm(ls - rs, axis=1), 1, atol=0.05)


def test_normalise_needs_shoulders() -> None:
    pts = np.full((5, F.N_POINTS, 2), np.nan, np.float32)
    assert F.normalise(pts) is None


def test_missing_points_stay_nan() -> None:
    rng = np.random.default_rng(0)
    parts = _signer_frames(8, 0, rng)
    parts["left_hand"][3:5] = np.nan
    feats = F.featurise(_raw(parts), FPS, 1.0)
    assert feats is not None
    assert np.isnan(feats[3:5, F.SLICES["left_hand"]]).all()
    assert np.isfinite(feats[2, F.SLICES["left_hand"]]).all()


def test_resample_uses_timestamps_and_never_invents_frames() -> None:
    pts = np.arange(7, dtype=np.float32)[:, None, None] * np.ones((1, F.N_POINTS, 2), np.float32)
    t = np.array([0, 20, 40, 60, 80, 100, 120])  # 50 fps
    out = F.resample(pts, t, 25.0)
    assert out.shape[0] == 4  # 0, 40, 80, 120 ms
    assert list(out[:, 0, 0]) == [0, 2, 4, 6]


def test_left_dominant_signer_is_mirrored_to_right_dominant() -> None:
    rng = np.random.default_rng(1)
    right_raw = F.featurise(_raw(_signer_frames(30, 1, rng)), FPS, 1.0)
    left_raw = F.featurise(_raw(_signer_frames(30, 1, rng, left_dominant=True)), FPS, 1.0)
    assert right_raw is not None and left_raw is not None
    right, left = F.prepare(right_raw), F.prepare(left_raw)
    assert right is not None and left is not None
    assert not F.left_dominant(F.normalise(right_raw))  # type: ignore[arg-type]
    assert F.left_dominant(F.normalise(left_raw))  # type: ignore[arg-type]
    # After mirroring, the moving hand is the right hand in both, on the same path.
    rw = right[:, F.SLICES["right_hand"].start]
    lw = left[:, F.SLICES["right_hand"].start]
    assert np.allclose(rw, lw, atol=0.1)


def test_mirroring_is_decided_on_the_window_only() -> None:
    rng = np.random.default_rng(1)
    left = _signer_frames(30, 1, rng, left_dominant=True)
    right = _signer_frames(30, 1, rng)
    both = {k: np.concatenate([left[k], right[k]]) for k in left}
    pts = F.featurise(_raw(both), FPS, 1.0)
    assert pts is not None
    first, second = F.prepare(pts[:30]), F.prepare(pts[30:])
    assert first is not None and second is not None
    # Each window is shown right-dominant, whatever the neighbouring frames do.
    assert np.allclose(
        first[:, F.SLICES["right_hand"].start], second[:, F.SLICES["right_hand"].start], atol=0.1
    )


def test_aspect_puts_both_axes_in_image_height_units() -> None:
    rng = np.random.default_rng(5)
    parts = _signer_frames(10, 0, rng)
    square = F.featurise(_raw(parts), FPS, 1.0)
    wide = F.featurise(_raw(parts), FPS, 16 / 9)
    assert square is not None and wide is not None
    assert np.allclose(wide[..., 0], square[..., 0] * 16 / 9, equal_nan=True)
    assert np.allclose(wide[..., 1], square[..., 1], equal_nan=True)
    with pytest.raises(ValueError):
        F.featurise(_raw(parts), FPS, 0.0)


def _face(n: int, aspect: float) -> np.ndarray:
    """Face-mesh array whose ratio points describe a face of ratio 1.2 in height units,
    given in raw coordinates of an image with width / height ``aspect``."""
    face = np.full((n, 478, 3), np.nan, np.float32)
    face[:, 33, :2] = (0.45 / aspect, 0.30)
    face[:, 263, :2] = (0.55 / aspect, 0.30)
    face[:, 168, :2] = (0.50 / aspect, 0.30)
    face[:, 152, :2] = (0.50 / aspect, 0.42)
    return face


def test_face_shape_ratio_reveals_the_image_aspect() -> None:
    assert F.face_shape_ratio(_face(5, 1.0)) == pytest.approx(1.2)
    assert F.face_shape_ratio(_face(5, 9 / 16)) == pytest.approx(1.2 * 9 / 16)
    assert F.face_shape_ratio(np.full((3, 478, 2), np.nan)) is None


def test_hand_side_agreement_detects_image_side_labels() -> None:
    rng = np.random.default_rng(2)
    parts = _signer_frames(20, 0, rng)
    assert F.hand_side_agreement(_raw(parts)) == pytest.approx(1.0)
    swapped = dict(parts, left_hand=parts["right_hand"], right_hand=parts["left_hand"])
    assert F.hand_side_agreement(_raw(swapped)) == pytest.approx(0.0)


# -------------------------------------------------------------------------------- stores


def _write_cache(cache: Path, sha: str, parts: dict[str, np.ndarray], fps: float = FPS) -> None:
    n = len(parts["pose"])
    seq = LandmarkSequence(
        t_ms=(np.arange(n) * 1000 / fps).astype(np.int64),
        parts={k: parts[k] for k in ("pose", "face", "left_hand", "right_hand")},
    )
    key = cache_key(sha, None, BACKEND["name"], BACKEND["version"], BACKEND["config"])
    seq.meta = {
        "backend": BACKEND,
        "video_sha256": sha,
        "crop": None,
        "video": {"fps": fps, "width": 1000, "height": 1000, "n_frames": n},
    }
    p = entry_path(cache, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    seq.save(p)


def _corpus(
    tmp: Path, signers: int = 5, classes: int = 3, reps: int = 6, swap_hands: bool = False
) -> tuple[list[dict[str, Any]], Path]:
    """One video per signer: ``reps`` tokens of each class, 1 s each, 0.4 s apart."""
    rng = np.random.default_rng(0)
    cache = tmp / "cache"
    rows: list[dict[str, Any]] = []
    for s in range(signers):
        segs, t = [], 0
        sha = f"{s:064x}"
        for r in range(reps):
            for c in range(classes):
                tok = _signer_frames(25, c, rng, left_dominant=(s == 4))
                tok["face"] = _face(25, 1.0)
                if swap_hands:
                    tok["left_hand"], tok["right_hand"] = tok["right_hand"], tok["left_hand"]
                gap = _signer_frames(10, 0, rng)
                for part in ("right_hand", "left_hand"):
                    gap[part][:] = np.nan
                segs += [tok, gap]
                rows.append(
                    {
                        "clip_id": f"cfinsl-p1:s{s}:{r}:{c}",
                        "source": "cfinsl-p1",
                        "category": "lexical",
                        "sign_id": f"signbank:{100 + c}",
                        "gloss": f"G{c}",
                        "signer_id": f"signer-{s}",
                        "fold": s,
                        "start_ms": t,
                        "end_ms": t + 1000,
                        "video_sha256": sha,
                        "crop": None,
                        "licence": "CC-BY-NC-SA-4.0",
                    }
                )
                t += 1400
        parts = {k: np.concatenate([g[k] for g in segs]) for k in segs[0]}
        _write_cache(cache, sha, parts)
    return rows, cache


def test_corpus_store_holds_annotated_spans_with_context(tmp_path: Path) -> None:
    rows, cache = _corpus(tmp_path, signers=2, reps=1)
    rows.append(dict(rows[0], clip_id="cfinsl-p1:x", category="pointing"))
    rows.append(dict(rows[0], clip_id="cfinsl-p1:y", video_sha256="f" * 64))
    meta = build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    assert meta["items"] == 6
    assert meta["report"]["rows_without_landmarks"] == 1
    assert meta["report"]["hand_side_agreement_mean"] == pytest.approx(1.0)
    st = open_store(tmp_path / "store")
    first = next(it for it in st.items if it["clip_id"] == "cfinsl-p1:s0:0:0")
    assert first["span"] == [0, 25]  # no context before the first token
    later = next(it for it in st.items if it["clip_id"] == "cfinsl-p1:s0:0:1")
    assert later["span"] == [5, 30] and later["length"] == 35
    assert st.clip(0).shape[1:] == (F.N_POINTS, 2)
    assert meta["report"]["face_ratio_median"] == pytest.approx(1.2, abs=0.01)


def test_store_with_image_side_hand_labels_is_refused(tmp_path: Path) -> None:
    rows, cache = _corpus(tmp_path, signers=1, reps=1, swap_hands=True)
    with pytest.raises(DataFormatError, match="image side"):
        build_cache_store(
            rows,
            cache,
            tmp_path / "store",
            kind="corpus",
            fps=FPS,
            context_ms=200,
            backend_meta=BACKEND,
            manifest_sha256="0" * 64,
        )
    assert not (tmp_path / "store" / "store.json").exists()
    assert not (tmp_path / "store" / "frames.f16.tmp").exists()


def test_dictionary_store_takes_only_dictionary_clips(tmp_path: Path) -> None:
    rows, cache = _corpus(tmp_path, signers=2, reps=1)
    dict_rows = [
        dict(r, clip_id=f"signbank:{k}", source="signbank", fold=None, category=None, end_ms=None)
        for k, r in enumerate(rows[:2])
    ]
    meta = build_cache_store(
        rows + dict_rows,
        cache,
        tmp_path / "dict",
        kind="dictionary",
        context_ms=0,
        fps=FPS,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    assert meta["items"] == 2 and meta["source_kind"] == "dictionary"
    st = open_store(tmp_path / "dict")
    assert {it["source"] for it in st.items} == {"signbank"}
    assert all(it["fold"] is None for it in st.items)
    # Without an end time the clip runs to the end of the video.
    assert st.items[0]["span"][1] == st.items[0]["length"]


def _gislr_parquet(parts: dict[str, np.ndarray], frame0: int = 17) -> bytes:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    cols: dict[str, list[Any]] = {k: [] for k in ("frame", "type", "landmark_index", "x", "y", "z")}
    for f in range(len(parts["pose"])):
        for typ, arr, n in (
            ("face", parts["face"], 468),
            ("left_hand", parts["left_hand"], 21),
            ("pose", parts["pose"], 33),
            ("right_hand", parts["right_hand"], 21),
        ):
            for i in range(n):
                cols["frame"].append(frame0 + f)
                cols["type"].append(typ)
                cols["landmark_index"].append(i)
                cols["x"].append(float(arr[f, i, 0]))
                cols["y"].append(float(arr[f, i, 1]))
                cols["z"].append(0.0)
    buf = io.BytesIO()
    pq.write_table(pa.table(cols), buf)
    return buf.getvalue()


def test_gislr_parsing_matches_the_parts(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    parts = _signer_frames(4, 0, rng)
    frames, got = gislr_frames(_gislr_parquet(parts))
    assert list(frames) == [17, 18, 19, 20]
    assert np.allclose(got["right_hand"], parts["right_hand"][:, :, :2])
    assert np.allclose(got["pose"][:, :25], parts["pose"][:, :25, :2], equal_nan=True)


def test_gislr_store_reads_the_competition_zip(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    z = tmp_path / "asl-signs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("sign_to_prediction_index_map.json", json.dumps({"a": 0, "b": 1}))
        lines = ["path,participant_id,sequence_id,sign"]
        for k in range(4):
            name = f"train_landmark_files/1/{k}.parquet"
            zf.writestr(name, _gislr_parquet(_signer_frames(12, k % 2, rng)))
            lines.append(f"{name},1,{k},{'ab'[k % 2]}")
        zf.writestr("train.csv", "\n".join(lines) + "\n")
    meta = build_gislr_store(
        z, tmp_path / "g", fps=FPS, source_fps=30.0, aspect={"aspect": 1.0, "method": "given"}
    )
    assert (
        meta["items"] == 4
        and meta["aspect"]["aspect"] == 1.0
        and meta["labels"] == ["gislr:a", "gislr:b"]
    )
    st = open_store(tmp_path / "g")
    assert st.items[0]["label"] == "gislr:a" and st.items[0]["source"] == "gislr"
    assert st.items[0]["length"] == 10  # 12 frames at 30 fps -> 10 at 25 fps


def test_gislr_aspect_is_estimated_from_the_face_shape(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    z = tmp_path / "asl-signs.zip"
    with zipfile.ZipFile(z, "w") as zf:
        lines = ["path,participant_id,sequence_id,sign"]
        for k in range(3):
            parts = _signer_frames(3, 0, rng)
            parts["face"] = _face(3, 9 / 16)
            name = f"train_landmark_files/1/{k}.parquet"
            zf.writestr(name, _gislr_parquet(parts))
            lines.append(f"{name},1,{k},a")
        zf.writestr("train.csv", "\n".join(lines) + "\n")
    est = estimate_gislr_aspect(z, reference_face_ratio=1.2)
    assert est["aspect"] == pytest.approx(9 / 16, abs=1e-3) and est["files_sampled"] == 3


# ----------------------------------------------------------------- network and training

torch = pytest.importorskip("torch")


def test_network_ignores_padding() -> None:
    from finsl.model.net import NetConfig, SignNet

    torch.manual_seed(0)
    net = SignNet(3, NetConfig(dim=32, blocks=1, heads=2, max_len=16)).eval()
    rng = np.random.default_rng(0)
    clip = torch.from_numpy(F.prepare(F.featurise(_raw(_signer_frames(10, 0, rng)), FPS, 1.0)))  # type: ignore[arg-type]
    x1, m1 = clip[None], torch.ones(1, 10, dtype=torch.bool)
    x2 = torch.full((1, 14, F.N_POINTS, 2), float("nan"))
    x2[:, :10] = clip
    m2 = torch.zeros(1, 14, dtype=torch.bool)
    m2[:, :10] = True
    with torch.no_grad():
        assert torch.allclose(net(x1, m1), net(x2, m2), atol=1e-5)
        assert torch.isfinite(net(x2, m2)).all()


def test_cross_validation_end_to_end(tmp_path: Path) -> None:
    from finsl.model.train import TrainConfig, cross_validate, pretrain, summarise

    rows, cache = _corpus(tmp_path)
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    st = open_store(tmp_path / "store")
    cfg = TrainConfig.from_dict(
        {
            "epochs": 12,
            "batch_size": 16,
            "warmup_epochs": 1,
            "net": {"dim": 32, "blocks": 1, "heads": 2, "max_len": 32},
        }
    )
    pre = pretrain(st, cfg, tmp_path / "pre", holdout_signers=1)
    assert (tmp_path / "pre" / "backbone.pt").is_file() and pre["classes"] == 3
    vocab = ["signbank:100", "signbank:101", "signbank:102"]
    runs = cross_validate(
        st,
        vocab,
        cfg,
        tmp_path / "cv",
        seeds=[0],
        arms={"scratch": None, "pretrained": tmp_path / "pre" / "backbone.pt"},
        folds=[0, 4],
    )
    assert len(runs) == 4
    # Three trajectory classes are easy; the left-dominant signer (fold 4) is recognised
    # only because of mirroring.
    assert all(r["top1"] >= 0.8 for r in runs)
    assert all(r["fingerprint"]["vocabulary_sha256"] for r in runs)
    doc = summarise(st, vocab, tmp_path / "cv", seeds=[0], min_size=2, step=1)
    assert doc["schema"] == "finsl.cv-results/2"
    sizes = {(r["arm"], r["vocabulary_size"]) for r in doc["runs"]}
    assert ("scratch", 2) in sizes and ("pretrained", 3) in sizes
    assert all(len(r["top5_folds"]) == 2 for r in doc["runs"])
    # Two of five folds: the results say so, and the gate check will not decide on them.
    assert not any(r["complete"] for r in doc["runs"])
    assert "seed0-fold1" in doc["arms"]["scratch"]["missing_runs"]
    # Tokens per sign count only the training folds: 6 tokens per signer, 4 of 5 signers.
    assert doc["runs"][0]["tokens_per_sign_min"] == pytest.approx(24.0)
    # Resuming reuses finished runs made with the same inputs ...
    assert all(r["validation_score"] is None and r["validation_scores_by_lr"] == {} for r in runs)
    again = cross_validate(
        st, vocab, cfg, tmp_path / "cv", seeds=[0], arms={"scratch": None}, folds=[0]
    )
    assert again[0]["top1"] == runs[0]["top1"]
    # ... and refuses runs made with other settings or another vocabulary.
    changed = TrainConfig.from_dict({**cfg.to_dict(), "epochs": 13})
    with pytest.raises(ConfigError, match="train_config"):
        cross_validate(
            st, vocab, changed, tmp_path / "cv", seeds=[0], arms={"scratch": None}, folds=[0]
        )
    with pytest.raises(ConfigError, match="vocabulary"):
        summarise(st, vocab[:2], tmp_path / "cv", seeds=[0], min_size=2, step=1)


def _at_rest(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The synthetic signer with both hands at the hip, as before and after a citation sign."""
    parts = _signer_frames(n, 0, rng)
    for wrist, side, xy in ((16, "right", (0.38, 0.78)), (15, "left", (0.62, 0.78))):
        parts["pose"][:, wrist, :2] = xy
        parts[f"{side}_hand"][:, :, :2] = np.array(xy) + np.linspace(0, 0.03, 21)[:, None]
    return parts


def test_dictionary_span_is_the_signing_between_the_rests(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    clips = {
        "signed": [_at_rest(10, rng), _signer_frames(25, 1, rng), _at_rest(15, rng)],
        "resting": [_at_rest(30, rng)],
        "no rest": [_signer_frames(25, 2, rng)],
    }
    rows = []
    for k, (name, segs) in enumerate(clips.items()):
        for seg in segs:
            seg["face"] = _face(len(seg["pose"]), 1.0)
        sha = f"{k + 50:064x}"
        _write_cache(cache, sha, {key: np.concatenate([g[key] for g in segs]) for key in segs[0]})
        rows.append(
            {
                "clip_id": f"signbank:{name}",
                "source": "signbank",
                "sign_id": "signbank:101",
                "signer_id": None,
                "video_sha256": sha,
                "crop": None,
            }
        )
    meta = build_cache_store(
        rows,
        cache,
        tmp_path / "dict",
        kind="dictionary",
        context_ms=0,
        fps=FPS,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    items = {it["clip_id"]: it for it in open_store(tmp_path / "dict").items}
    # The whole clip is stored, so training can jitter the boundaries into the rests.
    assert items["signbank:signed"]["length"] == 50
    # The sign is frames 10-34; the hands dropping back still counts as moving.
    assert items["signbank:signed"]["span"] == [10, 38]
    assert "signbank:resting" not in items  # no sign in it
    assert items["signbank:no rest"]["span"] == [1, 25]
    assert meta["span_rule"] == span_rule()
    assert meta["span_rule"]["gap_ms"] == 300
    report = meta["report"]
    assert report["rows_unusable"] == 1
    assert report["spans_nearly_whole_clip"] == 1
    assert report["span_share_median"] == pytest.approx((28 / 50 + 24 / 25) / 2)


def _clip_features(segs: list[dict[str, np.ndarray]]) -> np.ndarray:
    for seg in segs:
        seg["face"] = _face(len(seg["pose"]), 1.0)
    feats = F.featurise(_raw({k: np.concatenate([g[k] for g in segs]) for k in segs[0]}), FPS, 1.0)
    assert feats is not None
    return feats


@pytest.mark.parametrize(
    ("frames", "span"),
    [
        # (rest, sign, rest, sign, ...) in frames of 40 ms
        ((3, 10, 2, 8, 5), (3, 26)),  # hands down for 80 ms inside a sign: one sign
        ((3, 2, 30, 20, 5), (35, 58)),  # a twitch long before the sign is not part of it
        ((5, 20, 30, 2, 5), (5, 28)),  # nor one long after it
        ((5, 14, 20, 25, 5), (39, 67)),  # two signs: the longer
        ((10, 3, 10), None),  # 120 ms away from rest is no sign
        ((30,), None),
    ],
)
def test_signing_span_is_the_longest_sign_the_segmenter_cuts(
    frames: tuple[int, ...], span: tuple[int, int] | None
) -> None:
    rng = np.random.default_rng(0)
    feats = _clip_features(
        [
            _at_rest(n, rng) if k % 2 == 0 else _signer_frames(n, 1, rng)
            for k, n in enumerate(frames)
        ]
    )
    assert signing_span(feats, FPS, 1.0) == span


def test_dictionary_clips_of_test_signers_are_not_trained_on(tmp_path: Path) -> None:
    from finsl.model.train import dictionary_examples

    rows, cache = _corpus(tmp_path, signers=2, reps=1)
    dict_rows = [
        dict(r, clip_id=f"signbank:{k}", source="signbank", fold=None) for k, r in enumerate(rows)
    ]
    build_cache_store(
        dict_rows,
        cache,
        tmp_path / "dict",
        kind="dictionary",
        context_ms=0,
        fps=FPS,
        backend_meta=BACKEND,
        manifest_sha256="0",
    )
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    d = open_store(tmp_path / "dict")
    lab = {"signbank:100": 0, "signbank:101": 1, "signbank:102": 2}
    assert len(dictionary_examples(d, lab, set())) == 6
    assert len(dictionary_examples(d, lab, {"signer-0"})) == 3
    with pytest.raises(DataFormatError, match="not a dictionary store"):
        dictionary_examples(open_store(tmp_path / "store"), lab, set())
    meta = json.loads((tmp_path / "dict" / "store.json").read_text())
    meta["span_rule"] = dict(meta["span_rule"], gap_ms=1000)
    (tmp_path / "dict" / "store.json").write_text(json.dumps(meta))
    with pytest.raises(DataFormatError, match="rebuild it"):
        dictionary_examples(open_store(tmp_path / "dict"), lab, set())


def test_train_view_handles_one_frame_spans(tmp_path: Path) -> None:
    from finsl.model.train import TrainConfig, eval_view, train_view

    rows, cache = _corpus(tmp_path, signers=1, reps=1)
    for r in rows:
        r["end_ms"] = r["start_ms"] + 20
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=0,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    st = open_store(tmp_path / "store")
    cfg = TrainConfig()
    rng = np.random.default_rng(0)
    for i in range(len(st.items)):
        assert st.items[i]["span"][1] - st.items[i]["span"][0] == 1
        assert len(eval_view(st, i, 48, 0)) == 1
        for _ in range(20):
            assert 1 <= len(train_view(st, i, cfg, rng)) <= 48


def test_token_window_widens_short_tokens_with_context_on_both_sides() -> None:
    from finsl.model.train import token_window

    assert token_window((5, 7), 30, 12) == (0, 12)  # 5 frames each side
    assert token_window((10, 25), 30, 12) == (10, 25)  # long enough already
    assert token_window((1, 3), 30, 12) == (0, 12)  # left side runs out: right gets the rest
    assert token_window((27, 29), 30, 12) == (18, 30)
    assert token_window((0, 2), 4, 12) == (0, 4)  # never beyond the clip
    assert token_window((3, 5), 30, 0) == (3, 5)


def test_train_view_is_centred_on_the_test_window(tmp_path: Path) -> None:
    from finsl.model.train import TrainConfig, token_window, train_view

    rows, cache = _corpus(tmp_path, signers=1, reps=1)
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    st = open_store(tmp_path / "store")
    cfg = TrainConfig(speed=(1.0, 1.0), frame_drop=0.0)
    rng = np.random.default_rng(0)
    lo, hi = token_window(st.items[0]["span"], st.items[0]["length"], cfg.min_window)
    j = int(cfg.boundary_jitter * (hi - lo))
    lengths = {len(train_view(st, 0, cfg, rng)) for _ in range(200)}
    assert min(lengths) < hi - lo < max(lengths)
    assert hi - lo - 2 * j <= min(lengths) and max(lengths) <= hi - lo + 2 * j


def test_annotated_hand_decides_mirroring_over_motion() -> None:
    rng = np.random.default_rng(1)
    pts = F.featurise(_raw(_signer_frames(30, 1, rng, left_dominant=True)), FPS, 1.0)
    assert pts is not None
    by_motion = F.prepare(pts)
    assert by_motion is not None
    for hands, flipped in (("right", False), ("both", False), ("left", True)):
        view = F.prepare(pts, mirrored=F.mirror_for_hands(hands))
        assert view is not None
        same = np.allclose(view, by_motion, equal_nan=True)
        assert same == flipped  # the motion rule mirrors this clip
    assert F.mirror_for_hands("unknown") is None and F.mirror_for_hands(None) is None


@pytest.mark.parametrize(
    "args",
    [
        ["model", "cv", "--vocabulary-size", "0"],
        ["model", "summarise", "--seed", "-1"],
        ["model", "store", "gislr", "--source", "x", "--out", "y"],  # no aspect source
        ["model", "store", "gislr", "--source", "x", "--out", "y", "--aspect", "0"],
    ],
)
def test_model_cli_refuses_bad_arguments(args: list[str]) -> None:
    from finsl.cli import main

    base = ["--store", "s", "--audit", "a", "--out", "o"] if args[1] in ("cv", "summarise") else []
    with pytest.raises(SystemExit) as e:
        main(args + base)
    assert e.value.code == 2


def test_transfer_check_reads_cv_results(tmp_path: Path) -> None:
    from finsl.phase0.checks import check_transfer

    doc = {
        "schema": "finsl.cv-results/2",
        "runs": [
            {
                "arm": "a",
                "vocabulary_size": 30,
                "pretrained": True,
                "top5": 0.95,
                "top5_folds": [0.95] * 5,
                "fold_ids": [0, 1, 2, 3, 4],
                "seeds": 3,
                "complete": True,
            },
            {
                "arm": "b",
                "vocabulary_size": 30,
                "pretrained": False,
                "top5": 0.85,
                "top5_folds": [0.85] * 5,
                "fold_ids": [0, 1, 2, 3, 4],
                "seeds": 3,
                "complete": True,
            },
        ],
    }
    p = tmp_path / "cv.json"
    p.write_text(json.dumps(doc))
    res = check_transfer(p, 0.9, 30)
    assert res.status == "pass"


def test_training_does_not_depend_on_worker_processes(tmp_path: Path) -> None:
    from finsl.model.train import Example, TrainConfig, train_model

    rows, cache = _corpus(tmp_path, signers=2, reps=2)
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    st = open_store(tmp_path / "store")
    ex = [Example(st, i, int(it["label"][-1])) for i, it in enumerate(st.items)]
    states = []
    for workers in (0, 2):
        cfg = TrainConfig.from_dict(
            {
                "epochs": 1,
                "batch_size": 4,
                "warmup_epochs": 1,
                "device": "cpu",
                "workers": workers,
                "net": {"dim": 16, "blocks": 1, "heads": 2, "max_len": 32},
            }
        )
        states.append(train_model(ex, 3, cfg, seed=5)[0].state_dict())
    for k in states[0]:
        assert torch.allclose(states[0][k].float(), states[1][k].float(), atol=1e-5), k


def test_summary_weighs_every_sign_equally_across_folds(tmp_path: Path) -> None:
    """Sign 0 has nine tokens in each of the five folds and is always right; sign 1 has one
    token in every fold and is always right; sign 2 has a single token, in fold 4, and is
    never in the top 5. Token-weighted, 50 of 51 tokens are right. Class-balanced, two
    signs of three are. Averaging per fold first would give 0.93 (four folds at 1.0, fold 4
    at 2/3) and overstate the balanced rate."""
    from finsl.model.store import Store
    from finsl.model.train import _digest, summarise

    vocab = [f"signbank:{i}" for i in range(8)]
    fold_labels = {f: [0] * 9 + [1] for f in range(5)}
    fold_labels[4].append(2)
    items = [
        {"label": vocab[c], "signer_id": f"s{f}", "fold": f}
        for f in range(5)
        for c in fold_labels[f]
    ]
    root = tmp_path / "store"
    root.mkdir()
    (root / "store.json").write_text("{}")
    store = Store(root, {"items": len(items)}, items, np.zeros((0, F.N_POINTS, 2), np.float16))
    # Sign 2 ranked last of eight, below five other signs.
    scores = np.array([0.4, 0.3, 0.01, 0.1, 0.08, 0.05, 0.04, 0.02], np.float32)
    fingerprint = {"vocabulary_sha256": _digest(vocab), "corpus_store_sha256": _sha(root)}
    offset = 0
    for f in range(5):
        y = np.array(fold_labels[f])
        d = tmp_path / "cv" / "runs" / f"scratch-seed0-fold{f}"
        d.mkdir(parents=True)
        run = {"arm": "scratch", "pretrained": False, "seed": 0, "fold": f}
        (d / "run.json").write_text(json.dumps({**run, "fingerprint": fingerprint}))
        idx = np.arange(offset, offset + len(y))
        offset += len(y)
        np.savez(d / "probs.npz", probs=np.tile(scores, (len(y), 1)), labels=y, items=idx)
    doc = summarise(store, vocab, tmp_path / "cv", seeds=[0], min_size=8)
    (row,) = doc["runs"]
    assert row["signs_tested"] == 3
    assert row["top5"] == round(2 / 3, 4)
    assert row["top5_micro"] == round(50 / 51, 4)
    assert row["fold_ids"] == [0, 1, 2, 3, 4]
    assert row["top5_folds"] == [1.0, 1.0, 1.0, 1.0, round(2 / 3, 4)]
    # Signs 0 and 1 are the most frequent in training; ties among the rest go to the
    # higher-ranked sign, so the guess includes sign 2 and covers every test token.
    assert row["top5_prior_micro"] == 1.0
    assert row["complete"]


def _sha(root: Path) -> str:
    from finsl.io_utils import sha256_file

    return sha256_file(root / "store.json")


def test_transfer_check_reports_the_paired_effect_of_pretraining(tmp_path: Path) -> None:
    from finsl.phase0.checks import check_transfer

    def row(pretrained: bool, folds: list[float], ids: list[int]) -> dict[str, Any]:
        return {
            "arm": "pretrained" if pretrained else "scratch",
            "vocabulary_size": 30,
            "pretrained": pretrained,
            "top5": sum(folds) / len(folds),
            "fold_ids": ids,
            "top5_folds": folds,
            "seeds": 3,
            "complete": True,
        }

    # The pretrained row lists its folds in another order; pairs are matched by fold ID.
    doc = {
        "schema": "finsl.cv-results/2",
        "runs": [
            row(True, [0.97, 0.88, 0.9, 0.95, 0.92], [4, 3, 2, 1, 0]),
            row(False, [0.9, 0.9, 0.9, 0.9, 0.9], [0, 1, 2, 3, 4]),
        ],
    }
    p = tmp_path / "cv.json"
    p.write_text(json.dumps(doc))
    (effect,) = check_transfer(p, 0.9, 30).metrics["pretraining_effect"]
    assert effect["vocabulary_size"] == 30
    assert effect["top5_difference"] == pytest.approx(0.024)
    assert effect["fold_difference_min"] == pytest.approx(-0.02)
    assert effect["fold_difference_max"] == pytest.approx(0.07)
    assert effect["folds_improved"] == 3
    doc["runs"].append(row(True, [0.9] * 5, [0, 1, 2, 3, 4]))
    p.write_text(json.dumps(doc))
    with pytest.raises(DataFormatError, match="two complete rows"):
        check_transfer(p, 0.9, 30)


def test_summary_of_an_incomplete_arm_ignores_the_missing_runs(tmp_path: Path) -> None:
    """Seed 1 lacks fold 4, the only fold with sign 2: its rate over the signs it tested is
    1.0, not 2/3 with sign 2 counted as failed."""
    from finsl.model.store import Store
    from finsl.model.train import _digest, summarise

    vocab = ["signbank:0", "signbank:1", "signbank:2"]
    fold_labels = {f: [0, 1] for f in range(5)}
    fold_labels[4] = [0, 1, 2]
    items = [
        {"label": vocab[c], "signer_id": f"s{f}", "fold": f}
        for f in range(5)
        for c in fold_labels[f]
    ]
    root = tmp_path / "store"
    root.mkdir()
    (root / "store.json").write_text("{}")
    store = Store(root, {"items": len(items)}, items, np.zeros((0, F.N_POINTS, 2), np.float16))
    fingerprint = {"vocabulary_sha256": _digest(vocab), "corpus_store_sha256": _sha(root)}
    offset = 0
    for f in range(5):
        y = np.array(fold_labels[f])
        idx = np.arange(offset, offset + len(y))
        offset += len(y)
        for seed in (0, 1):
            if seed == 1 and f == 4:
                continue
            d = tmp_path / "cv" / "runs" / f"scratch-seed{seed}-fold{f}"
            d.mkdir(parents=True)
            run = {"arm": "scratch", "pretrained": False, "seed": seed, "fold": f}
            (d / "run.json").write_text(json.dumps({**run, "fingerprint": fingerprint}))
            np.savez(d / "probs.npz", probs=np.eye(3, dtype=np.float32)[y], labels=y, items=idx)
    (row,) = summarise(store, vocab, tmp_path / "cv", seeds=[0, 1], min_size=3)["runs"]
    assert row["top1"] == 1.0 and not row["complete"]


def test_cross_validation_selects_the_epoch_on_held_out_training_signers(tmp_path: Path) -> None:
    from finsl.model.train import TrainConfig, cross_validate, signer_group

    rows, cache = _corpus(tmp_path)
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    st = open_store(tmp_path / "store")
    cfg = TrainConfig.from_dict(
        {
            "epochs": 8,
            "batch_size": 8,
            "warmup_epochs": 1,
            "val_groups": 1,
            "val_every": 4,
            "net": {"dim": 32, "blocks": 1, "heads": 2, "max_len": 32},
        }
    )
    vocab = ["signbank:100", "signbank:101", "signbank:102"]
    (run,) = cross_validate(
        st, vocab, cfg, tmp_path / "cv", seeds=[0], arms={"scratch": None}, folds=[0]
    )
    test_signers = {it["signer_id"] for it in st.items if it["fold"] == 0}
    (val,) = run["validation_signers"]
    assert val not in test_signers
    assert run["validation_clips"] == 18 and run["epoch"] in (4, 8)
    assert run["validation_score"] is not None and run["validation_score"] <= 0
    # Five signers of 18 tokens: one tested, one validating, three training.
    assert run["train_clips"] == 3 * 18 and run["test_clips"] == 18
    assert signer_group("cfinsl-2014_011_2") == "cfinsl-2014_011"


def test_training_returns_the_weights_of_the_best_scored_epoch(tmp_path: Path) -> None:
    from finsl.model.train import Example, TrainConfig, train_model

    rows, cache = _corpus(tmp_path, signers=2, reps=2)
    build_cache_store(
        rows,
        cache,
        tmp_path / "store",
        kind="corpus",
        fps=FPS,
        context_ms=0,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    st = open_store(tmp_path / "store")
    ex = [Example(st, i, int(it["label"][-1])) for i, it in enumerate(st.items)]
    cfg = TrainConfig.from_dict(
        {
            "epochs": 6,
            "batch_size": 4,
            "warmup_epochs": 1,
            "val_every": 2,
            "net": {"dim": 16, "blocks": 1, "heads": 2, "max_len": 32},
        }
    )
    snapshots: dict[int, dict[str, Any]] = {}
    scores = iter([0.5, 0.9, 0.9])  # epochs 2, 4, 6: the later of two equal scores wins

    def select(model: Any) -> float:
        epoch = 2 * (len(snapshots) + 1)
        snapshots[epoch] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return next(scores)

    model, epoch, _ = train_model(ex, 3, cfg, seed=1, select=select)
    assert epoch == 6 and model.training
    for k, v in model.state_dict().items():
        assert torch.equal(v, snapshots[6][k])
    scores = iter([0.5, 0.9, 0.1])
    snapshots.clear()
    model, epoch, _ = train_model(ex, 3, cfg, seed=1, select=select)
    assert epoch == 4
    assert all(torch.equal(v, snapshots[4][k]) for k, v in model.state_dict().items())


def _cv_store(tmp: Path) -> Any:
    rows, cache = _corpus(tmp)
    build_cache_store(
        rows,
        cache,
        tmp / "store",
        kind="corpus",
        fps=FPS,
        context_ms=200,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    return rows, cache, open_store(tmp / "store")


def _dict_store(rows: list[dict[str, Any]], cache: Path, out: Path, prefix: str) -> Any:
    dict_rows = [
        dict(r, clip_id=f"{prefix}:{k}", source="signbank", fold=None, category=None)
        for k, r in enumerate(rows)
    ]
    build_cache_store(
        dict_rows,
        cache,
        out,
        kind="dictionary",
        context_ms=0,
        fps=FPS,
        backend_meta=BACKEND,
        manifest_sha256="0" * 64,
    )
    return open_store(out)


SMALL_NET = {"dim": 16, "blocks": 1, "heads": 2, "max_len": 32}


def test_each_arm_chooses_its_learning_rate_on_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import finsl.model.train as T

    _, _, st = _cv_store(tmp_path)
    base = {"epochs": 2, "batch_size": 8, "warmup_epochs": 1, "net": SMALL_NET}
    T.pretrain(st, T.TrainConfig.from_dict(base), tmp_path / "pre", holdout_signers=1)
    backbone = tmp_path / "pre" / "backbone.pt"
    vocab = ["signbank:100", "signbank:101", "signbank:102"]
    grid = {**base, "lr_candidates": [0.001, 0.003, 0.01]}
    with pytest.raises(ConfigError, match="val_groups"):
        T.cross_validate(
            st, vocab, T.TrainConfig.from_dict(grid), tmp_path / "x", seeds=[0], arms={"s": None}
        )
    # Scratch scores best at 0.01; pretrained ties at 0.001 and 0.003 (the first wins).
    table = {
        False: {0.001: -2.0, 0.003: -1.5, 0.01: -1.0},
        True: {0.001: -0.5, 0.003: -0.5, 0.01: -3.0},
    }
    real = T.train_model
    seen: list[tuple[bool, float, int, float]] = []

    def fake(ex: Any, n: int, cfg: Any, seed: int, init: Any = None, *a: Any) -> Any:
        model, epoch, _ = real(ex, n, cfg, seed, init)
        seen.append((init is not None, cfg.lr, seed, cfg.backbone_lr_scale))
        return model, epoch, table[init is not None][cfg.lr]

    monkeypatch.setattr(T, "train_model", fake)
    cfg = T.TrainConfig.from_dict({**grid, "val_groups": 1, "backbone_lr_scale": 0.1})
    runs = T.cross_validate(
        st, vocab, cfg, tmp_path / "cv", seeds=[0], arms={"s": None, "p": backbone}, folds=[0]
    )
    by_arm = {r["arm"]: r for r in runs}
    assert by_arm["s"]["lr"] == 0.01 and by_arm["p"]["lr"] == 0.001
    assert by_arm["s"]["validation_score"] == -1.0 and by_arm["p"]["validation_score"] == -0.5
    assert by_arm["p"]["validation_scores_by_lr"] == {"0.001": -0.5, "0.003": -0.5, "0.01": -3.0}
    # Same seed for every candidate, in both arms.
    assert {x[2] for x in seen} == {0} and len(seen) == 6
    with pytest.raises(ConfigError, match="positive"):
        T.TrainConfig.from_dict({"lr_candidates": [0.001, 0]})
    assert T.TrainConfig.from_dict({"lr_candidates": 0.002}).lr_candidates == (0.002,)


def test_backbone_learning_rate_scale_applies_to_the_backbone_only(tmp_path: Path) -> None:
    from finsl.model.train import Example, TrainConfig, load_backbone, pretrain, train_model

    _, _, st = _cv_store(tmp_path)
    base = {"epochs": 2, "batch_size": 8, "warmup_epochs": 1, "net": SMALL_NET}
    pretrain(st, TrainConfig.from_dict(base), tmp_path / "pre", holdout_signers=1)
    frozen = TrainConfig.from_dict({**base, "backbone_lr_scale": 0.0})
    init = load_backbone(tmp_path / "pre" / "backbone.pt", frozen, st)
    ex = [Example(st, i, int(it["label"][-1])) for i, it in enumerate(st.items)]
    heads = []
    for epochs in (1, 3):
        cfg = TrainConfig.from_dict({**base, "epochs": epochs, "backbone_lr_scale": 0.0})
        model, _, _ = train_model(ex, 3, cfg, 0, init)
        trained = model.state_dict()
        assert all(torch.equal(trained[k], v) for k, v in init.items())
        heads.append(trained["head.weight"])
    # The classifier keeps learning at the full rate.
    assert not torch.equal(heads[0], heads[1])


def test_fingerprint_keeps_defaults_out_and_refuses_runs_from_before_min_window(
    tmp_path: Path,
) -> None:
    from finsl.model.train import TrainConfig, run_fingerprint

    _, _, st = _cv_store(tmp_path)
    vocab = ["signbank:100"]
    bb = tmp_path / "backbone.pt"
    bb.write_bytes(b"weights")

    def fp(cfg: TrainConfig, backbone: Path | None = None) -> str:
        return str(run_fingerprint(st, vocab, cfg, None, backbone)["train_config_sha256"])

    # Hashes of these configurations as saved by runs made before min_window, which changed
    # the views every run trains and tests on; such runs must not be reused.
    assert fp(TrainConfig()) != "32c585bc2d3a67721df16359fcec2057326fcd4bc6691b0338e4477259b8a0e9"
    v3 = TrainConfig.from_dict({"val_groups": 2, "epochs": 60})
    assert fp(v3, bb) != "de2c67b7f45e2c769ce8398eb20544f3e0746cee07115093d1bf3e76fd641406"
    assert fp(TrainConfig()) == "cc5ca61965a669ce97e07c796a5296f5dd89cabb94ad4e1b4e2c4c97abcd0de0"
    # A backbone rate changes only the pretrained arm's fingerprint.
    scaled = TrainConfig.from_dict({"val_groups": 2, "epochs": 60, "backbone_lr_scale": 0.1})
    assert fp(scaled) == fp(v3) and fp(scaled, bb) != fp(v3, bb)


def test_citation_scores_are_class_balanced_over_the_first_signs() -> None:
    from finsl.model.train import _citation_scores

    # Four clips of signs 0, 0, 1, 2 over a vocabulary of three signs.
    probs = np.array(
        [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.2, 0.3], [0.1, 0.1, 0.8]], np.float32
    )
    y = np.array([0, 0, 1, 2])
    two = _citation_scores([(probs, y)], 2)
    # Within the first two signs: sign 0 right once of twice, sign 1 wrong (0.5 > 0.2).
    assert two["citation_top1"] == pytest.approx(0.25)
    assert two["citation_top5"] == 1.0 and two["citation_signs"] == 2
    three = _citation_scores([(probs, y), (probs, y)], 3)
    assert three["citation_top1"] == pytest.approx((0.5 + 0 + 1) / 3, abs=1e-4)
    assert three["citation_runs"] == 2
    # A run without citation results leaves the figure out rather than mixing run sets.
    assert _citation_scores([(probs, y), None], 3)["citation_top5"] is None


def test_citation_clips_are_held_out_of_training_and_tested(tmp_path: Path) -> None:
    from finsl.model.train import TrainConfig, cross_validate, dictionary_examples, summarise

    rows, cache, st = _cv_store(tmp_path)
    cit = _dict_store(rows[:6], cache, tmp_path / "cit", "signbank")
    # The same clips in a second store, plus another signer's recordings.
    other = [dict(r, signer_id="signer-9") for r in rows[:3]]
    train_dict = _dict_store(rows[:6] + other, cache, tmp_path / "dict", "signbank")
    lab = {"signbank:100": 0, "signbank:101": 1, "signbank:102": 2}
    kept = dictionary_examples(train_dict, lab, set(), cit)
    assert {train_dict.items[e.index]["signer_id"] for e in kept} == {"signer-9"}
    # An unknown signer may be anyone: it is held out against every signer of the sign.
    anon = _dict_store(
        [dict(r, signer_id=None) for r in rows[:1]], cache, tmp_path / "anon", "anon"
    )
    assert all(
        train_dict.items[e.index]["label"] != "signbank:100"
        for e in dictionary_examples(train_dict, lab, set(), anon)
    )
    cfg = TrainConfig.from_dict(
        {"epochs": 12, "batch_size": 16, "warmup_epochs": 1, "net": {**SMALL_NET, "dim": 32}}
    )
    vocab = list(lab)
    with pytest.raises(DataFormatError, match="not a dictionary store"):
        cross_validate(st, vocab, cfg, tmp_path / "x", seeds=[0], arms={"s": None}, citation=st)
    (run,) = cross_validate(
        st,
        vocab,
        cfg,
        tmp_path / "cv",
        seeds=[0],
        arms={"s": None},
        dictionary=train_dict,
        citation=cit,
        folds=[0],
    )
    assert run["citation_store"]["items"] == 6 and "path" not in run["citation_store"]
    with np.load(tmp_path / "cv" / "runs" / "s-seed0-fold0" / "citation_probs.npz") as z:
        assert z["probs"].shape == (6, 3) and sorted(z["labels"]) == [0, 0, 1, 1, 2, 2]
    doc = summarise(st, vocab, tmp_path / "cv", seeds=[0], min_size=2, step=1)
    # One fold of five: the arm is incomplete, so no citation figure is given.
    assert all(r["citation_top5"] is None and r["citation_runs"] == 0 for r in doc["runs"])
    # Resuming without the citation store would train on its clips: refused.
    with pytest.raises(ConfigError, match="citation store"):
        cross_validate(
            st,
            vocab,
            cfg,
            tmp_path / "cv",
            seeds=[0],
            arms={"s": None},
            dictionary=train_dict,
            folds=[0],
        )
    # A resumed job must test on the same citation clips as the saved runs ...
    cit2 = _dict_store(rows[:3], cache, tmp_path / "cit2", "signbank")
    with pytest.raises(ConfigError, match="citation store"):
        cross_validate(
            st,
            vocab,
            cfg,
            tmp_path / "cv",
            seeds=[0],
            arms={"s": None},
            dictionary=train_dict,
            citation=cit2,
            folds=[0],
        )
    # ... and a summary refuses runs tested on different citation stores.
    cross_validate(
        st,
        vocab,
        cfg,
        tmp_path / "cv",
        seeds=[0],
        arms={"s": None},
        dictionary=train_dict,
        citation=cit2,
        folds=[1],
    )
    with pytest.raises(ConfigError, match="different citation stores"):
        summarise(st, vocab, tmp_path / "cv", seeds=[0], min_size=2, step=1)


def test_a_diverged_validation_score_never_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import finsl.model.train as T

    _, _, st = _cv_store(tmp_path)
    real = T.train_model
    scores = {0.01: float("nan"), 0.001: -2.0}

    def fake(ex: Any, n: int, cfg: Any, seed: int, *a: Any) -> Any:
        model, epoch, _ = real(ex, n, cfg, seed)
        return model, epoch, scores[cfg.lr]

    monkeypatch.setattr(T, "train_model", fake)
    cfg = T.TrainConfig.from_dict(
        {
            "epochs": 1,
            "batch_size": 8,
            "warmup_epochs": 1,
            "val_groups": 1,
            "lr_candidates": [0.01, 0.001],
            "net": SMALL_NET,
        }
    )
    vocab = ["signbank:100", "signbank:101", "signbank:102"]
    (run,) = T.cross_validate(
        st, vocab, cfg, tmp_path / "cv", seeds=[0], arms={"s": None}, folds=[0]
    )
    assert run["lr"] == 0.001 and run["validation_scores_by_lr"] == {"0.01": None, "0.001": -2.0}
    with pytest.raises(ConfigError, match="duplicates"):
        T.TrainConfig.from_dict({"lr_candidates": [0.001, 0.001]})
    with pytest.raises(ConfigError, match="duplicates"):
        T.TrainConfig.from_dict({"lr_candidates": [0.001, 0.0010000001]})
    with pytest.raises(ConfigError, match="cross-validation"):
        T.pretrain(st, cfg, tmp_path / "pre")


def test_summary_reports_seed_averaged_and_frequency_adjusted_scores(tmp_path: Path) -> None:
    """Each fold tests four tokens of sign 0 and one of sign 1, so sign 0 has four times the
    training tokens of sign 1 and the four unseen signs count as one token each. Seed 0
    always ranks sign 0 first; seed 1 ranks the true sign first. Averaged, both signs are
    right; divided by the training frequency, sign 1 wins every token."""
    from finsl.model.store import Store
    from finsl.model.train import _digest, summarise

    vocab = [f"signbank:{i}" for i in range(6)]
    labels = [0, 0, 0, 0, 1]
    items = [{"label": vocab[c], "signer_id": f"s{f}", "fold": f} for f in range(5) for c in labels]
    root = tmp_path / "store"
    root.mkdir()
    (root / "store.json").write_text("{}")
    store = Store(root, {"items": len(items)}, items, np.zeros((0, F.N_POINTS, 2), np.float16))
    fingerprint = {"vocabulary_sha256": _digest(vocab), "corpus_store_sha256": _sha(root)}
    seed0 = [0.5, 0.4, 0.03, 0.03, 0.02, 0.02]
    seed1 = {0: [0.6, 0.3, 0.04, 0.03, 0.02, 0.01], 1: [0.3, 0.6, 0.04, 0.03, 0.02, 0.01]}
    y = np.array(labels)
    for f in range(5):
        idx = np.arange(5 * f, 5 * f + 5)
        for seed in (0, 1):
            probs = np.array([seed0 if seed == 0 else seed1[c] for c in labels], np.float32)
            d = tmp_path / "cv" / "runs" / f"scratch-seed{seed}-fold{f}"
            d.mkdir(parents=True)
            run = {"arm": "scratch", "pretrained": False, "seed": seed, "fold": f}
            (d / "run.json").write_text(json.dumps({**run, "fingerprint": fingerprint}))
            np.savez(d / "probs.npz", probs=probs, labels=y, items=idx)
    doc = summarise(store, vocab, tmp_path / "cv", seeds=[0, 1], min_size=6)
    (row,) = doc["runs"]
    assert row["top1"] == 0.75
    assert row["top1_adjusted"] == 0.5
    (avg,) = doc["averaged"]["scratch"]
    assert avg["models"] == 2 and avg["top1"] == 1.0 and avg["top1_adjusted"] == 0.5
    assert doc["averaged"]["all_arms"] is None
