"""Features, feature stores, network and cross-validation (M1) on synthetic signers."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from finsl.landmarks.cache import cache_key, entry_path
from finsl.landmarks.format import LandmarkSequence
from finsl.model import features as F
from finsl.model.store import build_corpus_store, build_gislr_store, gislr_frames, open_store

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


def test_missing_points_stay_nan_and_presence_reports_them() -> None:
    rng = np.random.default_rng(0)
    parts = _signer_frames(8, 0, rng)
    parts["left_hand"][3:5] = np.nan
    res = F.featurise(_raw(parts), FPS)
    assert res is not None
    feats, _ = res
    pres = F.presence(feats)
    li = F.PRESENCE_PARTS.index("left_hand")
    assert not pres[3, li] and not pres[4, li] and pres[2, li]
    assert np.isnan(feats[3, F.SLICES["left_hand"]]).all()


def test_resample_uses_timestamps_and_never_invents_frames() -> None:
    pts = np.arange(7, dtype=np.float32)[:, None, None] * np.ones((1, F.N_POINTS, 2), np.float32)
    t = np.array([0, 20, 40, 60, 80, 100, 120])  # 50 fps
    out = F.resample(pts, t, 25.0)
    assert out.shape[0] == 4  # 0, 40, 80, 120 ms
    assert list(out[:, 0, 0]) == [0, 2, 4, 6]


def test_left_dominant_signer_is_mirrored_to_right_dominant() -> None:
    rng = np.random.default_rng(1)
    right = F.featurise(_raw(_signer_frames(30, 1, rng)), FPS)
    left = F.featurise(_raw(_signer_frames(30, 1, rng, left_dominant=True)), FPS)
    assert right is not None and left is not None
    assert right[1] is False and left[1] is True
    # After mirroring, the moving hand is the right hand in both, on the same path.
    rw = right[0][:, F.SLICES["right_hand"].start]
    lw = left[0][:, F.SLICES["right_hand"].start]
    assert np.allclose(rw, lw, atol=0.1)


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
    seq.meta = {"backend": BACKEND, "video_sha256": sha, "crop": None}
    p = entry_path(cache, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    seq.save(p)


def _corpus(
    tmp: Path, signers: int = 5, classes: int = 3, reps: int = 6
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
    meta = build_corpus_store(
        rows,
        cache,
        tmp_path / "store",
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
    meta = build_gislr_store(z, tmp_path / "g", fps=FPS, source_fps=30.0)
    assert meta["items"] == 4 and meta["labels"] == ["gislr:a", "gislr:b"]
    st = open_store(tmp_path / "g")
    assert st.items[0]["label"] == "gislr:a" and st.items[0]["source"] == "gislr"
    assert st.items[0]["length"] == 10  # 12 frames at 30 fps -> 10 at 25 fps


# ----------------------------------------------------------------- network and training

torch = pytest.importorskip("torch")


def test_network_ignores_padding() -> None:
    from finsl.model.net import NetConfig, SignNet

    torch.manual_seed(0)
    net = SignNet(3, NetConfig(dim=32, blocks=1, heads=2, max_len=16)).eval()
    rng = np.random.default_rng(0)
    clip = torch.from_numpy(F.featurise(_raw(_signer_frames(10, 0, rng)), FPS)[0])  # type: ignore[index]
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
    build_corpus_store(
        rows,
        cache,
        tmp_path / "store",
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
    doc = summarise(st, vocab, tmp_path / "cv", min_size=2, step=1)
    assert doc["schema"] == "finsl.cv-results/1"
    sizes = {(r["arm"], r["vocabulary_size"]) for r in doc["runs"]}
    assert ("scratch", 2) in sizes and ("pretrained", 3) in sizes
    assert all(len(r["top5_folds"]) == 2 for r in doc["runs"])
    # Resuming skips finished runs.
    again = cross_validate(
        st, vocab, cfg, tmp_path / "cv", seeds=[0], arms={"scratch": None}, folds=[0]
    )
    assert again[0]["top1"] == runs[0]["top1"]


def test_transfer_check_reads_cv_results(tmp_path: Path) -> None:
    from finsl.phase0.checks import check_transfer

    doc = {
        "schema": "finsl.cv-results/1",
        "runs": [
            {"arm": "a", "vocabulary_size": 30, "pretrained": True, "top5_folds": [0.95] * 5},
            {"arm": "b", "vocabulary_size": 30, "pretrained": False, "top5_folds": [0.85] * 5},
        ],
    }
    p = tmp_path / "cv.json"
    p.write_text(json.dumps(doc))
    res = check_transfer(p, 0.9, 30)
    assert res.status == "pass"


def test_training_does_not_depend_on_worker_processes(tmp_path: Path) -> None:
    from finsl.model.train import Example, TrainConfig, train_model

    rows, cache = _corpus(tmp_path, signers=2, reps=2)
    build_corpus_store(
        rows,
        cache,
        tmp_path / "store",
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
        states.append(train_model(ex, 3, cfg, seed=5).state_dict())
    for k in states[0]:
        assert torch.allclose(states[0][k].float(), states[1][k].float(), atol=1e-5), k
