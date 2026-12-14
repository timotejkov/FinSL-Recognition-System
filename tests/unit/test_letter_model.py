"""Letter samples, the letter classifier and its check on people it has not seen."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from finsl import letters as C  # noqa: E402
from finsl.cli import main  # noqa: E402
from finsl.errors import ConfigError, DataFormatError, InputMissingError  # noqa: E402
from finsl.model import features  # noqa: E402
from finsl.model import letters as L  # noqa: E402
from finsl.model import tagger as G  # noqa: E402
from finsl.model.store import LAYOUT, open_store  # noqa: E402

FPS = 25.0
POSE = features.SLICES["pose"].start
SHAPES = np.random.default_rng(7).normal(0, 1, (len(L.ALPHABET), features.N_HAND, 2))
CFG = L.LetterConfig(dim=32, blocks=1, epochs=40, batch=16)


@dataclass
class HandUp:
    """Stands in for a tagger: a letter is where a hand is found."""

    fps: float = FPS

    def segments(self, clip: np.ndarray, single: bool = False) -> list[tuple[int, int]]:
        assert single
        up = np.isfinite(clip[:, :42, 0]).any(axis=1).astype(int)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], up, [0]])))
        return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _frame(letter: str | None, person: int, left: bool, rng: np.random.Generator) -> np.ndarray:
    """A person in the picture, with a hand held up in the shape of ``letter`` or none."""
    size = 0.8 + 0.2 * person  # people differ in how large they are in the picture
    centre = np.array([0.5 + 0.05 * person, 0.4])
    points = np.full((features.N_POINTS, 2), np.nan, np.float32)
    points[POSE + features.L_SHOULDER] = centre + size * np.array([0.1, 0.0])
    points[POSE + features.R_SHOULDER] = centre - size * np.array([0.1, 0.0])
    if letter is not None:
        shape = SHAPES[L.ALPHABET.index(letter)] * 0.02 + rng.normal(0, 0.002, (21, 2))
        shape[0] = 0.0
        hand = np.array([-0.12, -0.1]) + shape
        if left:
            hand[:, 0] = -hand[:, 0]
        part = features.SLICES["left_hand" if left else "right_hand"]
        points[part] = centre + size * hand
    return points


def _session(
    root: Path,
    name: str,
    person: int,
    *,
    hand: str = "right",
    purpose: str = C.PURPOSE,
    rounds: int = 2,
    keys: dict[int, str] | None = None,
    empty: tuple[int, ...] = (),
    held: tuple[int, ...] = (),
) -> Path:
    """A capture session: for every prompt half a second of rest, the letter for a second,
    rest again, then the key. ``keys`` gives other keys than done, by prompt; in ``empty``
    prompts no hand comes up, before ``held`` ones the hand is not lowered."""
    folder = root / name
    folder.mkdir(parents=True)
    rng = np.random.default_rng(person)
    header = {
        "schema": C.SESSION_SCHEMA,
        "purpose": purpose,
        "signer": f"L{person:02d}",
        "hand": hand,
    }
    (folder / "session.json").write_text(json.dumps(header), encoding="utf-8")
    events: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []
    programme = [a for _ in range(rounds) for a in rng.permutation(L.ALPHABET)]
    for n, letter in enumerate(programme):
        prompt = {"event": "prompt", "n": n, "letter": str(letter), "t": len(frames) * 40}
        events.append({**prompt, "hand_down": False} if n in held else prompt)
        shown = None if n in empty else str(letter)
        before = str(programme[n - 1]) if n in held else None
        frames += [_frame(before, person, hand == "left", rng) for _ in range(12)]
        frames += [_frame(shown, person, hand == "left", rng) for _ in range(25)]
        after = shown if n + 1 in held else None
        frames += [_frame(after, person, hand == "left", rng) for _ in range(8)]
        key = (keys or {}).get(n, C.DONE)
        events.append({"event": "key", "key": key, "n": n, "t": len(frames) * 40})
    events.append({"event": "finished", "t": len(frames) * 40})
    with open(folder / "events.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    np.savez(
        folder / "stream.npz",
        t_ms=np.arange(len(frames), dtype=np.int64) * 40,
        points=np.stack(frames),
        aspect=1.0,
    )
    return folder


@pytest.fixture(scope="module")
def sessions(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    root = tmp_path_factory.mktemp("letters")
    return [
        _session(root, "L01-001", 1),
        _session(root, "L02-001", 2, hand="left"),
        _session(root, "L03-001", 3, keys={0: "again", 1: "cannot"}, empty=(2,), held=(5,)),
    ]


def _store(sessions: list[Path], out: Path) -> dict[str, Any]:
    return L.build_letter_store(sessions, HandUp(), out, tagger_sha256="0" * 64)  # type: ignore[arg-type]


def test_a_store_holds_each_letter_sample_with_its_cut(
    sessions: list[Path], tmp_path: Path
) -> None:
    meta = _store(sessions, tmp_path / "store")
    store = open_store(tmp_path / "store")
    # Two prompts of the third person ended by another key, and in one no hand came up.
    assert meta["report"]["samples"] == 3 * 58 - 2 and meta["report"]["no_cut"] == 1
    assert meta["report"]["kept"] == len(store.items) == 3 * 58 - 3
    assert meta["source_kind"] == "letters" and [s["kept"] for s in meta["sessions"]] == [
        58,
        58,
        55,
    ]
    item = store.items[0]
    assert item["label"] == f"letter:{item['letter']}" and item["signer"] == "L01"
    # The sample is the stream from prompt to key; the span is the hand held up in it,
    # which here goes down eight frames before the key.
    assert item["length"] == 45 and item["span"] == [12, 37] and item["after_key"] == -8
    assert meta["report"]["after_key"] == [-8.0, -8.0, -8.0]
    assert {it["hands"] for it in store.items if it["signer"] == "L02"} == {"left"}
    # A hand that stays up into the next letter: the cut of the first ends where the next
    # appears, and of the next only the last second before the key is the letter.
    third = [it for it in store.items if it["signer"] == "L03"]
    assert meta["report"]["held_over"] == 1 == meta["report"]["hand_not_down"]
    assert [it["hand_down"] for it in third[:3]] == [True, True, False]
    assert (third[1]["span"], third[1]["after_key"]) == ([12, 45], 0)
    assert (third[2]["span"], third[2]["after_key"]) == ([20, 37], -8)


def test_only_letter_samples_are_taken(sessions: list[Path], tmp_path: Path) -> None:
    test_set = _session(tmp_path, "S01-001", 4, purpose="test", rounds=1)
    with pytest.raises(DataFormatError, match="only letter samples are trained on"):
        _store([sessions[0], test_set], tmp_path / "store")
    assert not (tmp_path / "store" / "store.json").exists()
    header = json.loads((test_set / "session.json").read_text(encoding="utf-8"))
    del header["purpose"]  # a recording from before sessions said what they are for
    (test_set / "session.json").write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(DataFormatError, match="purpose None"):
        L.session_samples(test_set)
    with pytest.raises(InputMissingError):
        L.session_samples(tmp_path / "nowhere")
    with pytest.raises(ConfigError):
        _store([], tmp_path / "store")


def test_the_view_of_a_hand_is_the_same_wherever_and_however_large_it_is() -> None:
    rng = np.random.default_rng(0)
    near = np.stack([_frame("K", 1, False, rng) for _ in range(10)])
    far = (near - 0.5) * 0.5 + np.array([0.2, 0.3], np.float32)
    a, b = L.hand_view(near, (0, 10), False), L.hand_view(far, (2, 9), False)
    assert a is not None and b is not None and a.shape == (10, L.N_VIEW, 2)
    assert np.allclose(a[2:9], b, atol=1e-4)
    # A left hand is seen as the right hand it mirrors.
    rng = np.random.default_rng(0)
    left = np.stack([_frame("K", 1, True, rng) for _ in range(10)])
    mirrored = L.hand_view(left, (0, 10), True)
    assert mirrored is not None and np.allclose(mirrored[:, :-1], a[:, :-1], atol=1e-4)
    # Measured in its own size, a larger hand on the same shoulders is the same hand.
    large = near.copy()
    large[:, :21] = near[:, :1] + (near[:, :21] - near[:, :1]) * 1.5
    own, own_large = (
        L.hand_view(near, (0, 10), False, True),
        L.hand_view(large, (0, 10), False, True),
    )
    assert own is not None and own_large is not None and np.allclose(own, own_large, atol=1e-4)
    assert not np.allclose(a, L.hand_view(large, (0, 10), False), atol=1e-2)  # type: ignore[arg-type]
    # Nothing to see: the other hand, no shoulders, a hand in too few frames.
    assert L.hand_view(left, (0, 10), False) is None
    gone = near.copy()
    gone[:6, :21] = np.nan
    assert L.hand_view(gone, (0, 10), False) is None
    no_shoulders = near.copy()
    no_shoulders[:, POSE:] = np.nan
    assert L.hand_view(no_shoulders, (0, 10), False) is None
    # A long letter keeps frames over its whole length.
    long = np.arange(100, dtype=np.float32)[:, None, None] * np.ones((1, L.N_VIEW, 2), np.float32)
    kept = L.fitted(long, 48)
    assert len(kept) == 48 and kept[0, 0, 0] == 0 and kept[-1, 0, 0] == 99
    assert L.fitted(long[:20], 48) is not None and len(L.fitted(long[:20], 48)) == 20


def test_letters_of_a_person_left_out_are_named(sessions: list[Path], tmp_path: Path) -> None:
    _store(sessions, tmp_path / "store")
    store = open_store(tmp_path / "store")
    report = L.check(store, CFG, seeds=(0,))
    assert report["people"] == 3 and report["seeds"] == [0]
    assert report["own_size"]["config"]["own_size"] is True
    for name in ("classifier", "per_frame", "own_size"):
        part = report[name]
        assert part["samples"] == 171 == sum(p["samples"] for p in part["per_person"].values())
        assert part["right"] == sum(row["right"] for row in part["per_letter"].values())
        assert part["right"] / part["samples"] > 0.9 and part["right_by_seed"] == [part["right"]]
        low, high = part["interval"]
        assert low < part["right"] / part["samples"] <= high
        at = part["at"]["0.5"]
        assert at["right"] <= at["answered"] <= part["samples"]
        assert sum(n for _, _, n in part["confused"]) <= part["samples"] - part["right"]
    assert report["per_frame"]["config"]["sequence"] is False
    one = replace(store, items=[it for it in store.items if it["signer"] == "L01"])
    with pytest.raises(ConfigError, match="two people"):
        L.check(one, CFG)
    with pytest.raises(ConfigError, match="seed"):
        L.check(store, CFG, seeds=())
    assert L.interval(0, 0) is None and L.interval(95, 100) == [0.8882, 0.9785]


def test_a_fitted_letter_model_is_saved_and_names_a_cut(
    sessions: list[Path], tmp_path: Path
) -> None:
    _store(sessions, tmp_path / "store")
    store = open_store(tmp_path / "store")
    doc = L.fit_letters(store, tmp_path / "model", CFG)
    assert doc["samples"] == 171 and doc["people"] == 3
    model = L.load_letters(tmp_path / "model" / "letters.pt")
    assert model.fps == FPS
    right = 0
    for i, it in enumerate(store.items[:40]):
        probs = model.classify(store.clip(i), (it["span"][0], it["span"][1]), it["hands"] == "left")
        assert probs is not None and abs(float(probs.sum()) - 1) < 1e-6
        right += model.letters[int(probs.argmax())] == it["letter"]
    assert right >= 38
    assert model.classify(store.clip(0), (0, 5), False) is None  # no hand in these frames
    few = replace(store, items=[it for it in store.items if it["letter"] != "Ö"])
    with pytest.raises(ConfigError, match="no sample of Ö"):
        L.fit_letters(few, tmp_path / "other", CFG)
    with pytest.raises(InputMissingError):
        L.load_letters(tmp_path / "none.pt")
    torch.save({"schema": "other"}, tmp_path / "other.pt")
    with pytest.raises(DataFormatError):
        L.load_letters(tmp_path / "other.pt")


def test_cli_stores_checks_and_fits_letters(
    sessions: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    net = G.TaggerNet(8, 1)
    torch.save(
        {"schema": G.TAGGER_SCHEMA, "layout": LAYOUT, "dim": 8, "layers": 1, "fps": FPS,
         "delay": 6, "reference_frames": 75, "begin": 0.2, "state": net.state_dict()},
        tmp_path / "tagger.pt",
    )  # fmt: skip
    store = ["--out", str(tmp_path / "cut"), "--quiet", "--tagger", str(tmp_path / "tagger.pt")]
    assert main(["model", "store", "letters", "--sessions", *map(str, sessions), *store]) == 0
    report = json.loads(capsys.readouterr().out)["report"]
    # An untrained tagger cuts what it will: every sample is kept or counted as left out.
    assert report["kept"] + report["no_cut"] + report["no_hand"] == report["samples"] == 172
    _store(sessions, tmp_path / "store")
    args = ["--store", str(tmp_path / "store"), "--device", "cpu", "--quiet"]
    check = ["model", "letters", "check", *args, "--seed", "0"]
    assert main([*check, "--out", str(tmp_path / "check.json")]) == 0
    assert json.loads((tmp_path / "check.json").read_text())["seeds"] == [0]
    assert main(["model", "letters", "fit", *args, "--out", str(tmp_path / "model")]) == 0
    assert (tmp_path / "model" / "letters.pt").is_file()
    assert main(["model", "letters", "check", "--store", str(tmp_path / "nowhere")]) == 3
