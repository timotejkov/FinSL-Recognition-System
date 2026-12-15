"""The library interface: signs made one at a time in front of a camera, in a video or in
landmarks the caller already has, each returned as a result document.

    from finsl import Recognizer

    rec = Recognizer.load(models=["model.pt"], tagger="tagger.pt",
                          vocabulary=30, min_confidence=0.3)
    for result in rec.stream(camera=0):          # or rec.recognize_video("clip.mp4")
        print(result["status"], result["candidates"][:1])

The recogniser finds where a sign starts and ends itself (:mod:`finsl.model.tagger`), names
it with the sign classifier and answers among the signs of the caller's ``vocabulary``
(:func:`finsl.model.spot.answer`): ``status`` is ``recognised`` with the best candidates,
or ``unknown`` when the best one is below ``min_confidence``, the model takes the movement
for another sign, or no hand was visible. Everything runs on this computer.

The model tells the variants of a sign apart as Suomen Signbank lists them
(``KATSOA(O_eteen)``, ``KATSOA(O_taakse)``); the answer is the sign, with the variant the
model thinks it saw.

A result is a ``finsl.result/2`` document (``finsl/schemas/result.schema.json``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .data.glosses import sign_name
from .errors import ConfigError, InputMissingError
from .io_utils import sha256_file
from .model import features
from .model.letters import LetterModel, load_letters
from .model.spot import answer, by_sign, first_signs, sign_numbers
from .model.tagger import Tagger, load_tagger
from .model.train import SignModel, load_models

RESULT_SCHEMA = "finsl.result/2"
# The models are trained on data under CC BY-NC-SA 4.0 and carry its terms.
MODEL_LICENSE = "CC-BY-NC-SA-4.0"
_WRISTS = [features.SLICES["right_hand"].start, features.SLICES["left_hand"].start]


class Recognizer:
    """Recognises signs made one at a time.

    ``vocabulary`` says which of the model's signs may be answered: None for all, a number
    N for the first N (the model lists its signs by how often they occur in the corpus),
    or a list of Signbank ids such as ``"signbank:1591"``. A sign is listened for in all
    the variants the model has of it, also when the list names one of them. It can be
    changed at any time with :meth:`listen_for`; the model is not retrained. With ``strict``, a movement the
    model takes for a sign outside the vocabulary is ``unknown`` even when a sign of the
    vocabulary would pass ``min_confidence``: for a caller that listens for a few signs
    while others are made too. ``min_confidence`` and ``strict`` can be set at any time.
    ``hand`` is the signer's signing hand, ``right`` or ``left``; a change to it takes
    effect at the next :meth:`reset`. ``model_id`` names the files the model came from
    in every result.

    A result is given for every movement the tagger cuts as a sign, so also for a reach or
    a scratch, and none for a sign it did not cut. A model fitted with an extra class for
    other signs can call such a movement ``unknown`` by itself; a model without one can
    only by ``min_confidence``.

    With a letter model (:meth:`load_letters`) the same recogniser names fingerspelled
    letters made one at a time: the results have ``task`` ``letters``, a candidate's
    ``sign_id`` is ``letter:A`` and its ``gloss`` the letter, and ``vocabulary`` is a
    number of letters from A or a list of such ids. A letter model has no class for
    movements that are not letters."""

    def __init__(
        self,
        model: SignModel | LetterModel,
        tagger: Tagger,
        vocabulary: int | list[str] | None = None,
        min_confidence: float = 0.5,
        strict: bool = False,
        hand: str = "right",
        candidates: int = 5,
        model_id: str = "",
        landmarks: dict[str, Any] | None = None,
    ) -> None:
        if not 0 <= min_confidence <= 1:
            raise ConfigError("min_confidence must be between 0 and 1")
        if candidates < 1:
            raise ConfigError("candidates must be 1 or more")
        if hand not in ("right", "left"):
            raise ConfigError(f"hand must be right or left, not {hand!r}")
        if isinstance(model, LetterModel) and model.fps != tagger.fps:
            # The letter model learnt from cuts at its tagger's frame rate.
            raise ConfigError(
                f"the letter model is for {model.fps:g} frames a second, "
                f"the tagger for {tagger.fps:g}"
            )
        self.model, self.tagger = model, tagger
        self.min_confidence, self.strict, self.hand = min_confidence, strict, hand
        self.candidates, self.model_id = candidates, model_id
        self._landmarks = landmarks or {}
        self._backend: Any = None
        self._sign_of = sign_numbers(model.glosses)
        self.listen_for(vocabulary)
        self.reset()

    @classmethod
    def load(cls, models: Iterable[str | Path], tagger: str | Path, **settings: Any) -> Recognizer:
        """A recogniser from files: one or more fits of the sign model (``finsl model
        fit``; several are averaged) and a tagger (``finsl model tagger``)."""
        paths = [Path(p) for p in models]
        if not paths:
            raise ConfigError("at least one model file is needed")
        model, cutter = load_models(paths), load_tagger(Path(tagger))
        digest = "+".join(sha256_file(p)[:12] for p in [*paths, Path(tagger)])
        return cls(model, cutter, model_id=digest, **settings)

    @classmethod
    def load_letters(cls, letters: str | Path, tagger: str | Path, **settings: Any) -> Recognizer:
        """A recogniser of fingerspelled letters from files: a letter model (``finsl model
        letters fit``) and a tagger."""
        paths = [Path(letters), Path(tagger)]
        model, cutter = load_letters(paths[0]), load_tagger(paths[1])
        digest = "+".join(sha256_file(p)[:12] for p in paths)
        return cls(model, cutter, model_id=digest, **settings)

    def listen_for(self, vocabulary: int | list[str] | None) -> None:
        """Change the signs that may be answered (see the class)."""
        ids, sign_of = self.model.signs, self._sign_of
        count = max(sign_of) + 1
        if vocabulary is None:
            allowed = list(range(len(ids)))
        elif isinstance(vocabulary, int):
            if not 1 <= vocabulary <= count:
                raise ConfigError(f"the model has {count} signs, not {vocabulary}")
            allowed = first_signs(sign_of, vocabulary)
        else:
            unknown = sorted(set(vocabulary) - set(ids))
            if unknown or not vocabulary or len(set(vocabulary)) != len(vocabulary):
                raise ConfigError(
                    f"not signs of this model: {', '.join(unknown[:5])}"
                    if unknown
                    else "the vocabulary must name at least one sign, each once"
                )
            named = {sign_of[ids.index(s)] for s in vocabulary}
            allowed = [i for i, sign in enumerate(sign_of) if sign in named]
        self._allowed = allowed

    def reset(self) -> None:
        """Forget the stream so far, before frames of another one are fed."""
        from .demo import TagRecogniser  # the cutting and naming the demo shows

        self._live = TagRecogniser(self.model, self.tagger, hand=self.hand, single=True)
        self._hands: deque[tuple[int, bool]] = deque(maxlen=4096)

    def feed(self, t_ms: int, points: np.ndarray) -> list[dict[str, Any]]:
        """Add one frame: its time in ms (increasing) and its landmark points in the
        stored layout (``finsl.demo.frame_points`` makes them from the landmark backend's
        output). Returns the results of the signs that ended with it, usually none."""
        self._hands.append((t_ms, bool(np.isfinite(points[_WRISTS, 0]).any())))
        self._live.feed(t_ms, points)
        return [self._result(*cut) for cut in self._live.take_cuts()]

    def end(self) -> list[dict[str, Any]]:
        """The stream ended: the result of a sign that was still going on, if any."""
        while self._live.end() is not None:
            pass
        return [self._result(*cut) for cut in self._live.take_cuts()]

    def recognize_points(
        self, t_ms: Iterable[int], points: Iterable[np.ndarray]
    ) -> list[dict[str, Any]]:
        """The results for a whole sequence of landmark frames (see :meth:`feed`)."""
        self.reset()
        found: list[dict[str, Any]] = []
        for t, p in zip(t_ms, points, strict=True):
            found += self.feed(int(t), p)
        return found + self.end()

    def recognize_video(self, path: str | Path) -> list[dict[str, Any]]:
        """The results for a video file. Needs the ``landmarks`` extra (MediaPipe)."""
        from .landmarks.video import iter_frames

        video = Path(path)
        if not video.is_file():
            raise InputMissingError(f"video not found: {video}")
        self.reset()
        return [*self._frames(iter_frames(video)), *self.end()]

    def stream(self, camera: int = 0) -> Iterator[dict[str, Any]]:  # pragma: no cover
        """Results from a camera as the signs are made, until the camera stops or the
        caller stops reading. Needs the ``landmarks`` extra (MediaPipe)."""
        import cv2

        from .demo import _frames

        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            raise InputMissingError(f"camera {camera} cannot be opened")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # as the demo asks of the camera
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.reset()
        try:
            rgb = ((t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) for t, bgr in _frames(cv2, cap, True))
            yield from self._frames(rgb)
            yield from self.end()
        finally:
            cap.release()

    def _frames(self, frames: Iterable[tuple[int, np.ndarray]]) -> Iterator[dict[str, Any]]:
        """Results for (t_ms, RGB picture) frames, through the landmark backend."""
        from .demo import frame_points
        from .landmarks.backends import make_backend

        if self._backend is None:
            self._backend = make_backend(self._landmarks)
        shape: list[tuple[int, ...]] = []

        def seen() -> Iterator[tuple[int, np.ndarray]]:
            for t, picture in frames:
                shape[:] = [picture.shape]
                yield t, picture

        # The backend pulls one frame at a time, so ``shape`` is that of the frame whose
        # landmarks it yields.
        for t, parts in self._backend.stream(seen()):
            height, width = shape[0][:2]
            yield from self.feed(t, frame_points(parts, width / height))

    def _result(self, first_ms: int, last_ms: int, probs: np.ndarray | None) -> dict[str, Any]:
        model = self.model
        said = (
            None
            if probs is None
            else answer(probs, self._allowed, self.min_confidence, self.strict, self._sign_of)
        )
        ranked: list[dict[str, Any]] = []
        if probs is not None:
            among = probs[self._allowed]
            total = float(among.sum()) + max(0.0, 1.0 - float(probs.sum()))
            for i, mass in by_sign(probs, self._allowed, self._sign_of)[: self.candidates]:
                ranked.append(
                    {
                        "sign": sign_name(model.glosses[i]),
                        "sign_id": model.signs[i],
                        "gloss": model.glosses[i],
                        "p": round(min(1.0, mass / total), 4) if total > 0 else 0.0,
                    }
                )
        during = [hand for t, hand in self._hands if first_ms <= t <= last_ms]
        return {
            "schema": RESULT_SCHEMA,
            "model": {
                "id": self.model_id,
                "package": __version__,
                "license": MODEL_LICENSE,
                "commercial_use": False,
                "signs": max(self._sign_of) + 1,
                "vocabulary": len({self._sign_of[i] for i in self._allowed}),
            },
            "task": "letters" if isinstance(model, LetterModel) else "isolated",
            "segment": {"start_ms": int(first_ms), "end_ms": int(last_ms)},
            "status": "unknown" if said is None else "recognised",
            "candidates": ranked,
            # What the model gives to everything the caller does not listen for: its
            # other signs and its extra class. High with status unknown says why.
            "other_p": None if probs is None else round(max(0.0, 1.0 - float(among.sum())), 4),
            "quality": {"hands_visible": round(sum(during) / len(during), 3) if during else None},
        }
