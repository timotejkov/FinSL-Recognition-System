"""The library interface: :class:`Recognizer` recognises signs made one at a time.

    from finsl import Recognizer

    rec = Recognizer.load(models=["model.pt"], tagger="tagger.pt",
                          vocabulary=30, min_confidence=0.3)
    for result in rec.stream(camera=0):          # or rec.recognize_video("clip.mp4")
        print(result["status"], result["candidates"][:1])

Input is a camera, a video file, or landmarks the caller already has. A tagger model
(:mod:`finsl.model.tagger`) finds where each sign starts and ends, and the sign classifier
names it among the signs of the caller's vocabulary (:func:`finsl.model.spot.answer`).
Everything runs on this computer.

Each sign is returned as a ``finsl.result/2`` dictionary
(``finsl/schemas/result.schema.json``). Its ``status`` is ``recognised``, with the best
candidates, or ``unknown``. It is ``unknown`` when the best candidate is below
``min_confidence``, when the model takes the movement for another sign, or when no hand
was visible.

Signbank lists some signs in several variants (``KATSOA(O_eteen)``,
``KATSOA(O_taakse)``), and the model has a class for each. A result names the sign, with
the variant the model finds likeliest.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .config import DEFAULTS
from .data.glosses import sign_name
from .errors import ConfigError, InputMissingError
from .io_utils import sha256_file
from .model import features
from .model.letters import LetterModel, load_letters
from .model.spot import answer, by_sign, first_signs, sign_numbers
from .model.tagger import MIN_SIGNING, Tagger, load_tagger
from .model.train import SignModel, load_models
from .stream import TagRecogniser, frame_points, frames, open_camera

RESULT_SCHEMA = "finsl.result/2"
# The models are trained on data under CC BY-NC-SA 4.0 and carry its terms.
MODEL_LICENSE = "CC-BY-NC-SA-4.0"
_WRISTS = [features.SLICES["right_hand"].start, features.SLICES["left_hand"].start]


class Recognizer:
    """Recognises signs made one at a time, with a pause between them.

    A result is produced for every movement the tagger cuts as a sign. A reach or a
    scratch can therefore produce a result, and a sign the tagger misses produces none.
    A model fitted with an "other sign" class can mark such a movement ``unknown``
    itself; a model without one relies on ``min_confidence``.

    With a letter model (:meth:`load_letters`) the recogniser names fingerspelled letters
    instead. Results then have ``task`` ``letters``, a candidate's ``sign_id`` is
    ``letter:A`` and its ``gloss`` is the letter. A letter model has no class for
    movements that are not letters.

    Args:
        model: The sign model or letter model.
        tagger: The model that finds where signs start and end.
        vocabulary: The signs that may be answered. None allows all of them. A number N
            allows the model's first N signs (signs are listed by how often they occur in
            the corpus, letters from A). A list allows the ids it names, such as
            ``"signbank:1591"`` or ``"letter:A"``. A sign is always listened for in all
            its variants. Change it at any time with :meth:`listen_for`; the model is not
            retrained.
        min_confidence: Below this probability the status is ``unknown``. Can be set at
            any time.
        strict: If True, a movement the model takes for a sign outside the vocabulary is
            ``unknown`` even when a sign in the vocabulary passes ``min_confidence``. For
            a caller that listens for a few signs while others are made too. Can be set
            at any time.
        strict_lead: With ``strict``: how many times likelier than the best sign in the
            vocabulary the outside sign must be for the status to be ``unknown``. At 1
            any lead counts; 2 answers signs whose look-alike is outside the vocabulary,
            and answers more signs the model was never trained on. A result can then be
            ``recognised`` although the model's likeliest sign is outside the vocabulary:
            a candidate's ``p`` leaves that sign out, as it does without ``strict``. Can
            be set at any time; a value below 1 is refused.
        min_signing: A frame belongs to a sign when the tagger's probability of a sign
            is above this. A lower value finds signs the tagger is less sure of, such as
            signs whose hands leave the picture at the bottom, and cuts more movements
            that are no sign. For sign models only: a letter model learnt from cuts made
            at the default. A change takes effect at the next :meth:`reset`.
        hand: The signer's signing hand, ``"right"`` or ``"left"``. A change takes effect
            at the next :meth:`reset`.
        candidates: The most candidates a result lists.
        model_id: Written into every result to say which files the model came from.
        landmarks: Settings for the landmark backend that :meth:`stream` and
            :meth:`recognize_video` use. Those not given keep their defaults.
    """

    def __init__(
        self,
        model: SignModel | LetterModel,
        tagger: Tagger,
        vocabulary: int | list[str] | None = None,
        min_confidence: float = 0.5,
        strict: bool = False,
        strict_lead: float = 1.0,
        min_signing: float = MIN_SIGNING,
        hand: str = "right",
        candidates: int = 5,
        model_id: str = "",
        landmarks: dict[str, Any] | None = None,
    ) -> None:
        if not 0 <= min_confidence <= 1:
            raise ConfigError("min_confidence must be between 0 and 1")
        if not 0 < min_signing < 1:
            raise ConfigError("min_signing must be between 0 and 1")
        if isinstance(model, LetterModel) and min_signing != MIN_SIGNING:
            raise ConfigError(
                f"a letter model learnt from cuts made at min_signing {MIN_SIGNING:g}: "
                "the setting is for sign models"
            )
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
        self.strict_lead = strict_lead
        self.min_signing = min_signing
        self.candidates, self.model_id = candidates, model_id
        self._landmarks = {**DEFAULTS["landmarks"], **(landmarks or {})}
        self._backend: Any = None
        self._sign_of = sign_numbers(model.glosses)
        self.listen_for(vocabulary)
        self.reset()

    @classmethod
    def load(cls, models: Iterable[str | Path], tagger: str | Path, **settings: Any) -> Recognizer:
        """Load a recogniser from files.

        Args:
            models: One or more fits of the sign model (``finsl model fit``). Several are
                averaged.
            tagger: A tagger file (``finsl model tagger``).
            **settings: Passed on to :class:`Recognizer`.
        """
        paths = [Path(p) for p in models]
        if not paths:
            raise ConfigError("at least one model file is needed")
        model, cutter = load_models(paths), load_tagger(Path(tagger))
        digest = "+".join(sha256_file(p)[:12] for p in [*paths, Path(tagger)])
        return cls(model, cutter, model_id=digest, **settings)

    @classmethod
    def load_letters(cls, letters: str | Path, tagger: str | Path, **settings: Any) -> Recognizer:
        """Load a recogniser of fingerspelled letters from files.

        Args:
            letters: A letter model file (``finsl model letters fit``).
            tagger: A tagger file (``finsl model tagger``).
            **settings: Passed on to :class:`Recognizer`.
        """
        paths = [Path(letters), Path(tagger)]
        model, cutter = load_letters(paths[0]), load_tagger(paths[1])
        digest = "+".join(sha256_file(p)[:12] for p in paths)
        return cls(model, cutter, model_id=digest, **settings)

    @property
    def strict_lead(self) -> float:
        return self._strict_lead

    @strict_lead.setter
    def strict_lead(self, value: float) -> None:
        if not value >= 1:
            raise ConfigError("strict_lead must be 1 or more")
        self._strict_lead = float(value)

    def listen_for(self, vocabulary: int | list[str] | None) -> None:
        """Change the signs that may be answered. See ``vocabulary`` on the class."""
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
        """Forget the stream so far. Call it before feeding frames of another stream."""
        self._live = TagRecogniser(
            self.model,
            self.tagger,
            hand=self.hand,
            single=True,
            min_signing=self.min_signing,
        )
        self._hands: deque[tuple[int, bool]] = deque(maxlen=4096)

    def feed(self, t_ms: int, points: np.ndarray) -> list[dict[str, Any]]:
        """Add one frame.

        Args:
            t_ms: The time of the frame in ms. Must increase from frame to frame.
            points: The landmark points of the frame in the stored layout.
                :func:`finsl.stream.frame_points` makes them from the landmark backend's
                output.

        Returns:
            The results for the signs that ended with this frame. Usually empty.
        """
        self._hands.append((t_ms, bool(np.isfinite(points[_WRISTS, 0]).any())))
        self._live.feed(t_ms, points)
        return [self._result(*cut) for cut in self._live.take_cuts()]

    def end(self) -> list[dict[str, Any]]:
        """Close the stream and return the result of a sign that was still going on, if any."""
        while self._live.end() is not None:
            pass
        return [self._result(*cut) for cut in self._live.take_cuts()]

    def recognize_points(
        self, t_ms: Iterable[int], points: Iterable[np.ndarray]
    ) -> list[dict[str, Any]]:
        """Recognise a whole sequence of landmark frames. See :meth:`feed` for the arguments."""
        self.reset()
        found: list[dict[str, Any]] = []
        for t, p in zip(t_ms, points, strict=True):
            found += self.feed(int(t), p)
        return found + self.end()

    def recognize_video(self, path: str | Path) -> list[dict[str, Any]]:
        """Recognise the signs in a video file. Needs the ``landmarks`` extra (MediaPipe)."""
        from .landmarks.video import iter_frames

        video = Path(path)
        if not video.is_file():
            raise InputMissingError(f"video not found: {video}")
        self.reset()
        return [*self._frames(iter_frames(video)), *self.end()]

    def stream(self, camera: int = 0) -> Iterator[dict[str, Any]]:  # pragma: no cover
        """Yield results from a camera as signs are made.

        Runs until the camera stops or the caller stops reading. Needs the ``landmarks``
        extra (MediaPipe).
        """
        import cv2

        cap = open_camera(camera)
        self.reset()
        try:
            rgb = ((t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) for t, bgr in frames(cap, live=True))
            yield from self._frames(rgb)
            yield from self.end()
        finally:
            cap.release()

    def _frames(self, pictures: Iterable[tuple[int, np.ndarray]]) -> Iterator[dict[str, Any]]:
        """Results for (t_ms, RGB picture) frames, through the landmark backend."""
        from .landmarks.backends import make_backend

        if self._backend is None:
            self._backend = make_backend(self._landmarks)
        shape: list[tuple[int, ...]] = []

        def seen() -> Iterator[tuple[int, np.ndarray]]:
            for t, picture in pictures:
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
            else answer(
                probs,
                self._allowed,
                self.min_confidence,
                self.strict,
                self._sign_of,
                self._strict_lead,
            )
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
