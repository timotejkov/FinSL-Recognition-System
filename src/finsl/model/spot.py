"""Finding signs in a stream without being told where they start and end.

A model trained with a "no sign" class (``background`` in the training settings) is slid
over the stream: at every step, the stretches of several lengths that end there are
classified like test clips, and a sign is reported where it leads with enough probability
for a few steps in a row (:class:`Decoder`). Nothing depends on where the hands rest or on
what the picture shows of the signer beyond what a test clip needs.

:func:`spot` does this for a recorded clip; the live demo feeds the same :class:`Decoder`
from the camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.glosses import sign_name
from . import features
from .tagger import MIN_SIGNING, Tagger
from .train import SPOT_STRIDE, SignModel

STRIDE = SPOT_STRIDE  # frames between steps
NEAR = 0.1  # probabilities this close to the best count as equally good
_WRISTS = [features.SLICES["right_hand"].start, features.SLICES["left_hand"].start]


def window_scores(
    model: SignModel,
    clip: np.ndarray,
    ends: list[int],
    *,
    lengths: tuple[int, ...] | None = None,
    mirrored: bool | None = False,
    prior_correction: bool = True,
    min_hand_share: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """For each frame index in ``ends``, the probability of each sign in the stretch of
    ``clip`` (stored features at the model frame rate) that ends there, and the window
    length it goes with: arrays (ends, signs). A sign's probability is the highest over the
    window lengths that fit (so those of the signs need not add up to 1 or less), and its
    window the longest that comes within ``NEAR`` of that. ``lengths`` are the window
    lengths in frames, by default those the model file names (``spot_lengths``);
    a window with a detected hand in less than ``min_hand_share`` of its frames, or without
    shoulders, counts as no sign."""
    lengths = lengths or model.spot_lengths
    views, where = [], []
    for k, end in enumerate(ends):
        for n in sorted(lengths):
            if n > end:
                continue
            window = clip[end - n : end]
            if np.isfinite(window[:, _WRISTS, 0]).any(axis=1).mean() < min_hand_share:
                continue
            view = model.view(window, (0, n), mirrored)
            if view is not None:
                views.append(view)
                where.append((k, n))
    probs = model.probabilities(views, prior_correction)
    scores = np.zeros((len(ends), len(model.signs)))
    for (k, _), p in zip(where, probs, strict=True):
        scores[k] = np.maximum(scores[k], p)
    best = np.zeros((len(ends), len(model.signs)), np.int64)
    for (k, n), p in zip(where, probs, strict=True):  # lengths ascend for each end
        best[k][p >= scores[k] - NEAR] = n
    return scores, best


@dataclass
class Detection:
    sign: int  # index into the model's signs
    prob: float  # its highest probability
    at: float  # the step at which it was highest: the end of that window
    start: float  # the start of that window
    scores: np.ndarray  # probabilities of all signs at that step
    first: float  # first and last step at which the sign led
    last: float


@dataclass
class Decoder:
    """Turns the scores of successive steps into detections. A sign is a candidate when it
    is the most probable sign with at least ``threshold`` for ``min_steps`` steps in a row;
    its place in the stream is the window of its best step. A part of a sign can look like
    another sign, so a candidate is held until ``hold`` steps pass without another: of two
    candidates of which one window covers most of the other, the longer window is kept, as
    it accounts for more of the stream. What is left is reported, once.

    Steps are counted in any increasing unit (``at``: frame indices, or times in ms);
    ``frame`` is one frame in that unit."""

    threshold: float = 0.5
    min_steps: int = 2
    hold: int = 2
    frame: float = 1.0
    _run: Detection | None = field(default=None, init=False, repr=False)
    _steps: int = field(default=0, init=False, repr=False)
    _held: Detection | None = field(default=None, init=False, repr=False)
    _idle: int = field(default=0, init=False, repr=False)

    @property
    def leading(self) -> int | None:
        """The sign that is being followed, if any."""
        return self._run.sign if self._run is not None else None

    def step(self, at: float, scores: np.ndarray, lengths: np.ndarray) -> Detection | None:
        """Add the scores of the step ``at`` as :func:`window_scores` gives them; returns a
        sign once it is certain that it was made."""
        top = int(np.argmax(scores))
        p = float(scores[top])
        start = at - float(lengths[top]) * self.frame
        run = self._run
        if run is not None and p >= self.threshold and top == run.sign:
            self._steps += 1
            run.last = at
            if p > run.prob:
                run.prob, run.at, run.start, run.scores = p, at, start, scores.copy()
            return None
        out = self._close()
        if p >= self.threshold:
            self._run, self._steps, self._idle = (
                Detection(top, p, at, start, scores.copy(), at, at),
                1,
                0,
            )
        elif out is None and self._held is not None:
            self._idle += 1
            if self._idle >= self.hold:
                out, self._held = self._held, None
        return out

    def _close(self) -> Detection | None:
        """The sign in progress stopped leading: hold it as a candidate. Returns the
        candidate held before, when the new one does not replace it or give way to it."""
        new, steps = self._run, self._steps
        self._run, self._steps = None, 0
        if new is None or steps < self.min_steps:
            return None
        old, self._held, self._idle = self._held, new, 0
        if old is None:
            return None
        shared = min(old.at, new.at) - max(old.start, new.start)
        if shared < 0.5 * min(old.at - old.start, new.at - new.start):
            return old
        if (old.at - old.start, old.prob) > (new.at - new.start, new.prob):
            self._held = old
        return None

    def end(self) -> list[Detection]:
        """The input ended: the signs not yet reported."""
        out = [self._close(), self._held]
        self._held = None
        return [d for d in out if d is not None]


def spot(
    model: SignModel,
    clip: np.ndarray,
    *,
    threshold: float = 0.5,
    min_steps: int = 2,
    stride: int = STRIDE,
    lengths: tuple[int, ...] | None = None,
    mirrored: bool | None = False,
    prior_correction: bool = True,
) -> list[Detection]:
    """The signs found in ``clip`` (stored features at the model frame rate), in order.
    The places of a detection are frame indices: its window is ``clip[start:at]``."""
    lengths = lengths or model.spot_lengths
    ends = list(range(min(lengths), len(clip) + 1, stride))
    scores, best = window_scores(
        model, clip, ends, lengths=lengths, mirrored=mirrored, prior_correction=prior_correction
    )
    decoder = Decoder(threshold, min_steps)
    found = [decoder.step(e, s, n) for e, s, n in zip(ends, scores, best, strict=True)]
    return [d for d in found if d is not None] + decoder.end()


def spot_segments(
    tagger: Tagger,
    model: SignModel,
    clip: np.ndarray,
    *,
    threshold: float = 0.5,
    begin: float | None = None,
    mirrored: bool | None = False,
    prior_correction: bool = True,
    min_hand_share: float = 0.5,
    single: bool = False,
    min_signing: float = MIN_SIGNING,
) -> list[Detection]:
    """The signs found in ``clip`` (stored features at the model frame rate) by cutting it
    with a tagger and naming each cut with the classifier, as it names a test clip. A cut
    whose best sign stays under ``threshold`` is not reported (with a background model,
    that includes what it takes for no sign), nor one with a detected hand in less than
    ``min_hand_share`` of its frames. The same sign in two cuts that touch is reported
    once. ``single`` cuts as for signs made one at a time (:meth:`Tagger.cutting`), and
    ``min_signing`` is the tagger's probability of a sign above which a frame belongs to
    one."""
    found: list[Detection] = []
    for s0, s1 in tagger.segments(clip, begin, single=single, min_signing=min_signing):
        if np.isfinite(clip[s0:s1][:, _WRISTS, 0]).any(axis=1).mean() < min_hand_share:
            continue
        probs = model.classify(clip, (s0, s1), mirrored, prior_correction)
        if probs is None:
            continue
        top = int(np.argmax(probs))
        if probs[top] < threshold:
            continue
        new = Detection(top, float(probs[top]), s1, s0, probs, s0, s1)
        if found and repeats(found[-1], new):
            found[-1] = merged(found[-1], new)
        else:
            found.append(new)
    return found


def repeats(before: Detection, new: Detection) -> bool:
    """Whether ``new`` is the sign of ``before`` again in the cut that follows it without
    a gap. The tagger often cuts one sign in two, and on held-out corpus signers such
    pairs were a sixth of all wrong reports, while a signer making the same sign twice
    with no frame between was rare (18 of 12,569 occurrences)."""
    return new.sign == before.sign and new.first <= before.last


def merged(before: Detection, new: Detection) -> Detection:
    """One detection for a sign reported in two cuts that touch: the more certain of the
    two, reaching over both cuts."""
    best = new if new.prob > before.prob else before
    return Detection(best.sign, best.prob, best.at, best.start, best.scores, before.first, new.last)


def sign_numbers(glosses: list[str]) -> list[int]:
    """For each class of a model, by its gloss, the number of its sign. The model has one
    class per Signbank ID-gloss, and Signbank lists the variants of a sign as ID-glosses
    of their own: ``KATSOA(O_eteen)`` and ``KATSOA(O_taakse)`` are two classes and one
    sign (:func:`finsl.data.glosses.sign_name`). Signs are numbered in the order in which
    the model lists them, a sign with several variants at the place of its first. Two
    classes have the same number exactly when their glosses have the same sign name, so
    code that compares names and code that compares numbers mean the same signs."""
    numbers: dict[str, int] = {}
    return [numbers.setdefault(sign_name(g), len(numbers)) for g in glosses]


def first_signs(sign_of: list[int], n: int) -> list[int]:
    """The classes of a model's first ``n`` signs, with all their variants."""
    return [i for i, sign in enumerate(sign_of) if sign < n]


def by_sign(
    probs: np.ndarray, allowed: list[int], sign_of: list[int] | None = None
) -> list[tuple[int, float]]:
    """The signs of the classes ``allowed``, likeliest first: for each its likeliest
    variant (an index into the model's classes) and the probability of its variants
    together. ``sign_of`` gives the sign of every class of the model
    (:func:`sign_numbers`); without it every class is a sign of its own. Only the classes
    in ``allowed`` are looked at, so a caller that means whole signs passes all their
    variants. Equally likely signs keep the order of ``allowed``."""
    total: dict[int, float] = {}
    best: dict[int, int] = {}
    for i in allowed:
        sign = i if sign_of is None else sign_of[i]
        total[sign] = total.get(sign, 0.0) + float(probs[i])
        if sign not in best or probs[i] > probs[best[sign]]:
            best[sign] = i
    return sorted(((best[sign], total[sign]) for sign in total), key=lambda found: -found[1])


def answer(
    probs: np.ndarray,
    allowed: list[int],
    threshold: float,
    strict: bool = False,
    sign_of: list[int] | None = None,
    strict_lead: float = 1.0,
) -> tuple[int, float] | None:
    """The answer for a cut sign when only the classes ``allowed`` (valid indices into the
    model's classes) may be answered, or None for "unknown". ``probs`` are the
    probabilities of all the model's classes; what they lack to 1 is the model's extra
    class (another sign, no sign). ``sign_of`` says which classes are variants of one sign
    (:func:`sign_numbers`): a sign's probability is that of its variants together, so a
    model that is sure of the sign and unsure of the variant answers the sign. A sign is
    allowed with all its variants or not at all; ``allowed`` with some variants of a sign
    only is refused. Without ``sign_of`` every class is a sign of its own.

    The answer is the likeliest allowed sign, given as its likeliest variant, with its
    probability among the allowed classes and the extra class together: what the model
    gives to classes that are not allowed is left out, which suits a signer who makes
    allowed signs only. It is "unknown" when that probability is below ``threshold``, when
    the extra class is likelier than every allowed sign, and for a cut without
    probabilities (no hands).

    ``strict`` is for a caller that listens for some signs while others are made too: it
    is also "unknown" when a sign that is not allowed is likelier than every allowed one.
    On held-out dictionary videos with 20 of 30 signs allowed this let 2% of the other
    signs through instead of 6%, and answered 80% of the allowed ones instead of 90%.

    ``strict_lead`` softens ``strict``: the sign that is not allowed must be more than
    ``strict_lead`` times as likely as the likeliest allowed one. At 1 any lead counts. A
    sign and its look-alike often lie close together, and a caller that listens for one of
    the two then gets no answer for it; a lead of 2 answers those. On videos of people
    outside the training data it let 2.5% of the other vocabulary signs through instead
    of 2.0%, and gave about 10% of signs the model was never trained on an answer instead
    of 8%. An answer can then be a sign that is not the model's likeliest one: its
    probability still leaves out what the model gives to signs that are not allowed, so
    it does not say how close the other sign was."""
    if not allowed or len(set(allowed)) != len(allowed):
        raise ValueError("allowed must name at least one class, each once")
    if not strict_lead >= 1:
        raise ValueError("strict_lead must be 1 or more")
    p = np.asarray(probs, dtype=np.float64)
    if sign_of is not None:
        if len(sign_of) != len(p):
            raise ValueError("sign_of must give a sign for every class")
        listened = {sign_of[i] for i in allowed}
        if sum(sign in listened for sign in sign_of) != len(allowed):
            raise ValueError("allowed must hold every variant of its signs")
    if not np.isfinite(p).all():
        return None
    extra = max(0.0, 1.0 - float(p.sum()))
    variant, mass = by_sign(p, allowed, sign_of)[0]
    total = float(p[allowed].sum()) + extra
    if total <= 0 or mass <= extra:
        return None
    if strict:
        others = sorted(set(range(len(p))) - set(allowed))
        if others and by_sign(p, others, sign_of)[0][1] > strict_lead * mass:
            return None
    confidence = mass / total
    return (variant, confidence) if confidence >= threshold else None
