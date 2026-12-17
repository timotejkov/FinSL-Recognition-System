"""The window of ``finsl demo``: camera, landmarks drawn over the video, the recognised
sign as an overlay.

The recognising is done by :mod:`finsl.stream` and the drawing by :mod:`finsl.ui`. This
module holds the loop that joins them (:func:`run`), the guided test (:class:`Guide`, a
programme of signs to make, each with a reference video) and the framing check that
opens a test recording (:class:`FramingCheck`).

A green dot shows while a sign is being followed. The sign is shown when the model is
confident enough; a status line at the bottom (and the terminal) reports what the demo
is doing and every sign it found, also the ones too unsure to show.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .data.glosses import sign_name
from .errors import BackendError, ConfigError, InputMissingError
from .model.letters import LetterModel
from .model.segment import L_SHOULDER, R_SHOULDER, WRISTS, Segment
from .model.train import SignModel
from .stream import (
    STREAM_SAVED_MS,
    Recogniser,
    Spotter,
    TagRecogniser,
    camera_rate,
    describe,
    frame_points,
    frames,
    framing_problem,
    open_camera,
    save_stream,
)
from .testset import NOT_CUT, RETAKE, UNKNOWN, Recording, best_signs
from .ui import (
    PANEL_WIDTH,
    RECORD_CLOSES_MS,
    WINDOW,
    agreed,
    boxed,
    draw_landmarks,
    draw_text,
    fitted,
    guide_text,
    open_window,
    view_height,
    window_size,
)

RESULT_SHOWN_MS = 3000
# A guided answer is complete when no sign has been followed for this long: the parts a
# tagger cuts one sign into come without a pause.
ANSWER_PAUSE_MS = 600


# With the hands at rest a wrist counts as in the picture down to this height of it.
REST_INSIDE = 0.95
FRAMING_HELD_MS = 2000


def rest_problem(points: np.ndarray, aspect: float) -> str | None:
    """:func:`framing_problem` for a signer whose hands are at rest, who is also told when
    a resting hand is out of the picture: no sign is made lower than where the hands rest,
    so a picture that holds them holds every sign."""
    problem = framing_problem(points)
    if problem is not None:
        return problem
    wrists = points[list(WRISTS)]
    if not np.isfinite(wrists).all():
        return "a resting hand is not found: rest both hands where the camera sees them"
    if (wrists[:, 1] > REST_INSIDE).any():
        return "your resting hands are below the picture: move back or tilt the camera down"
    if (wrists[:, 0] < 0).any() or (wrists[:, 0] > aspect).any():
        return "a resting hand is beside the picture: move to the middle or move back"
    return None


@dataclass
class FramingCheck:
    """The first step of a test recording at a camera: the signer rests their hands, and
    the recording can start once head, shoulders and both resting hands have been in the
    picture for ``FRAMING_HELD_MS`` without a break. Once passed it stays passed (the
    signer moves to press the key). ``measured`` goes into the session's header."""

    problem: str | None = "nobody in the picture: your shoulders must be visible"
    passed: bool = False
    measured: dict[str, Any] | None = None
    _since: int | None = None
    _rows: list[np.ndarray] = field(default_factory=list)

    def feed(self, t_ms: int, points: np.ndarray, aspect: float) -> None:
        if self.passed:
            return
        self.problem = rest_problem(points, aspect)
        if self.problem is not None:
            self._since, self._rows = None, []
            return
        if self._since is None:
            self._since = t_ms
        self._rows.append(points[[L_SHOULDER, R_SHOULDER, *WRISTS]])
        if t_ms - self._since >= FRAMING_HELD_MS:
            ls, rs, lw, rw = np.median(np.stack(self._rows), axis=0)
            self.passed = True
            self.measured = {
                "passed": True,
                "shoulder_width": round(float(np.linalg.norm(ls - rs)), 3),
                "shoulders_y": round(float((ls[1] + rs[1]) / 2), 3),
                "wrists_y": [round(float(lw[1]), 3), round(float(rw[1]), 3)],
            }

    def override(self) -> None:
        """The operator starts the recording although the check has not passed; the
        header says so, with what was wrong."""
        if not self.passed:
            self.passed = True
            self.measured = {"passed": False, "problem": self.problem}

    def lines(self) -> list[tuple[str, int]]:
        """What the signer is told, as (text, font size)."""
        if self.passed:
            state = "kuva kunnossa, välilyönti: aloita / framing is fine, space: start"
        elif self.problem is not None:
            state = self.problem
        else:
            state = "hyvä, pysy hetki paikallasi / good, stay like this for a moment"
        return [
            ("Kuvan tarkistus / Framing check", 30),
            ("Anna käsien levätä (sylissä tai sivuilla).", 22),
            ("Let your hands rest (in your lap or hanging).", 22),
            (state, 26),
        ]


# ----------------------------------------------------------------------- guided test


@dataclass
class Guide:
    """A test programme: signs to make in order, each with a reference video, and what the
    recogniser answered for each."""

    items: list[tuple[str, Path]]  # (gloss, reference video)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    # The sign id of each gloss in ``items`` that is no sign of the model (:func:`outside_items`):
    # prompts that test that nothing is answered, never that the sign is recognised.
    outside: dict[str, str] = field(default_factory=dict)

    @property
    def current(self) -> tuple[str, Path] | None:
        """The sign to make now; None when the programme is finished."""
        n = len(self.attempts)
        return self.items[n] if n < len(self.items) else None

    def record(self, result: list[tuple[str, float]]) -> dict[str, Any]:
        """Score a classified sign against the current item and move to the next."""
        if self.current is None:
            raise ValueError("the programme is finished")
        expected = self.current[0]
        # The sign counts, whichever of its variants the model took it for.
        signs = [sign_name(g) for g, _ in result]
        attempt = {
            "n": len(self.attempts) + 1,
            "expected": expected,
            "result": result,
            "top1": signs[:1] == [sign_name(expected)],
            "top3": sign_name(expected) in signs[:3],
        }
        if expected in self.outside:
            attempt["outside"] = True
        self.attempts.append(attempt)
        return attempt

    def skip(self) -> dict[str, Any]:
        """The current sign was made and not recognised: a miss, and on to the next."""
        return self.record([])

    def unknown(self) -> dict[str, Any]:
        """The signer does not know the current sign: no test of the recogniser, and on to
        the next."""
        attempt = self.record([])
        attempt["unknown"] = True
        return attempt

    def undo(self) -> None:
        """Take back the last attempt (a stray movement was scored), to make it again."""
        if self.attempts:
            self.attempts.pop()

    def summary(self) -> str:
        made = [a for a in self.attempts if not a.get("unknown")]
        outside = [a for a in made if a.get("outside")]
        made = [a for a in made if not a.get("outside")]
        n = len(made)
        top1 = sum(a["top1"] for a in made)
        top3 = sum(a["top3"] for a in made)
        text = f"{top1} of {n} right, {top3} of {n} in the top 3"
        if outside:
            named = sum(bool(a["result"]) for a in outside)
            text += f"; {named} of {len(outside)} signs outside the model named"
        return text

    def sign_id(self, model: SignModel | LetterModel, gloss: str) -> str:
        """The sign id of a gloss of the programme, the model's or one outside it."""
        return self.outside.get(gloss) or model.signs[model.glosses.index(gloss)]


def guide_items(
    model: SignModel, glosses: list[str], videos: Path, rounds: int = 1
) -> list[tuple[str, Path]]:
    """The programme for ``glosses`` (as the model names them, or without a bracketed
    variant where that is unambiguous), ``rounds`` times over. The reference video of a
    sign is the first file under ``videos`` named like Signbank's, ``<gloss>-<id>_vid*``,
    or the one named after ``@`` (``KOIRA@vid3706``): an entry can hold videos of several
    forms, and the first is not always the usual one."""
    if not videos.is_dir():
        raise InputMissingError(f"no reference videos at {videos}")
    items = []
    for entry in glosses:
        name, _, video = entry.partition("@")
        match = [g for g in model.glosses if g == name] or [
            g for g in model.glosses if g.split("(")[0] == name
        ]
        if len(match) != 1:
            raise ConfigError(
                f"{name!r} is {'ambiguous' if match else 'not a sign of this model'}; "
                f"its signs: {', '.join(model.glosses)}"
            )
        sign_id = model.signs[model.glosses.index(match[0])].rsplit(":", 1)[-1]
        # Signbank names end in the video's number, some with a random suffix after it.
        named = [f"{video}.mp4", f"{video}_*.mp4"] if video else ["vid*.mp4"]
        found = sorted(f for end in named for f in videos.rglob(f"*-{sign_id}_{end}"))
        if not found:
            which = f"reference video {video}" if video else "reference video"
            raise InputMissingError(f"no {which} for {match[0]} ({sign_id}) in {videos}")
        items.append((match[0], found[0]))
    return items * rounds


def programme_items(
    model: SignModel, rows: list[tuple[str, str, str]], videos: Path
) -> list[tuple[str, Path]]:
    """The programme for the (sign id, gloss, video file name) rows of a programme file
    (:func:`finsl.testset.read_programme`): every sign must be one of the model's and its
    video a file under ``videos``. The sign id decides; the gloss shown is the model's,
    whatever the file calls the sign (a gloss can be written in more than one way)."""
    if not videos.is_dir():
        raise InputMissingError(f"no reference videos at {videos}")
    items = []
    for sign, gloss, video in rows:
        if sign not in model.signs:
            raise ConfigError(f"{sign} ({gloss}) is not a sign of this model")
        found = sorted(videos.rglob(video))
        if not found:
            raise InputMissingError(f"reference video {video} of {gloss} is not in {videos}")
        items.append((model.glosses[model.signs.index(sign)], found[0]))
    return items


def outside_items(
    model: SignModel, rows: list[tuple[str, str, str]], videos: Path
) -> tuple[list[tuple[str, Path]], dict[str, str]]:
    """The prompts for signs the model does not know, from the (sign id, gloss, video file
    name) rows of a programme file (:func:`finsl.testset.read_programme`). They test that
    the recogniser stays silent for a sign it was never taught as one of its own.

    Returns:
        The (gloss, reference video) of each row, and the sign id of each gloss.

    Raises:
        ConfigError: If a sign is one of the model's, or a gloss is a variant of one of
            the model's signs (:func:`finsl.data.glosses.sign_name`): it would be scored as
            a sign the caller does not listen for, or as right, not as one outside the
            model. Or if a
            gloss is listed twice: its prompts could not be told apart.
        InputMissingError: If a video is not under ``videos``.
    """
    if not videos.is_dir():
        raise InputMissingError(f"no reference videos at {videos}")
    items, ids = [], {}
    own = {sign_name(g) for g in model.glosses}
    for sign, gloss, video in rows:
        if sign in model.signs or sign_name(gloss) in own:
            raise ConfigError(f"{sign} ({gloss}) is a sign of this model, not one outside it")
        if gloss in ids:
            raise ConfigError(f"{gloss} is listed twice among the signs outside the model")
        found = sorted(videos.rglob(video))
        if not found:
            raise InputMissingError(f"reference video {video} of {gloss} is not in {videos}")
        items.append((gloss, found[0]))
        ids[gloss] = sign
    return items, ids


def guide_lines(
    heading: tuple[str, str], previous: str, recording: bool, unit: int, closing: bool = False
) -> list[tuple[str, int]]:
    """The text of the guided view as (text, font size) for a unit of size: where the
    programme is and the sign to make (or how it ended), the last answer, the keys.
    ``closing`` is the last page of a test recording, which closes by itself."""
    small, large = heading
    keys = ["u: take back the last answer", "n: not recognised, next sign"]
    if closing:
        return [(small, unit // 14), ("ikkuna sulkeutuu / the window closes", unit // 24)]
    if recording:  # a test signer reads Finnish first
        keys = [
            "n: viittoin, mutta mitään ei tunnistettu",
            "    signed, nothing was recognised",
            "k: en tunne tätä viittomaa",
            "    I do not know this sign",
            "u: uudestaan / again",
        ]
    return [
        (small, unit // 24),
        (large, unit // 6 if small.startswith("sign") else unit // 14),
        (previous, unit // 24),
        *((key, unit // 30) for key in keys),
    ]


def guide_panel(
    height: int, reference: np.ndarray | None, lines: list[tuple[str, int]]
) -> np.ndarray:
    """The side panel of the guided view in a wide window: text lines (text, font size)
    above the frame of the reference video, on black."""
    width = round(height * PANEL_WIDTH)
    panel = guide_text(height, width, lines)
    if reference is not None:
        rh = min(height // 2, reference.shape[0] * width // reference.shape[1])
        panel[height - rh :] = cv2.resize(reference, (width, rh))
    return panel


def guided_view(
    picture: np.ndarray,
    reference: np.ndarray | None,
    lines: Callable[[int], list[tuple[str, int]]],
    window: tuple[int, int],
) -> np.ndarray:
    """The guided view: the camera picture with what to sign. In a window of the usual
    screen proportions the reference video is below the picture at the same size and the
    text fills a column beside the two, so that a signer standing back from the screen can
    follow the video and read the sign; in a very wide window (or one of unknown size) the
    text and a smaller video are in a panel beside the picture. ``lines`` gives the text
    lines for a unit of font size."""
    h, w = picture.shape[:2]
    if not stacked(window):
        return np.hstack([picture, guide_panel(h, reference, lines(h))])
    column = max(h // 2, round(2 * h * window[0] / window[1]) - w)
    text = guide_text(2 * h, column, lines(min(2 * h, column * 2)))
    return np.hstack([np.vstack([picture, boxed(reference, w, h)]), text])


def stacked(window: tuple[int, int]) -> bool:
    """Whether the guided view puts the reference video below the camera picture."""
    return min(window) > 0 and window[0] / window[1] < 2.2


def hand_note(model: SignModel | LetterModel, hand: str) -> str:
    """The dominant hand the demo takes the signer to have, for the status line: a wrong
    one is a common reason for wrong answers, and nothing else on the screen shows it."""
    if isinstance(model, SignModel) and model.both_views:
        return "either hand"
    return {"right": "right-handed", "left": "left-handed", "auto": "hand: auto"}[hand]


def save_sign(
    log: Path, n: int, seg: Segment, result: list[tuple[str, float]], aspect: float
) -> None:
    """Keep what the model was given for one sign: ``sign-NNN.npz`` with the frame points,
    their times, the span and the picture's aspect, and a line in ``signs.jsonl`` with the
    answer. Landmarks of a person are personal data: the folder stays on this machine."""
    log.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        log / f"sign-{n:03d}.npz",
        t_ms=seg.t_ms,
        points=seg.points,
        span_ms=np.array([seg.start_ms, seg.end_ms]),
        aspect=aspect,
    )
    with open(log / "signs.jsonl", "a", encoding="utf-8") as f:
        row = {"sign": n, "start_ms": seg.start_ms, "end_ms": seg.end_ms, "result": result}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(
    backend: Any,
    recogniser: Recogniser | Spotter | TagRecogniser,
    camera: int = 0,
    video: Path | None = None,
    log: Path | None = None,
    guide: Guide | None = None,
    record: Recording | None = None,
) -> None:  # pragma: no cover - needs a camera or video, a display and MediaPipe
    """Show the camera (or a video file) with landmarks and recognised signs until q or Esc.
    With ``log``, every sign that is found is saved there (:func:`save_sign`) with a picture
    of the window at that moment, and the landmarks of the whole session
    (:func:`save_stream`). With ``guide``, the right half of the window shows which
    sign to make, with its reference video, and what the demo recognised until the hands
    pause is scored against it (``guide.jsonl`` in ``log``); n passes over a sign that was
    not recognised, u takes the last answer back. With ``record`` (and a guide, for signs
    made one at a time) the session is kept as a test recording (:mod:`finsl.testset`):
    landmarks, prompts and cuts, no picture; the signer agrees on the screen first."""
    if not hasattr(backend, "stream"):
        raise BackendError(f"the {backend.name} backend cannot process a live stream")
    if video is None:
        cap = open_camera(camera)
    else:
        if not video.is_file():
            raise InputMissingError(f"video not found: {video}")
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise InputMissingError(f"{video} cannot be read as a video")
    # The backend pulls frames one at a time, so when it yields the landmarks of a frame,
    # ``shown`` still holds that frame.
    shown: list[np.ndarray] = []

    def rgb_frames() -> Iterator[tuple[int, np.ndarray]]:
        for t, bgr in frames(cap, live=video is None):
            shown[:] = [bgr]
            yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    result: list[tuple[str, float]] | None = None
    result_at = 0
    status = recogniser.hint
    hand = hand_note(recogniser.model, recogniser.hand)
    stream_t: list[int] = []
    stream_points: list[np.ndarray] = []
    stream_path: Path | None = None
    stream_saved = 0
    aspect = 0.0
    # Confident results since the last guided answer, and the time of the newest.
    # Signs cut one at a time (--single-signs): a cut is a whole sign and its own answer.
    one = isinstance(recogniser, TagRecogniser) and recogniser.single
    said: list[list[tuple[str, float]]] = []
    said_cuts: list[tuple[int, int]] = []  # where the tagger cut them, if it did
    said_at = 0

    def answer(attempt: dict[str, Any], verdict: str) -> str:
        """A guided answer for the terminal, the log and the panel."""
        assert guide is not None
        line = f"{attempt['n']}. {attempt['expected']}: {verdict}"
        print(line, flush=True)
        if log is not None:
            log.mkdir(parents=True, exist_ok=True)
            with open(log / "guide.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(attempt, ensure_ascii=False) + "\n")
        if guide.current is None and record is None:
            print(guide.summary(), flush=True)
        return line

    # Numbering goes on after the signs a folder already holds from earlier runs.
    signs = len(list(log.glob("sign-*.npz"))) if log is not None else 0
    ignored = ""
    trace = None
    if log is not None:
        log.mkdir(parents=True, exist_ok=True)
        trace = open(log / "trace.jsonl", "a", encoding="utf-8")  # noqa: SIM115
    prompted = -1  # the place in the programme of the prompt last written to the record
    finished_at: int | None = None  # when the programme of a test recording finished
    open_window()
    if record is not None and not agreed(record.signer):
        cap.release()
        cv2.destroyAllWindows()
        return
    # At a camera a recording begins with the framing check; nothing is stored before it.
    check = FramingCheck() if record is not None and video is None else None
    if record is not None and check is None:
        stream_path = record.start(camera_rate(cap)) / "stream.npz"
    reference: Any = None  # the open reference video and the item it belongs to
    reference_of: tuple[str, Path] | None = None
    previous = ""
    try:
        for t, parts in backend.stream(rgb_frames()):
            bgr = shown[0]
            h, w = bgr.shape[:2]
            aspect = w / h
            # Drawn at the size of the window, so that text and landmarks stay sharp and
            # large when the window is.
            window = window_size()
            if guide is not None and stacked(window):
                # Two pictures above each other and at least a third of the width for text.
                tall = view_height((window[0] * 2 // 3, window[1] // 2), aspect)
            else:
                tall = view_height(window, aspect + (PANEL_WIDTH if guide is not None else 0))
            if tall != h:
                bgr = cv2.resize(bgr, (round(tall * aspect), tall))
                h, w = bgr.shape[:2]
            recogniser.frame_size(aspect)
            points = frame_points(parts, aspect)
            if check is not None:
                check.feed(t, points, aspect)
                draw_landmarks(bgr, points, aspect)
                # Read from where the signer sits: type as large as a third of the view holds.
                told = guide_text(h // 3, w, [(s, n * h // 480) for s, n in check.lines()])
                cv2.imshow(WINDOW, fitted(np.vstack([told, cv2.flip(bgr, 1)]), window))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("o") and not check.passed:
                    check.override()
                    print(f"started without a passed framing check: {check.problem}", flush=True)
                if check.passed and key in (ord(" "), ord("o")):
                    assert record is not None
                    stream_path = record.start(camera_rate(cap), check.measured) / "stream.npz"
                    check = None
                continue
            if log is not None or record is not None:
                stream_t.append(t)
                stream_points.append(points)
            new = recogniser.feed(t, points)
            if record is not None:
                # A test recording: every cut is written down, the first that began under
                # the prompt answers it, and the signer is not shown what it was taken for.
                assert guide is not None and isinstance(recogniser, TagRecogniser)
                model = recogniser.model
                for cut_ms, end_ms, probs in recogniser.take_cuts():
                    if guide.current is None:
                        break  # after the last prompt nothing is a cut of the programme
                    top = best_signs(probs, model.signs, model.glosses)
                    if record.cut(cut_ms, end_ms, top):
                        named = [(gloss, p) for _, gloss, p in top or []]
                        previous = answer(guide.record(named), "recorded")
                        if guide.current is None:
                            record.finished(t)
            elif new is not None:
                # Every sign that was cut is reported; only a confident one is shown large.
                sure = recogniser.confident(new)
                status = describe(new, sure)
                print(status, flush=True)
                result, result_at = (new, t) if sure else (None, 0)
                # In a guided test only a sign the demo commits to is an answer: with a
                # tagger, movements that are no sign are cut too and stay unsure. Signs
                # made one at a time are cut once each, so there every cut is the answer,
                # sure or not: the signer cannot try again until it is right.
                if new and (sure or one) and guide is not None and guide.current is not None:
                    said.append(new)
                    said_at = t
                    if isinstance(recogniser, TagRecogniser) and recogniser.last_cut is not None:
                        said_cuts.append(recogniser.last_cut)
            elif t - result_at > RESULT_SHOWN_MS:
                result = None
            if said and (one or (not recogniser.signing and t - said_at >= ANSWER_PAUSE_MS)):
                # One sign of the programme is one answer, also when it was cut into
                # several parts: the part the model is most certain of counts.
                assert guide is not None
                whole = None
                if isinstance(recogniser, TagRecogniser) and len(said_cuts) > 1:
                    # Guided test only: the parts between two pauses are known to be one
                    # sign here, so the stretch from the first to the last is named too.
                    whole = recogniser.name(said_cuts[0][0], said_cuts[-1][1])
                best = max([*said, *([whole] if whole else [])], key=lambda r: r[0][1])
                attempt = guide.record(best)
                attempt["parts"] = len(said)
                if whole:
                    attempt["whole"] = whole
                said, said_cuts = [], []
                verdict = "right" if attempt["top1"] else f"no: {best[0][0]} {best[0][1]:.0%}"
                previous = answer(attempt, verdict)
            kept = log if record is None else record.folder
            if kept is not None and t - stream_saved >= STREAM_SAVED_MS:
                stream_path = save_stream(kept, stream_t, stream_points, aspect, stream_path)
                stream_saved = t
            if recogniser.ignored and recogniser.ignored != ignored:
                status = f"ignored: {recogniser.ignored}"
                print(status, flush=True)
            ignored = recogniser.ignored
            problem = framing_problem(points)
            row = recogniser.trace(t, points, problem) if trace is not None else None
            if trace is not None and row is not None:
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")
            draw_landmarks(bgr, points, w / h)
            if video is None:
                bgr = cv2.flip(bgr, 1)  # a camera is shown like a mirror
            if recogniser.signing:  # green dot: a sign is being followed
                cv2.circle(bgr, (w - 40, h - 80), 16, (80, 220, 80), -1, cv2.LINE_AA)
            # What the demo is doing now, before what it made of the last sign.
            now = problem or recogniser.doing
            bgr = draw_text(
                bgr, result, f"{now}   |   {hand}   |   {status}", warn=problem is not None
            )
            if new is not None and log is not None and recogniser.last_segment is not None:
                signs += 1
                save_sign(log, signs, recogniser.last_segment, new, w / h)
                cv2.imwrite(str(log / f"sign-{signs:03d}.jpg"), bgr)
            if guide is not None:
                item = guide.current
                if record is not None and item is not None and len(guide.attempts) != prompted:
                    prompted = len(guide.attempts)
                    sign = guide.sign_id(recogniser.model, item[0])
                    record.prompt(prompted + 1, sign, item[0], item[1].name, t)
                if item != reference_of:
                    if reference is not None:
                        reference.release()
                    reference = cv2.VideoCapture(str(item[1])) if item is not None else None
                    reference_of = item
                frame = None
                if reference is not None:
                    ok, frame = reference.read()
                    if not ok:  # the end: play it again
                        reference.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = reference.read()
                    frame = frame if ok else None
                n, total = len(guide.attempts), len(guide.items)
                heading = (
                    (f"sign {n + 1} of {total}", item[0])
                    if item is not None
                    else ("valmis, kiitos / finished, thank you", "")
                    if record is not None
                    else ("finished", guide.summary())
                )
                closing = record is not None and item is None
                lines = partial(guide_lines, heading, previous, record is not None, closing=closing)
                bgr = guided_view(bgr, frame, lines, window)
            cv2.imshow(WINDOW, fitted(bgr, window))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if record is not None and guide is not None:
                # A recording ends by itself when its programme is finished: a window
                # left open goes on storing landmarks of whoever is in front of it. The
                # last answer can still be taken back while the last page is shown.
                if guide.current is not None:
                    finished_at = None
                elif finished_at is None:
                    finished_at = t
                elif t - finished_at >= RECORD_CLOSES_MS and key != ord("u"):
                    break
            if key == ord("n") and guide is not None and guide.current is not None:
                said, said_cuts = [], []
                if record is None:
                    previous = answer(guide.skip(), "not recognised")
                else:
                    previous = answer(guide.skip(), "recorded as not found")
                    record.key(NOT_CUT, len(guide.attempts), t)
                    if guide.current is None:
                        record.finished(t)
            if key == ord("k") and record is not None and guide is not None and guide.current:
                said, said_cuts = [], []
                previous = answer(guide.unknown(), "not known, left out")
                record.key(UNKNOWN, len(guide.attempts), t)
                if guide.current is None:
                    record.finished(t)
            if key == ord("u") and guide is not None and guide.attempts:
                if record is not None:
                    record.key(RETAKE, len(guide.attempts), t)
                    prompted = -1  # the prompt taken back appears again, as a new one
                guide.undo()
                said, said_cuts = [], []
                previous = "taken back: make this sign again"
                if log is not None:
                    with open(log / "guide.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"undo": len(guide.attempts) + 1}) + "\n")
        else:
            while (last := recogniser.end()) is not None:
                print(describe(last, recogniser.confident(last)), flush=True)
    finally:
        cap.release()
        if reference is not None:
            reference.release()
        if trace is not None:
            trace.close()
        if log is not None and stream_t:
            save_stream(log, stream_t, stream_points, aspect, stream_path)
        if record is not None and record.folder is not None:
            if stream_t:
                save_stream(record.folder, stream_t, stream_points, aspect, stream_path)
            record.end(stream_t[-1] if stream_t else 0, len(stream_t))
            print(f"recorded in {record.folder}", flush=True)
        cv2.destroyAllWindows()
