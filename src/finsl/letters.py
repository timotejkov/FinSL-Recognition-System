"""Recording letter samples: a person at a camera makes the letters of the manual
alphabet one at a time, and the landmarks are kept to train and test a letter recogniser.

No labelled FinSL letter data exists, so the samples are recorded. A session is a folder
``<signer>-NNN``, like a test recording (:mod:`finsl.testset`), with

- ``session.json``: ``"purpose": "letter-samples"``, the person (a code, never a name),
  the hand the letters are made with, the programme and its seed, the code version and
  what the person agreed to;
- ``events.jsonl``: each letter as it appeared (``prompt``, with ``hand_down``: whether
  the hand was seen lowered before it appeared), each key (``done``: the letter is made;
  ``again``: make the previous letter again; ``cannot``: the person cannot make this
  letter), ``finished`` and ``end``;
- ``stream.npz``: the landmarks of every frame (:func:`finsl.stream.save_stream`).

No picture and no video is stored, and no model runs. Unlike a test recording, these
samples are training data, and the person is told so before anything is stored.

:func:`samples` says which stretch of the stream is a sample of which letter: from the
moment the letter appeared until ``done``. A letter appears only once the hand is down
(:func:`hand_down`). The hand then comes up, makes the letter (some letters have a
movement) and is still up when the sample ends. If the hand is not seen to go down, the
next letter appears after :data:`WAIT_MS` anyway, and its prompt records that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import BackendError, ConfigError
from .model.segment import L_SHOULDER, R_SHOULDER, WRISTS
from .testset import Recording

SESSION_SCHEMA = "finsl.letter-session/1"
PURPOSE = "letter-samples"
# The Finnish alphabet as the manual alphabet has it.
LETTERS = [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "Å", "Ä", "Ö"]
CONSENT_FI = [
    "Tämä tallentaa näytteitä sormiaakkosista.",
    "Tallennetaan vain kehosi, käsiesi ja kasvojesi maamerkkipisteet",
    "sekä koodi nimesi sijasta. Videota tai kuvaa ei tallenneta.",
    "Näytteillä koulutetaan kirjainten tunnistin.",
    "Koulutettu malli julkaistaan; näytteitä ei jaeta eikä julkaista.",
    "Näytteet säilytetään, kunnes peruutat suostumuksesi tai projekti",
    "päättyy. Voit peruuttaa milloin tahansa: ilmoita koodisi",
    "tallennuksen vetäjälle, niin näytteesi poistetaan eikä niitä",
    "käytetä uusissa malleissa.",
]
CONSENT = [
    "This records samples of the letters of the manual alphabet.",
    "Only the landmark points of your body, hands and face are stored,",
    "with a code for you instead of your name. No video and no picture.",
    "The samples are used to train a letter recogniser.",
    "The trained model is published; the samples are not shared or published.",
    "They are kept until you withdraw or the project ends. You can withdraw",
    "at any time: give your code to the person running the recording, and",
    "your samples are deleted and left out of models trained after that.",
]
# What a key says of a letter.
DONE = "done"  # the letter is made: the sample ends here
AGAIN = "again"  # the letter before was not right: it is made again
CANNOT = "cannot"  # the person cannot make this letter: no sample
# A key held down repeats: a letter that has only just appeared is not done yet.
MIN_SAMPLE_MS = 700
KEYS = {ord(" "): DONE, ord("u"): AGAIN, ord("k"): CANNOT}
# Letters are made at the height of the shoulders and the chest; a hand at rest hangs or
# lies well below, about 1.7 shoulder widths under the shoulders in dictionary videos.
DOWN_BELOW = 1.0  # shoulder widths under the line of the shoulders
DOWN_FRAMES = 5  # frames in a row before the hand counts as down
WAIT_MS = 4000  # the next letter appears after this even if the hand was not seen down


@dataclass
class Session(Recording):
    """Writes one session of letter samples.

    The folder and the stream are those of a test recording; the header and the events
    are its own. ``hand`` is the hand the person makes the letters with.
    """

    schema = SESSION_SCHEMA
    consent = {"fi": " ".join(CONSENT_FI), "en": " ".join(CONSENT)}  # noqa: RUF012

    hand: str = "right"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.hand not in ("right", "left"):
            raise ConfigError("the hand of letter samples is right or left")
        self.header = {**self.header, "purpose": PURPOSE, "hand": self.hand}

    def letter(self, n: int, letter: str, t_ms: int, hand_down: bool = True) -> None:
        """Record that letter ``n`` of the programme appeared on the screen.

        ``hand_down`` says whether the hand was seen lowered first, so that the sample
        does not begin with the previous letter still held.
        """
        self._write(
            {"event": "prompt", "n": n, "letter": letter, "t": t_ms, "hand_down": hand_down}
        )


@dataclass
class Programme:
    """The letters of a recording and how far it has got."""

    letters: list[str]
    at: int = 0  # how many letters are done

    @property
    def current(self) -> str | None:
        return self.letters[self.at] if self.at < len(self.letters) else None

    def press(self, what: str) -> int | None:
        """Apply a key press.

        Args:
            what: :data:`DONE`, :data:`AGAIN` or :data:`CANNOT`.

        Returns:
            The number (from 1) of the letter the key applies to, or None if the key has
            no effect: :data:`AGAIN` at the first letter, or any key after the last.
        """
        if what == AGAIN:
            if self.at == 0:
                return None
            self.at -= 1
            return self.at + 1
        if self.current is None:
            return None
        self.at += 1
        return self.at


def hand_down(points: np.ndarray, hand: str) -> bool:
    """Whether the hand that makes the letters is lowered in one frame.

    Args:
        points: The stored points of the frame.
        hand: ``"right"`` or ``"left"``.

    Returns:
        True if the wrist is more than :data:`DOWN_BELOW` shoulder widths below the
        shoulder line, or out of the picture. False if the shoulders are not visible,
        because the hand cannot be judged then.
    """
    left, right = points[L_SHOULDER], points[R_SHOULDER]
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return False
    wrist = points[WRISTS[1 if hand == "right" else 0]]
    if not np.isfinite(wrist).all() or wrist[1] > 1:
        return True
    below = wrist[1] - (left[1] + right[1]) / 2
    return bool(below > DOWN_BELOW * np.linalg.norm(left - right))


def samples(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The samples of a session, in programme order.

    A sample runs from the appearance of a letter to its :data:`DONE` key. A letter made
    again (:data:`AGAIN`) counts as it was made last. A letter that was taken back and
    then skipped (:data:`CANNOT`, or the session ended) gives no sample.

    Args:
        events: The events of the session.

    Returns:
        One dict per sample with ``n``, ``letter``, ``start_ms``, ``end_ms`` and
        ``hand_down``: whether the hand was seen lowered before the letter appeared.
        Sessions recorded before this was checked have it as True.
    """
    shown: dict[str, Any] | None = None
    out: dict[int, dict[str, Any]] = {}
    for e in events:
        if e["event"] == "prompt":
            shown = e
        elif e["event"] == "key" and e["key"] == AGAIN:
            out.pop(e["n"], None)
            shown = None
        elif e["event"] == "key" and shown is not None and e["n"] == shown["n"]:
            if e["key"] == DONE:
                out[e["n"]] = {
                    "n": e["n"],
                    "letter": shown["letter"],
                    "start_ms": shown["t"],
                    "end_ms": e["t"],
                    "hand_down": shown.get("hand_down", True),
                }
            shown = None
    return [out[n] for n in sorted(out)]


def page_lines(
    letter: str | None, n: int, total: int, problem: str | None, unit: int
) -> list[tuple[str, int]]:
    """The text shown beside the camera picture, Finnish first.

    Args:
        letter: The letter to make. An empty string means the next letter is waiting for
            the hand to go down. None means the programme is finished and the window
            is about to close.
        n: The number of the letter in the programme, from 1.
        total: The number of letters in the programme.
        problem: What is wrong with the framing, if anything.
        unit: The size that font sizes are derived from.

    Returns:
        The lines as (text, font size).
    """
    if letter == "":
        return [
            (f"kirjain / letter {n} / {total}", unit // 24),
            ("", unit // 6),
            ("laske käsi", unit // 10),
            ("lower your hand", unit // 10),
        ]
    if letter is None:
        return [
            ("valmis, kiitos / finished, thank you", unit // 14),
            ("ikkuna sulkeutuu / the window closes", unit // 24),
        ]
    return [
        (f"kirjain / letter {n} / {total}", unit // 24),
        (letter, unit // 3),
        (problem or "", unit // 30),
        ("välilyönti: kirjain on tehty", unit // 30),
        ("    space: the letter is made", unit // 30),
        ("u: edellinen uudestaan / the one before again", unit // 30),
        ("k: en osaa tätä kirjainta", unit // 30),
        ("    I cannot make this letter", unit // 30),
    ]


def run(
    backend: Any, session: Session, programme: Programme, camera: int = 0
) -> None:  # pragma: no cover - needs a camera, a display and MediaPipe
    """Record a session of letter samples at the camera.

    Shows the camera with landmarks and one letter at a time, until the programme is
    finished or q or Esc is pressed. The person agrees on the screen first.
    """
    import cv2

    # Imported here: stream loads the letter model, which reads this module's constants.
    from . import ui
    from .stream import (
        STREAM_SAVED_MS,
        camera_rate,
        frame_points,
        frames,
        framing_problem,
        open_camera,
        save_stream,
    )

    if not hasattr(backend, "stream"):
        raise BackendError(f"the {backend.name} backend cannot process a live stream")
    cap = open_camera(camera)
    shown: list[np.ndarray] = []

    def rgb_frames() -> Any:
        for t, bgr in frames(cap, live=True):
            shown[:] = [bgr]
            yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    ui.open_window()
    if not ui.agreed(session.signer, (CONSENT_FI, CONSENT)):
        cap.release()
        cv2.destroyAllWindows()
        return
    folder = session.start(camera_rate(cap))
    stream_path = folder / "stream.npz"
    stream_t: list[int] = []
    stream_points: list[np.ndarray] = []
    stream_saved = 0
    aspect = 0.0
    prompted = -1  # the place in the programme of the prompt last written
    prompted_at = 0
    waiting_since = 0  # since when the next letter waits for the hand to go down
    down = 0  # frames in a row with the hand down
    finished_at: int | None = None
    total = len(programme.letters)
    try:
        for t, parts in backend.stream(rgb_frames()):
            bgr = shown[0]
            aspect = bgr.shape[1] / bgr.shape[0]
            window = ui.window_size()
            tall = ui.view_height(window, aspect + ui.PANEL_WIDTH)
            bgr = cv2.resize(bgr, (round(tall * aspect), tall))
            points = frame_points(parts, aspect)
            stream_t.append(t)
            stream_points.append(points)
            if t - stream_saved >= STREAM_SAVED_MS:
                save_stream(folder, stream_t, stream_points, aspect, stream_path)
                stream_saved = t
            letter = programme.current
            down = down + 1 if hand_down(points, session.hand) else 0
            if letter is not None and programme.at != prompted:
                if down >= DOWN_FRAMES or t - waiting_since >= WAIT_MS:
                    prompted, prompted_at = programme.at, t
                    session.letter(prompted + 1, letter, t, hand_down=down >= DOWN_FRAMES)
                else:
                    letter = ""  # not shown yet
            ui.draw_landmarks(bgr, points, aspect)
            bgr = cv2.flip(bgr, 1)  # a camera is shown like a mirror
            lines = page_lines(letter, programme.at + 1, total, framing_problem(points), tall)
            text = ui.guide_text(tall, round(tall * ui.PANEL_WIDTH), lines)
            cv2.imshow(ui.WINDOW, ui.fitted(np.hstack([bgr, text]), window))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            what = KEYS.get(key)
            if what == DONE and t - prompted_at < MIN_SAMPLE_MS:
                what = None
            if what in (DONE, CANNOT) and programme.at != prompted:
                what = None  # the letter has not appeared yet: nothing to say of it
            if what is not None and (n := programme.press(what)) is not None:
                session.key(what, n, t)
                prompted = -1  # a letter taken back appears again, as a new prompt
                waiting_since, down = t, 0
                if programme.current is None:
                    session.finished(t)
            # The recording ends by itself when its programme is finished; the last letter
            # can still be taken back while the last page is shown.
            if programme.current is not None:
                finished_at = None
            elif finished_at is None:
                finished_at = t
            elif t - finished_at >= ui.RECORD_CLOSES_MS:
                break
    finally:
        cap.release()
        if session.folder is not None:
            if stream_t:
                save_stream(session.folder, stream_t, stream_points, aspect, stream_path)
            session.end(stream_t[-1] if stream_t else 0, len(stream_t))
            print(f"recorded in {session.folder}", flush=True)
        cv2.destroyAllWindows()
