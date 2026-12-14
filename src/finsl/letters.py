"""Recording letter samples: a person at a camera makes the letters of the manual
alphabet one at a time, and the landmarks are kept to train and test a letter recogniser.

No labelled FinSL letter data exists, so the samples are recorded. A session is a folder
``<signer>-NNN`` like a test recording (:mod:`finsl.testset`), with

- ``session.json``: ``"purpose": "letter-samples"``, who (a code, never a name), the hand
  the letters are made with, the programme and its seed, the code version and what the
  person agreed to;
- ``events.jsonl``: each letter as it appeared (``prompt``), each key (``done``: the letter
  is made; ``again``: the letter before is made again; ``cannot``: the person
  cannot make this letter), ``finished`` and ``end``;
- ``stream.npz``: the landmarks of every frame (:func:`finsl.demo.save_stream`).

No picture and no video is stored, and no model runs. Unlike a test recording, these
samples are training data, and the person is told so before anything is stored.

:func:`samples` says which stretch of the stream is a sample of which letter: from the
moment the letter appeared until ``done``. The person lowers the hand after every letter,
so the hand comes up, makes the letter (some letters have a movement) and is still up at
the end of the stretch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import BackendError, ConfigError, InputMissingError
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


@dataclass
class Session(Recording):
    """Writes one session of letter samples; the folder and the stream are those of a
    test recording, the header and the events are its own. ``hand`` is the hand the
    person makes the letters with."""

    schema = SESSION_SCHEMA
    consent = {"fi": " ".join(CONSENT_FI), "en": " ".join(CONSENT)}  # noqa: RUF012

    hand: str = "right"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.hand not in ("right", "left"):
            raise ConfigError("the hand of letter samples is right or left")
        self.header = {**self.header, "purpose": PURPOSE, "hand": self.hand}

    def letter(self, n: int, letter: str, t_ms: int) -> None:
        """Letter ``n`` of the programme appeared on the screen."""
        self._write({"event": "prompt", "n": n, "letter": letter, "t": t_ms})


@dataclass
class Programme:
    """Where a recording is in its letters."""

    letters: list[str]
    at: int = 0  # how many letters are behind

    @property
    def current(self) -> str | None:
        return self.letters[self.at] if self.at < len(self.letters) else None

    def press(self, what: str) -> int | None:
        """Take a key; the number (from 1) of the letter it is about, None when it says
        nothing here (:data:`AGAIN` at the first letter, any other after the last)."""
        if what == AGAIN:
            if self.at == 0:
                return None
            self.at -= 1
            return self.at + 1
        if self.current is None:
            return None
        self.at += 1
        return self.at


def samples(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The samples of a session, in the order of the programme: ``n``, ``letter`` and the
    stretch ``start_ms`` to ``end_ms`` of the stream, from the appearance of the letter to
    its :data:`DONE`. A letter made again (:data:`AGAIN`) counts as it was made last, and
    one taken back and then left (:data:`CANNOT`, or the session ended) gives none."""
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
                }
            shown = None
    return [out[n] for n in sorted(out)]


def page_lines(
    letter: str | None, n: int, total: int, problem: str | None, unit: int
) -> list[tuple[str, int]]:
    """The text beside the camera picture as (text, font size) for a unit of size: the
    letter to make, where the programme is, what is wrong with the picture, the keys.
    Finnish first. Without a letter the programme is through and the window closes."""
    if letter is None:
        return [
            ("valmis, kiitos / finished, thank you", unit // 14),
            ("ikkuna sulkeutuu / the window closes", unit // 24),
        ]
    return [
        (f"kirjain / letter {n} / {total}", unit // 24),
        (letter, unit // 3),
        (problem or "", unit // 30),
        ("laske käsi jokaisen kirjaimen jälkeen", unit // 30),
        ("    lower your hand after every letter", unit // 30),
        ("välilyönti: kirjain on tehty", unit // 30),
        ("    space: the letter is made", unit // 30),
        ("u: edellinen uudestaan / the one before again", unit // 30),
        ("k: en osaa tätä kirjainta", unit // 30),
        ("    I cannot make this letter", unit // 30),
    ]


def run(
    backend: Any, session: Session, programme: Programme, camera: int = 0
) -> None:  # pragma: no cover - needs a camera, a display and MediaPipe
    """Show the camera with landmarks and one letter at a time until the programme is
    through or q or Esc, and keep the session. The person agrees on the screen first."""
    import cv2

    from . import demo

    if not hasattr(backend, "stream"):
        raise BackendError(f"the {backend.name} backend cannot process a live stream")
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise InputMissingError(
            f"camera {camera} cannot be opened (on macOS, allow the terminal to use the "
            "camera in System Settings > Privacy & Security > Camera)"
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    shown: list[np.ndarray] = []

    def rgb_frames() -> Any:
        for t, bgr in demo._frames(cv2, cap, live=True):
            shown[:] = [bgr]
            yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    demo.open_window(cv2)
    if not demo.agreed(cv2, session.signer, (CONSENT_FI, CONSENT)):
        cap.release()
        cv2.destroyAllWindows()
        return
    folder = session.start(demo.camera_rate(cap))
    stream_path = folder / "stream.npz"
    stream_t: list[int] = []
    stream_points: list[np.ndarray] = []
    stream_saved = 0
    aspect = 0.0
    prompted = -1  # the place in the programme of the prompt last written
    prompted_at = 0
    finished_at: int | None = None
    total = len(programme.letters)
    try:
        for t, parts in backend.stream(rgb_frames()):
            bgr = shown[0]
            aspect = bgr.shape[1] / bgr.shape[0]
            window = demo.window_size(cv2)
            tall = demo.view_height(window, aspect + demo.PANEL_WIDTH)
            bgr = cv2.resize(bgr, (round(tall * aspect), tall))
            points = demo.frame_points(parts, aspect)
            stream_t.append(t)
            stream_points.append(points)
            if t - stream_saved >= demo.STREAM_SAVED_MS:
                demo.save_stream(folder, stream_t, stream_points, aspect, stream_path)
                stream_saved = t
            letter = programme.current
            if letter is not None and programme.at != prompted:
                prompted, prompted_at = programme.at, t
                session.letter(prompted + 1, letter, t)
            demo.draw_landmarks(cv2, bgr, points, aspect)
            bgr = cv2.flip(bgr, 1)  # a camera is shown like a mirror
            lines = page_lines(letter, programme.at + 1, total, demo.framing_problem(points), tall)
            text = demo.guide_text(tall, round(tall * demo.PANEL_WIDTH), lines)
            cv2.imshow(demo.WINDOW, demo.fitted(np.hstack([bgr, text]), window))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            what = KEYS.get(key)
            if what == DONE and t - prompted_at < MIN_SAMPLE_MS:
                what = None
            if what is not None and (n := programme.press(what)) is not None:
                session.key(what, n, t)
                prompted = -1  # a letter taken back appears again, as a new prompt
                if programme.current is None:
                    session.finished(t)
            # The recording ends by itself when its programme is through; the last letter
            # can still be taken back while the last page is shown.
            if programme.current is not None:
                finished_at = None
            elif finished_at is None:
                finished_at = t
            elif t - finished_at >= demo.RECORD_CLOSES_MS:
                break
    finally:
        cap.release()
        if session.folder is not None:
            if stream_t:
                demo.save_stream(session.folder, stream_t, stream_points, aspect, stream_path)
            session.end(stream_t[-1] if stream_t else 0, len(stream_t))
            print(f"recorded in {session.folder}", flush=True)
        cv2.destroyAllWindows()
