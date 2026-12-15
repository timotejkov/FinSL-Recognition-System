"""Drawing for the camera windows of ``finsl demo`` and ``finsl letters record``:
landmarks over the picture, text with Ä and Ö, the window itself and the consent page.

Needs Pillow (the ``demo`` extra) for text.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from .model import features
from .testset import CONSENT, CONSENT_FI, CONSENT_KEYS, CONSENT_KEYS_FI

HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10)]
HAND_BONES += [(10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18)]
HAND_BONES += [(18, 19), (19, 20), (0, 17)]
ARM_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# BGR. The signer's right hand, left hand, body and lips.
COLOURS = {
    "right_hand": (80, 160, 255),
    "left_hand": (255, 200, 60),
    "pose": (220, 220, 220),
    "lips": (160, 160, 255),
}
# How long the last page of a test recording is shown before the window closes.
RECORD_CLOSES_MS = 8000
WINDOW = "FinSL demo (q: quit)"
PANEL_WIDTH = 8 / 9  # of the guided view's side panel, in picture heights


def draw_landmarks(bgr: np.ndarray, points: np.ndarray, aspect: float) -> None:
    """Draw the points the model sees on the frame, in place."""
    h = bgr.shape[0]
    px = points / np.array([aspect, 1.0], np.float32) * np.array([bgr.shape[1], h], np.float32)
    ok = np.isfinite(px).all(axis=1)

    def bones(part: str, pairs: list[tuple[int, int]]) -> None:
        o = features.SLICES[part].start
        for a, b in pairs:
            if ok[o + a] and ok[o + b]:
                pa, pb = px[o + a].astype(int), px[o + b].astype(int)
                cv2.line(bgr, tuple(pa), tuple(pb), COLOURS[part], 2, cv2.LINE_AA)

    bones("pose", ARM_BONES)
    bones("right_hand", HAND_BONES)
    bones("left_hand", HAND_BONES)
    for part, sl in features.SLICES.items():
        r = 2 if part == "lips" else 4
        for p in px[sl][ok[sl]].astype(int):
            cv2.circle(bgr, tuple(p), r, COLOURS[part], -1, cv2.LINE_AA)


@lru_cache
def _font(size: int) -> Any:
    from PIL import ImageFont

    # Glosses have Ä and Ö, which OpenCV's own text drawing lacks.
    for name in ("Arial.ttf", "Helvetica.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def draw_text(
    bgr: np.ndarray,
    result: list[tuple[str, float]] | None,
    status: str = "",
    warn: bool = False,
) -> np.ndarray:
    """The recognised sign in large type with the runners-up below it, on a dark band at
    the top, and a small status line at the bottom (amber with ``warn``). Drawn with Pillow
    for Ä and Ö."""
    from PIL import Image, ImageDraw

    h = bgr.shape[0]
    big, small = _font(h // 10), _font(h // 24)
    img = Image.fromarray(bgr[:, :, ::-1]).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if result:
        draw.rectangle((0, 0, img.width, h // 5), fill=(0, 0, 0, 150))
        gloss, p = result[0]
        draw.text((h // 30, h // 60), f"{gloss}  {p:.0%}", font=big, fill=(255, 255, 255, 255))
        rest = "   ".join(f"{g} {q:.0%}" for g, q in result[1:])
        draw.text((h // 30, h // 7), rest, font=small, fill=(200, 200, 200, 255))
    if status:
        draw.rectangle((0, h - h // 16, img.width, h), fill=(0, 0, 0, 150))
        colour = (255, 190, 60, 255) if warn else (200, 200, 200, 255)
        # A line too long for the picture is set smaller, not cut off at the edge.
        room = img.width - 2 * (h // 30)
        fits = (
            small
            if small.getlength(status) <= room
            else _font(int(h // 24 * room / small.getlength(status)))
        )
        draw.text((h // 30, h - h // 18), status, font=fits, fill=colour)
    out = np.asarray(Image.alpha_composite(img, layer).convert("RGB"))
    return np.ascontiguousarray(out[:, :, ::-1])


def guide_text(height: int, width: int, lines: list[tuple[str, int]]) -> np.ndarray:
    """Text lines (text, font size) on black, each set smaller where it would not fit the
    width: sign names differ much in length and must not be cut off."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    margin = max(4, height // 30 if height < width else width // 20)
    y = margin
    for text, size in lines:
        font = _font(size)
        if text and font.getlength(text) > width - 2 * margin:
            size = max(8, int(size * (width - 2 * margin) / font.getlength(text)))
            font = _font(size)
        draw.text((margin, y), text, font=font, fill=(255, 255, 255))
        y += size * 3 // 2
    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


def boxed(frame: np.ndarray | None, width: int, height: int) -> np.ndarray:
    """``frame`` as large as fits in a black picture of this size, in its middle."""
    out = np.zeros((height, width, 3), np.uint8)
    if frame is None:
        return out
    scale = min(width / frame.shape[1], height / frame.shape[0])
    w, h = max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))
    y, x = (height - h) // 2, (width - w) // 2
    out[y : y + h, x : x + w] = cv2.resize(frame, (w, h))
    return out


def view_height(window: tuple[int, int], aspect: float) -> int:
    """The height to draw a view of width ``aspect`` heights at, so that it is as large
    as fits in a window of (width, height): what is drawn smaller than the window is
    blown up by it and blurred, and a signer two metres from the screen cannot read it."""
    w, h = window
    if w <= 0 or h <= 0:
        return 720
    return max(240, min(1440, h, int(w / aspect)))


def fitted(image: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """``image`` in the middle of a black picture with the proportions of the window, so
    that a window that stretches its picture to fill itself does not distort it."""
    h, w = image.shape[:2]
    if min(window) <= 0:
        return image
    ratio = window[0] / window[1]
    full_w, full_h = max(w, round(h * ratio)), max(h, round(w / ratio))
    out = np.zeros((full_h, full_w, 3), np.uint8)
    y, x = (full_h - h) // 2, (full_w - w) // 2
    out[y : y + h, x : x + w] = image
    return out


def window_size() -> tuple[int, int]:  # pragma: no cover - needs a display
    """The size of the demo's window, (0, 0) when it cannot be told."""
    try:
        _, _, w, h = cv2.getWindowImageRect(WINDOW)
    except cv2.error:
        return 0, 0
    return int(w), int(h)


def open_window() -> None:  # pragma: no cover - needs a display
    """A window the user can enlarge or make full screen; the view follows its size."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1600, 900)


def consent_page(
    signer: str, texts: tuple[list[str], list[str]] = (CONSENT_FI, CONSENT)
) -> np.ndarray:
    """The page a signer reads before a recording: what is stored (``texts``, in Finnish
    and in English; a test recording's by default), and their code, which they need to
    have the recording deleted later."""
    lines = [
        (f"Koodisi / Your code: {signer}", 40),
        ("", 8),
        *((line, 22) for line in texts[0]),
        ("", 8),
        *((line, 22) for line in texts[1]),
        ("", 8),
        (CONSENT_KEYS_FI, 26),
        (CONSENT_KEYS, 26),
    ]
    return guide_text(760, 1280, lines)


def agreed(
    signer: str, texts: tuple[list[str], list[str]] = (CONSENT_FI, CONSENT)
) -> bool:  # pragma: no cover - needs a display
    """Show what a recording stores and wait for the signer: True for space (agreed),
    False for q or Esc."""
    page = consent_page(signer, texts)
    while True:
        cv2.imshow(WINDOW, fitted(page, window_size()))
        key = cv2.waitKey(50) & 0xFF
        if key == ord(" "):
            return True
        if key in (ord("q"), 27):
            return False
