"""Builders for synthetic test inputs: ELAN files, dictionary exports and videos."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pytest

# (tier, start_ms, end_ms, value, cve_ref, child_code)
Ann = tuple[str, int, int, str, str | None, str | None]


def write_eaf(
    path: Path,
    anns: list[Ann],
    media: list[str] | None = None,
    extra_tiers: list[str] | None = None,
) -> Path:
    slots: list[str] = []
    tiers: dict[str, list[str]] = {}
    child: dict[str, list[str]] = {}
    for n, (tier, start, end, value, cve, code) in enumerate(anns):
        s1, s2 = f"ts{2 * n + 1}", f"ts{2 * n + 2}"
        slots += [
            f'<TIME_SLOT TIME_SLOT_ID="{s1}" TIME_VALUE="{start}"/>',
            f'<TIME_SLOT TIME_SLOT_ID="{s2}" TIME_VALUE="{end}"/>',
        ]
        cve_attr = f' CVE_REF="{cve}"' if cve else ""
        aid = f"a{n + 1}"
        tiers.setdefault(tier, []).append(
            f'<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="{aid}" TIME_SLOT_REF1="{s1}" '
            f'TIME_SLOT_REF2="{s2}"{cve_attr}><ANNOTATION_VALUE>{escape(value)}</ANNOTATION_VALUE>'
            "</ALIGNABLE_ANNOTATION></ANNOTATION>"
        )
        if code:
            ctier = "@" + tier[2:]  # ID_1_oik -> @_1_oik
            child.setdefault(ctier, []).append(
                f'<ANNOTATION><REF_ANNOTATION ANNOTATION_ID="c{n + 1}" ANNOTATION_REF="{aid}">'
                f"<ANNOTATION_VALUE>{escape(code)}</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION>"
            )
    media_xml = "".join(
        f'<MEDIA_DESCRIPTOR MEDIA_URL="file:///corpus/{m}" RELATIVE_MEDIA_URL="./{m}" MIME_TYPE="video/mp4"/>'
        for m in (media or [])
    )
    tier_xml = "".join(
        f'<TIER TIER_ID="{t}" LINGUISTIC_TYPE_REF="CFinSL_SignBank" PARTICIPANT="P{t.split("_")[1]}">{"".join(a)}</TIER>'
        for t, a in tiers.items()
    )
    tier_xml += "".join(
        f'<TIER TIER_ID="{t}" LINGUISTIC_TYPE_REF="SymA_None" PARENT_REF="ID{t[1:]}">{"".join(a)}</TIER>'
        for t, a in child.items()
    )
    tier_xml += "".join(
        f'<TIER TIER_ID="{t}" LINGUISTIC_TYPE_REF="default-lt"/>' for t in extra_tiers or []
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ANNOTATION_DOCUMENT AUTHOR="" DATE="2020-01-01T00:00:00+00:00" FORMAT="3.0" VERSION="3.0">'
        f'<HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">{media_xml}</HEADER>'
        f"<TIME_ORDER>{''.join(slots)}</TIME_ORDER>{tier_xml}</ANNOTATION_DOCUMENT>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return path


def write_video(
    path: Path,
    frames: int = 30,
    fps: float = 25.0,
    size: tuple[int, int] = (96, 64),
    bright: Callable[[int], dict[str, bool]] | None = None,
) -> Path:
    """Write an MJPG AVI. ``bright(i)`` says which regions are lit in frame i."""
    cv2 = pytest.importorskip("cv2")
    w, h = size
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert vw.isOpened()
    for i in range(frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        lit = bright(i) if bright else {"all": True}
        if lit.get("all"):
            img[:] = 200
        if lit.get("image_left"):
            img[:, : w // 3] = 255
        if lit.get("image_right"):
            img[:, w - w // 3 :] = 255
        vw.write(img)
    vw.release()
    return path


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return path


PRIVACY = "https://example.org/privacy"


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Path]:
    """Two narrative files of one pair, two signers, one joint-view video each."""
    eaf = tmp_path / "eaf"
    vid = tmp_path / "video"
    write_eaf(
        eaf / "CFINSL2014_011_01.eaf",
        [
            ("ID_1_oik", 1000, 1500, "TALO", "signbank-ecv-41", None),
            ("ID_1_vas", 1020, 1480, "TALO", "signbank-ecv-41", None),  # two-handed
            ("ID_1_oik", 2000, 2400, "OS:minä", None, None),
            ("ID_1_oik", 2500, 2900, "p-e-k-k-a_sa", None, None),
            ("ID_1_oik", 3000, 3300, "KISSA", None, "@epä"),  # uncertain -> other
            ("ID_2_vas", 1000, 1600, "KOIRA@neg", None, None),  # left only
            ("ID_2_oik", 1700, 1900, "PALM-UP_ele", None, None),
        ],
        media=["CFINSL2014_011_01.mp4"],
        extra_tiers=["Käännös_1"],
    )
    write_eaf(
        eaf / "CFINSL2014_011_02.eaf",
        [("ID_1_oik", 500, 900, "TALO", None, None), ("ID_2_oik", 500, 900, "KOIRA", None, None)],
        media=["CFINSL2014_011_02.mp4"],
    )
    write_video(vid / "CFINSL2014_011_01.mp4", frames=100)
    write_video(vid / "CFINSL2014_011_02.mp4", frames=40)
    return {"eaf": eaf, "video": vid, "root": tmp_path / "data", "tmp": tmp_path}
