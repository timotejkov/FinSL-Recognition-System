"""Minimal, safe reader for ELAN annotation files (.eaf).

Only the parts the importer needs are read: media descriptors, time slots, tiers with
alignable and reference annotations, and the controlled-vocabulary entry references that
link glosses to Suomen Signbank. Parsing uses :mod:`defusedxml` because corpus files are
external input.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree.ElementTree import Element

from defusedxml import ElementTree as SafeET

from ..errors import DataFormatError, InputMissingError


@dataclass(frozen=True)
class MediaDescriptor:
    url: str
    relative_url: str | None
    mime_type: str | None
    time_origin_ms: int

    @property
    def basename(self) -> str:
        ref = self.relative_url or self.url
        return ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Annotation:
    id: str
    tier: str
    start_ms: int | None
    end_ms: int | None
    value: str
    cve_ref: str | None = None
    ref: str | None = None  # parent annotation for reference annotations


@dataclass
class Tier:
    id: str
    participant: str | None
    parent: str | None
    linguistic_type: str | None
    annotations: list[Annotation] = field(default_factory=list)


@dataclass
class EafDocument:
    path: Path
    media: list[MediaDescriptor]
    tiers: dict[str, Tier]

    def annotation_index(self) -> dict[str, Annotation]:
        return {a.id: a for t in self.tiers.values() for a in t.annotations}


def _int_or_none(s: str | None) -> int | None:
    if s is None or s == "":
        return None
    try:
        return int(float(s))
    except ValueError as e:
        raise DataFormatError(f"not a number: {s!r}") from e


def _text(el: Element | None) -> str:
    if el is None or el.text is None:
        return ""
    # NFC, so a gloss typed with a combining diaeresis (a + U+0308) matches the same gloss
    # typed with a precomposed letter.
    return unicodedata.normalize("NFC", el.text.strip())


def parse_eaf(path: str | Path) -> EafDocument:
    p = Path(path)
    if not p.is_file():
        raise InputMissingError(f"EAF file not found: {p}")
    try:
        root = SafeET.parse(str(p)).getroot()
    except SafeET.ParseError as e:
        raise DataFormatError(f"{p}: not valid XML: {e}") from e
    if root.tag != "ANNOTATION_DOCUMENT":
        raise DataFormatError(f"{p}: root element is {root.tag!r}, not ANNOTATION_DOCUMENT")

    media: list[MediaDescriptor] = []
    header = root.find("HEADER")
    if header is not None:
        for md in header.findall("MEDIA_DESCRIPTOR"):
            media.append(
                MediaDescriptor(
                    url=md.get("MEDIA_URL", ""),
                    relative_url=md.get("RELATIVE_MEDIA_URL"),
                    mime_type=md.get("MIME_TYPE"),
                    time_origin_ms=_int_or_none(md.get("TIME_ORIGIN")) or 0,
                )
            )

    slots: dict[str, int | None] = {}
    order = root.find("TIME_ORDER")
    if order is not None:
        for ts in order.findall("TIME_SLOT"):
            slots[ts.get("TIME_SLOT_ID", "")] = _int_or_none(ts.get("TIME_VALUE"))

    tiers: dict[str, Tier] = {}
    for t in root.findall("TIER"):
        tid = t.get("TIER_ID", "")
        tier = Tier(
            id=tid,
            participant=t.get("PARTICIPANT") or None,
            parent=t.get("PARENT_REF") or None,
            linguistic_type=t.get("LINGUISTIC_TYPE_REF") or None,
        )
        for ann in t.findall("ANNOTATION"):
            aa = ann.find("ALIGNABLE_ANNOTATION")
            if aa is not None:
                s1, s2 = aa.get("TIME_SLOT_REF1", ""), aa.get("TIME_SLOT_REF2", "")
                if s1 not in slots or s2 not in slots:
                    raise DataFormatError(f"{p}: tier {tid}: unknown time slot {s1}/{s2}")
                tier.annotations.append(
                    Annotation(
                        id=aa.get("ANNOTATION_ID", ""),
                        tier=tid,
                        start_ms=slots[s1],
                        end_ms=slots[s2],
                        value=_text(aa.find("ANNOTATION_VALUE")),
                        cve_ref=aa.get("CVE_REF"),
                    )
                )
                continue
            ra = ann.find("REF_ANNOTATION")
            if ra is not None:
                tier.annotations.append(
                    Annotation(
                        id=ra.get("ANNOTATION_ID", ""),
                        tier=tid,
                        start_ms=None,
                        end_ms=None,
                        value=_text(ra.find("ANNOTATION_VALUE")),
                        cve_ref=ra.get("CVE_REF"),
                        ref=ra.get("ANNOTATION_REF"),
                    )
                )
        tiers[tid] = tier
    return EafDocument(path=p, media=media, tiers=tiers)
