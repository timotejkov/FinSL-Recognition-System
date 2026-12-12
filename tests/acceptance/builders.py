"""Synthetic test data for the M0 acceptance tests.

The fixtures imitate the structure of the CFinSL release (ELAN files with one
ID-gloss tier per signer and hand, `ID_<n>_oik` and `ID_<n>_vas`, child tiers
`@_<n>_oik` and `@_<n>_vas`, gloss codes from the CFinSL annotation
guidelines) and of a Signbank gloss export. They contain no corpus data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

HAND_SUFFIX = {"right": "oik", "left": "vas"}


# --------------------------------------------------------------------------- video


def make_video(path: Path, seconds: float = 4.0, fps: int = 25, width: int = 320, height: int = 240) -> Path:
    """Write a short synthetic MP4. Uses ffmpeg, or OpenCV when ffmpeg is absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi",
                "-i", f"testsrc=duration={seconds}:size={width}x{height}:rate={fps}",
                "-pix_fmt", "yuv420p", "-c:v", "libx264",
                # Distinct bytes per file: the landmark cache is content-addressed.
                "-metadata", f"title={path.name}", str(path),
            ],
            check=True,
        )
        return path
    try:
        import cv2  # type: ignore
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("synthetic video needs ffmpeg or opencv-python") from exc
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for i in range(int(seconds * fps)):
        frame = np.full((height, width, 3), (i * 7 + len(path.name) * 13) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- ELAN


@dataclass
class Annotation:
    hand: str  # "right" or "left"
    start_ms: int
    end_ms: int
    gloss: str
    child: str | None = None  # child-tier code such as "@epä"


@dataclass
class SignerTrack:
    participant: str  # global signer code, e.g. "S01"
    index: int  # 1 or 2: position of the signer in the session
    annotations: list[Annotation] = field(default_factory=list)


@dataclass
class Session:
    name: str
    signers: list[SignerTrack]
    has_overview_video: bool = True

    def video_name(self, participant: str | None) -> str:
        return f"{self.name}_{participant or 'overview'}.mp4"

    def write(self, eaf_dir: Path, video_dir: Path, seconds: float = 4.0) -> Path:
        eaf_dir.mkdir(parents=True, exist_ok=True)
        video_dir.mkdir(parents=True, exist_ok=True)
        media = [self.video_name(s.participant) for s in self.signers]
        if self.has_overview_video:
            media.append(self.video_name(None))
        for name in media:
            make_video(video_dir / name, seconds=seconds)
        path = eaf_dir / f"{self.name}.eaf"
        path.write_bytes(build_eaf(self, media))
        return path


def build_eaf(session: Session, media: list[str]) -> bytes:
    root = ET.Element(
        "ANNOTATION_DOCUMENT",
        {"AUTHOR": "", "DATE": "2014-01-01T00:00:00+02:00", "FORMAT": "3.0", "VERSION": "3.0"},
    )
    header = ET.SubElement(root, "HEADER", {"MEDIA_FILE": "", "TIME_UNITS": "milliseconds"})
    for name in media:
        ET.SubElement(
            header,
            "MEDIA_DESCRIPTOR",
            {"MEDIA_URL": f"file:///corpus/video/{name}", "MIME_TYPE": "video/mp4",
             "RELATIVE_MEDIA_URL": f"../video/{name}"},
        )
    time_order = ET.SubElement(root, "TIME_ORDER")
    slots: list[tuple[str, int]] = []

    def slot(ms: int) -> str:
        sid = f"ts{len(slots) + 1}"
        slots.append((sid, ms))
        return sid

    tiers: list[ET.Element] = []
    ann_id = 0
    for signer in session.signers:
        for hand, suffix in HAND_SUFFIX.items():
            tier_id = f"ID_{signer.index}_{suffix}"
            parent = ET.Element(
                "TIER",
                {"LINGUISTIC_TYPE_REF": "ID-glossi", "PARTICIPANT": signer.participant, "TIER_ID": tier_id},
            )
            child = ET.Element(
                "TIER",
                {"LINGUISTIC_TYPE_REF": "ID-lisä", "PARENT_REF": tier_id,
                 "PARTICIPANT": signer.participant, "TIER_ID": f"@_{signer.index}_{suffix}"},
            )
            for a in signer.annotations:
                if a.hand != hand:
                    continue
                ann_id += 1
                aid = f"a{ann_id}"
                wrap = ET.SubElement(parent, "ANNOTATION")
                al = ET.SubElement(
                    wrap, "ALIGNABLE_ANNOTATION",
                    {"ANNOTATION_ID": aid, "TIME_SLOT_REF1": slot(a.start_ms), "TIME_SLOT_REF2": slot(a.end_ms)},
                )
                ET.SubElement(al, "ANNOTATION_VALUE").text = a.gloss
                if a.child:
                    ann_id += 1
                    cwrap = ET.SubElement(child, "ANNOTATION")
                    ref = ET.SubElement(
                        cwrap, "REF_ANNOTATION", {"ANNOTATION_ID": f"a{ann_id}", "ANNOTATION_REF": aid}
                    )
                    ET.SubElement(ref, "ANNOTATION_VALUE").text = a.child
            tiers += [parent, child]
    for sid, ms in slots:
        ET.SubElement(time_order, "TIME_SLOT", {"TIME_SLOT_ID": sid, "TIME_VALUE": str(ms)})
    root.extend(tiers)
    for lt, constraint in (("ID-glossi", None), ("ID-lisä", "Symbolic_Association")):
        attrs = {"GRAPHIC_REFERENCES": "false", "LINGUISTIC_TYPE_ID": lt, "TIME_ALIGNABLE": "true" if constraint is None else "false"}
        if constraint:
            attrs["CONSTRAINTS"] = constraint
        ET.SubElement(root, "LINGUISTIC_TYPE", attrs)
    ET.SubElement(root, "CONSTRAINT", {"DESCRIPTION": "1-1 association with a parent annotation", "STEREOTYPE": "Symbolic_Association"})
    ET.indent(root)
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")


# --------------------------------------------------------------------------- Signbank


def write_signbank_export(source: Path, entries: list[dict]) -> Path:
    """A Signbank gloss export: glosses.csv plus one citation video per entry."""
    (source / "videos").mkdir(parents=True, exist_ok=True)
    with (source / "glosses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Signbank ID", "Annotation ID Gloss", "Finnish", "Swedish", "Video"])
        w.writeheader()
        for e in entries:
            video = f"videos/{e['id']}.mp4"
            make_video(source / video, seconds=2.0)
            w.writerow({"Signbank ID": e["id"], "Annotation ID Gloss": e["gloss"],
                        "Finnish": e.get("fi", ""), "Swedish": e.get("sv", ""), "Video": video})
    return source


# --------------------------------------------------------------------------- manifests


def synthetic_manifest_rows(spec: list[tuple[str, int, int]], video: Path, licence: str = "CC-BY-NC-SA-4.0") -> list[dict]:
    """Manifest rows for (gloss, tokens, signers) triples.

    Tokens are spread round-robin over the first `signers` signer codes, so a
    sign with 20 tokens from 5 signers has 4 tokens per signer.
    """
    digest = sha256_file(video)
    rows: list[dict] = []
    t = 0
    for gloss, tokens, signers in spec:
        for i in range(tokens):
            signer = f"S{(i % signers) + 1:02d}"
            rows.append({
                "clip_id": f"syn-{gloss}-{i:04d}",
                "source": "cfinsl-p1",
                "source_version": "synthetic",
                "licence": licence,
                "signer_id": signer,
                "fold": (int(signer[1:]) - 1) % 5,
                "sign_id": None,
                "gloss": gloss,
                "category": "lexical",
                "video_path": str(video),
                "video_sha256": digest,
                "start_ms": (t % 3000),
                "end_ms": (t % 3000) + 400,
                "camera_view": "signer",
                "hands": "right",
            })
            t += 50
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------- pretraining landmarks


def write_gislr_reference(path: Path, frames: int = 3) -> Path:
    """A landmark file laid out like the Google Isolated Sign Language
    Recognition (Kaggle) parquet files: 543 points per frame
    (468 face, 21 left hand, 33 pose, 21 right hand)."""
    import pandas as pd  # imported lazily: only the compatibility check needs it

    rows = []
    for frame in range(frames):
        for kind, n in (("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)):
            for i in range(n):
                rows.append({"frame": frame, "row_id": f"{frame}-{kind}-{i}", "type": kind,
                             "landmark_index": i, "x": 0.5, "y": 0.5, "z": 0.0})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)
    return path
