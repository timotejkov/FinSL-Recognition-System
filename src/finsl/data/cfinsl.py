"""CFinSL corpus importer (FR-DAT-01).

Reads ELAN files of the Corpus of Finnish Sign Language and writes one manifest row per
sign token. For each participant it combines the gloss tiers of both hands: annotations
of the same sign that overlap form one two-handed token. It selects the camera view of the
annotated signer, resolves Signbank IDs, and classifies each token by the corpus gloss
codes (see :mod:`finsl.data.glosses`).

Tokens that cannot be used for training (no video, or entirely outside the video) are
counted in the import report and left out of the manifest. Signer identity comes, in order
of preference, from a signer map, from the session's IMDI metadata (``<session>.imdi``
names each signer ``<pair>_<participant>``), from a signer code in the tier's PARTICIPANT
attribute, from the corpus file name (``CFINSL<year>_<pair>_<task>`` plus the participant
number, the same identity IMDI gives where it exists), or as a fallback from the recording session; each row records which (``signer_id_source``),
because a session-derived ID may split one person into several signers.

The import report records the URL of the project's privacy notice (NFR-PRIV-03), or null
while none is published.
"""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeET

from ..errors import ConfigError, DataFormatError, InputMissingError
from ..io_utils import sha256_file, utc_now
from .eaf import Annotation, EafDocument, MediaDescriptor, parse_eaf
from .glosses import classify, split_codes

# Tier PARTICIPANT values that only repeat the position in the session, not a signer code.
_PLACEHOLDER_RX = re.compile(r"^((P|Participant|Osallistuja)\s*)?\d{1,2}$", re.IGNORECASE)

VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".mpg", ".mpeg")
RESOLUTION_KEYS = ("cve_ref", "gloss_lookup", "corpus_gloss", "unresolved")


@dataclass
class _HandAnn:
    ann: Annotation
    hand: str  # "right" | "left"
    codes: tuple[str, ...]

    @property
    def base(self) -> str:
        return split_codes(self.ann.value)[0]


@dataclass
class Token:
    participant: str
    start_ms: int
    end_ms: int
    hands: str
    raw_gloss: str
    cve_ref: str | None
    codes: tuple[str, ...]
    tiers: tuple[str, ...]
    ann_ids: tuple[str, ...]


@dataclass(frozen=True)
class _View:
    path: Path | None
    view: str
    crop: list[float] | None
    status: str  # resolved | missing | ambiguous
    candidates: list[str]
    origin_ms: int
    linked: bool = True


class CfinslImporter:
    def __init__(self, cfg: dict[str, Any], signbank_index: dict[str, Any] | None = None):
        self.cfg = cfg
        if cfg["part"] not in ("p1", "p2"):
            raise ConfigError(f"cfinsl.part must be p1 or p2, not {cfg['part']!r}")
        self.source = f"cfinsl-{cfg['part']}"
        self.gloss_rx = re.compile(cfg["gloss_tier_pattern"])
        self.code_rx = re.compile(cfg["code_tier_pattern"])
        self.signer_rx = re.compile(cfg["signer_pattern"])
        self.cve_rx = re.compile(cfg["cve_id_pattern"])
        self.exclude_rx = (
            re.compile(cfg["exclude_eaf_pattern"]) if cfg.get("exclude_eaf_pattern") else None
        )
        self.signer_map = _load_signer_map(cfg.get("signer_map"))
        self.gloss_to_id = _unique_gloss_index(signbank_index or {})
        self._sha_cache: dict[Path, str] = {}
        self._codes: dict[str, str] = {}
        self._imdi: dict[str, str] = {}
        self._imdi_problem: str | None = None
        self.imdi_rx = re.compile(cfg["imdi_signer_pattern"])
        pattern = cfg.get("filename_signer_pattern")
        self.filename_signer_rx = re.compile(pattern) if pattern else None

    # ------------------------------------------------------------------ public
    def run(
        self, eaf_dir: Path, video_dir: Path | None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not eaf_dir.is_dir():
            raise InputMissingError(f"EAF directory not found: {eaf_dir}")
        if video_dir is not None and not video_dir.is_dir():
            raise InputMissingError(f"video directory not found: {video_dir}")
        eafs = sorted(eaf_dir.rglob("*.eaf"))
        if not eafs:
            raise InputMissingError(f"no .eaf files under {eaf_dir}")
        videos = _index_videos(video_dir) if video_dir else {}

        rows: list[dict[str, Any]] = []
        report: dict[str, Any] = {
            "schema": "finsl.import-report/1",
            "started_at": utc_now(),
            "source": self.source,
            "source_version": self.cfg["source_version"],
            "licence": self.cfg["licence"],
            "privacy_notice_url": self.cfg["privacy_notice_url"],
            "eaf_files": 0,
            "eaf_excluded": [],
            "tokens_without_time": 0,
            "tokens_outside_video": 0,
            "two_handed_merged": 0,
            "video": {"resolved": 0, "missing": 0, "ambiguous": 0},
            "unresolved_video": [],
            "signer_id_session_fallback": [],
            "video_unlinked": [],
            "imdi_rejected": [],
        }
        cats: Counter[str] = Counter()
        no_video: Counter[str] = Counter()
        unmatched: Counter[str] = Counter()
        for eaf_path in eafs:
            rel = eaf_path.relative_to(eaf_dir).as_posix()
            if self.exclude_rx and self.exclude_rx.search(rel):
                report["eaf_excluded"].append(rel)
                continue
            doc = parse_eaf(eaf_path)
            self._codes = {}
            self._imdi, imdi_problem = self._imdi_for(eaf_path)
            self._imdi_problem = imdi_problem
            if imdi_problem:
                report["imdi_rejected"].append({"eaf": rel, "reason": imdi_problem})
            report["eaf_files"] += 1
            tokens, no_time, merged, unmatched_tiers = self._tokens(doc)
            report["tokens_without_time"] += no_time
            report["two_handed_merged"] += merged
            unmatched.update(unmatched_tiers)
            participants = sorted({t.participant for t in tokens}, key=_num_key)
            views = {
                p: self._select_video(doc, eaf_path.stem, p, len(participants), videos, video_dir)
                for p in participants
            }
            for p, v in views.items():
                if v.status != "resolved":
                    report["unresolved_video"].append(
                        {
                            "eaf": rel,
                            "participant": p,
                            "status": v.status,
                            "candidates": v.candidates,
                            "expected": [md.basename for md in doc.media] or [f"{eaf_path.stem}.*"],
                        }
                    )
                if v.path is not None and not v.linked:
                    report["video_unlinked"].append(
                        {"eaf": rel, "participant": p, "video": v.path.name}
                    )
                source, _ = self._signer_id(eaf_path.stem, p)
                if source == "session":
                    report["signer_id_session_fallback"].append({"eaf": rel, "participant": p})
            for tok in tokens:
                v = views[tok.participant]
                report["video"][v.status] += 1
                row = self._row(rel, eaf_path.stem, tok, v, video_dir)
                if row is None:
                    report["tokens_outside_video"] += 1
                    continue
                cats[row["category"]] += 1
                if v.path is None:
                    # Not trainable without its video: reported, not put in the manifest,
                    # so it cannot inflate the candidate-sign count (FR-DAT-04).
                    no_video[row["category"]] += 1
                    continue
                rows.append(row)
        self._propagate_corpus_ids(rows)
        resolved: Counter[str] = Counter()
        for r in rows:
            how = r.pop("_resolution", None)
            if how:
                resolved[how] += 1
        report["tokens"] = sum(cats.values())
        report["tokens_in_manifest"] = len(rows)
        report["tokens_without_video"] = dict(sorted(no_video.items()))
        report["missing_videos"] = sorted(
            {
                m
                for u in report["unresolved_video"]
                if u["status"] == "missing"
                for m in u["expected"]
            }
        )
        report["tokens_by_category"] = dict(sorted(cats.items()))
        report["tiers_unmatched"] = dict(sorted(unmatched.items()))
        # Counts over lexical tokens in the manifest, so they reconcile with it.
        report["sign_id_resolved"] = {k: resolved.get(k, 0) for k in RESOLUTION_KEYS}
        return rows, report

    # ----------------------------------------------------------------- tokens
    def _codes_by_annotation(self, doc: EafDocument) -> dict[str, list[str]]:
        """Codes from the child tiers, keyed by the gloss annotation they belong to.

        Reference annotations point at their parent directly. Time-aligned code
        annotations are attached to every gloss annotation of the same participant and hand
        that they overlap.
        """
        codes: dict[str, list[str]] = defaultdict(list)
        glosses: dict[tuple[str, str], list[Annotation]] = defaultdict(list)
        for tier in doc.tiers.values():
            m = self.gloss_rx.match(tier.id)
            if m:
                glosses[(m.group("participant"), m.group("hand"))].extend(
                    a for a in tier.annotations if a.start_ms is not None and a.end_ms is not None
                )
        for tier in doc.tiers.values():
            m = self.code_rx.match(tier.id)
            if not m:
                continue
            for a in tier.annotations:
                if not a.value:
                    continue
                if a.ref:
                    codes[a.ref].append(a.value)
                elif a.start_ms is not None and a.end_ms is not None:
                    for g in glosses[(m.group("participant"), m.group("hand"))]:
                        assert g.start_ms is not None and g.end_ms is not None
                        if min(a.end_ms, g.end_ms) > max(a.start_ms, g.start_ms):
                            codes[g.id].append(a.value)
        return codes

    def _tokens(self, doc: EafDocument) -> tuple[list[Token], int, int, list[str]]:
        index = doc.annotation_index()
        codes_for = self._codes_by_annotation(doc)
        unmatched: list[str] = []
        by_participant: dict[str, list[_HandAnn]] = defaultdict(list)
        no_time = 0
        for tier in doc.tiers.values():
            m = self.gloss_rx.match(tier.id)
            if not m:
                if not self.code_rx.match(tier.id):
                    unmatched.append(tier.id)
                continue
            participant = m.group("participant")
            if tier.participant and not _PLACEHOLDER_RX.match(tier.participant.strip()):
                self._codes.setdefault(participant, tier.participant.strip())
            hand = self.cfg["hand_names"].get(m.group("hand"), m.group("hand"))
            # Reference annotations on a gloss tier (symbolic subdivision) share their
            # parent's interval: split it evenly between them, in document order.
            siblings: dict[str, list[str]] = defaultdict(list)
            for a in tier.annotations:
                if a.ref and (a.start_ms is None or a.end_ms is None):
                    siblings[a.ref].append(a.id)
            for a in tier.annotations:
                if a.start_ms is None or a.end_ms is None:
                    parent = index.get(a.ref or "")
                    if parent is None or parent.start_ms is None or parent.end_ms is None:
                        no_time += 1
                        continue
                    group = siblings[a.ref or ""]
                    k, n = group.index(a.id), len(group)
                    span = parent.end_ms - parent.start_ms
                    a = Annotation(
                        a.id,
                        a.tier,
                        parent.start_ms + span * k // n,
                        parent.start_ms + span * (k + 1) // n,
                        a.value,
                        a.cve_ref,
                        a.ref,
                    )
                if a.end_ms is None or a.start_ms is None or a.end_ms <= a.start_ms:
                    no_time += 1
                    continue
                by_participant[participant].append(
                    _HandAnn(a, hand, tuple(codes_for.get(a.id, ())))
                )
        tokens: list[Token] = []
        merged = 0
        for participant, anns in by_participant.items():
            toks, n_merged = self._merge_hands(participant, anns)
            tokens.extend(toks)
            merged += n_merged
        tokens.sort(
            key=lambda t: (_num_key(t.participant), t.start_ms, t.end_ms, t.hands, t.ann_ids)
        )
        return tokens, no_time, merged, unmatched

    def _same_sign(self, r: _HandAnn, lh: _HandAnn) -> bool:
        if not r.base or r.base != lh.base:
            return False
        rid, lid = self._cve_id(r.ann.cve_ref), self._cve_id(lh.ann.cve_ref)
        return rid is None or lid is None or rid == lid

    def _merge_hands(self, participant: str, anns: list[_HandAnn]) -> tuple[list[Token], int]:
        """Pair right- and left-hand annotations of the same sign into two-handed tokens.

        Pairs are chosen by largest overlap first across all candidates, so a long
        annotation on one hand is paired with the annotation it overlaps most, not with
        whichever comes first in time.
        """
        right = [h for h in anns if h.hand == "right"]
        left = [h for h in anns if h.hand == "left"]
        min_ov = float(self.cfg["merge_min_overlap"])
        pairs = []
        for i, r in enumerate(right):
            for j, lh in enumerate(left):
                if self._same_sign(r, lh):
                    ov = _overlap_share(r.ann, lh.ann)
                    if ov >= min_ov:
                        pairs.append((-ov, r.ann.start_ms or 0, lh.ann.start_ms or 0, i, j))
        pairs.sort()
        used_r: set[int] = set()
        used_l: set[int] = set()
        out: list[Token] = []
        for _, _, _, i, j in pairs:
            if i in used_r or j in used_l:
                continue
            used_r.add(i)
            used_l.add(j)
            r, lh = right[i], left[j]
            out.append(
                Token(
                    participant=participant,
                    start_ms=min(r.ann.start_ms or 0, lh.ann.start_ms or 0),
                    end_ms=max(r.ann.end_ms or 0, lh.ann.end_ms or 0),
                    hands="both",
                    raw_gloss=r.ann.value,
                    cve_ref=r.ann.cve_ref or lh.ann.cve_ref,
                    codes=tuple(dict.fromkeys(r.codes + lh.codes)),
                    tiers=(r.ann.tier, lh.ann.tier),
                    ann_ids=(r.ann.id, lh.ann.id),
                )
            )
        out += [_token(participant, "right", h) for i, h in enumerate(right) if i not in used_r]
        out += [_token(participant, "left", h) for j, h in enumerate(left) if j not in used_l]
        return out, len(used_r)

    # ------------------------------------------------------------------- rows
    def _row(
        self, rel: str, stem: str, tok: Token, v: _View, video_dir: Path | None
    ) -> dict[str, Any] | None:
        start, end = tok.start_ms + v.origin_ms, tok.end_ms + v.origin_ms
        if end <= 0:
            return None
        start = max(0, start)
        info = classify(tok.raw_gloss, tok.codes)
        sign_id, how = (None, None)
        if info.category == "lexical":
            sign_id, how = self._sign_id(tok.cve_ref, info.gloss)
        signer_source, signer_id = self._signer_id(stem, tok.participant)
        doc_key = rel[:-4] if rel.lower().endswith(".eaf") else rel
        row: dict[str, Any] = {
            "schema": "finsl.manifest/1",
            "clip_id": f"{self.source}:{doc_key}:P{tok.participant}:{start}-{end}:{tok.hands}:{tok.ann_ids[0]}",
            "source": self.source,
            "source_version": str(self.cfg["source_version"]),
            "licence": self.cfg["licence"],
            "signer_id": signer_id,
            "signer_id_source": signer_source,
            "fold": None,
            "sign_id": sign_id,
            "gloss": info.gloss,
            "category": info.category,
            "video_path": v.path.relative_to(video_dir).as_posix()
            if v.path and video_dir
            else None,
            "video_sha256": self._sha(v.path) if v.path else None,
            "start_ms": start,
            "end_ms": end,
            "camera_view": v.view,
            "hands": tok.hands,
            "crop": v.crop,
            "eaf_path": rel,
            "tier": "+".join(tok.tiers),
            "raw_gloss": tok.raw_gloss,
            "codes": list(info.codes),
            "uncertain": info.uncertain,
        }
        if how:
            row["_resolution"] = how
        return row

    def _propagate_corpus_ids(self, rows: list[dict[str, Any]]) -> None:
        """Give unresolved tokens the Signbank ID that the same gloss has elsewhere in the corpus.

        Annotators link most, not all, cells to Signbank. When every linked token of a gloss
        points to one ID, unlinked tokens with that gloss are the same sign; without this
        step one sign would be split into two classes and its token count understated.
        """
        ids: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            if r["category"] == "lexical" and r["sign_id"]:
                ids[r["gloss"]].add(r["sign_id"])
        for r in rows:
            if (
                r["category"] == "lexical"
                and r["sign_id"] is None
                and len(ids.get(r["gloss"], ())) == 1
            ):
                r["sign_id"] = next(iter(ids[r["gloss"]]))
                r["_resolution"] = "corpus_gloss"

    def _cve_id(self, cve_ref: str | None) -> int | None:
        if not cve_ref:
            return None
        m = self.cve_rx.search(cve_ref)
        return int(m.group(1)) if m else None

    def _sign_id(self, cve_ref: str | None, gloss: str) -> tuple[str | None, str]:
        cid = self._cve_id(cve_ref)
        if cid is not None:
            return f"signbank:{cid}", "cve_ref"
        gid = self.gloss_to_id.get(gloss)
        if gid is not None:
            return f"signbank:{gid}", "gloss_lookup"
        return None, "unresolved"

    def _imdi_for(self, eaf_path: Path) -> tuple[dict[str, str], str | None]:
        """Signer IDs by participant from the session's IMDI file, or why none are used.

        IMDI names a signer ``<pair>_<participant>``; the ID adds the recording year from
        the file name, because the pair number alone need not be unique across corpus
        parts. An IMDI file whose pair differs from the file name's is not trusted.
        """
        path = eaf_path.with_suffix(".imdi")
        if not path.is_file():
            return {}, None
        try:
            named = _imdi_signers(path, self.imdi_rx)
        except DataFormatError as e:
            return {}, str(e)
        m = self.signer_rx.match(eaf_path.stem)
        session = m.group("session") if m else ""
        sm = re.match(r"^\D*(?P<year>\d{4})_(?P<pair>\d+)$", session)
        if not sm:
            return {}, f"cannot read year and pair from {eaf_path.stem!r}"
        out: dict[str, str] = {}
        for participant, (pair, number) in named.items():
            if int(pair) != int(sm.group("pair")):
                return {}, f"IMDI pair {pair} differs from the file name's pair {sm.group('pair')}"
            # Same form as the file-name fallback, so one signer gets one ID either way.
            out[participant] = (
                f"{self.cfg['imdi_signer_prefix']}{sm.group('year')}_{sm.group('pair')}_"
                f"{int(number)}"
            )
        return out, None

    def _signer_id(self, stem: str, participant: str) -> tuple[str, str]:
        """Return (source, signer_id).

        The source is ``map``, ``imdi``, ``filename`` (the corpus file naming convention,
        which the IMDI metadata confirms identifies a signer within a pair across tasks),
        ``participant`` or ``session`` (any other file name: not trusted for folds).
        """
        mapped = self.signer_map.get((stem, participant))
        if mapped:
            return "map", mapped
        named = self._imdi.get(participant)
        if named:
            return "imdi", named
        # The corpus file name outranks a PARTICIPANT code, so a code present in only some
        # tasks of a pair cannot split a signer. It is not used when the session's IMDI was
        # rejected: conflicting metadata leaves the identity to a signer map.
        fm = self.filename_signer_rx.match(stem) if self.filename_signer_rx else None
        if fm and not self._imdi_problem:
            n = str(int(participant)) if participant.isdigit() else participant
            return "filename", (
                f"{self.cfg['imdi_signer_prefix']}{fm.group('year')}_{fm.group('pair')}_{n}"
            )
        code = self._codes.get(participant)
        if code and self.cfg.get("signer_from_participant_attribute", True):
            return "participant", code
        m = self.signer_rx.match(stem)
        session = m.group("session") if m else stem
        return "session", f"{session}_P{participant}"

    def _sha(self, p: Path) -> str:
        if p not in self._sha_cache:
            self._sha_cache[p] = sha256_file(p)
        return self._sha_cache[p]

    # ----------------------------------------------------------------- video
    def _select_video(
        self,
        doc: EafDocument,
        stem: str,
        participant: str,
        n_participants: int,
        videos: dict[str, list[Path]],
        video_dir: Path | None,
    ) -> _View:
        if video_dir is None:
            return _View(None, "unknown", None, "missing", [], 0)
        # Candidates are the videos the EAF links by name and the session's other files
        # (the EAF stem plus an optional camera suffix): a session often ships camera files
        # its EAF does not link. An unlinked file is used only when every linked file has
        # the same TIME_ORIGIN, which it then shares (a synchronised multi-camera
        # recording); otherwise its offset is unknown. Camera rules pick one per participant.
        linked: set[Path] = set()
        for md in doc.media:
            linked.update(videos.get(md.basename.lower(), []))
        origins = {md.time_origin_ms for md in doc.media}
        unlinked_origin: int | None = (
            0 if not origins else next(iter(origins)) if len(origins) == 1 else None
        )
        cands = set(linked)
        if unlinked_origin is not None:
            rx_session = re.compile(
                rf"^{re.escape(stem)}{self.cfg['session_video_suffix']}\.\w+$", re.IGNORECASE
            )
            for name, paths in videos.items():
                if rx_session.match(name):
                    cands.update(paths)
        ordered = sorted(cands)
        names = [c.relative_to(video_dir).as_posix() for c in ordered]

        def view(path: Path, name: str, crop: list[float] | None) -> _View:
            origin = _origin(doc.media, path)
            if origin is None:
                assert unlinked_origin is not None
                return _View(path, name, crop, "resolved", names, unlinked_origin, False)
            return _View(path, name, crop, "resolved", names, origin, True)

        for rule in self.cfg.get("camera_views") or []:
            rp = rule.get("participant")
            if rp is not None and str(rp) != participant:
                continue
            rx = re.compile(rule["pattern"], re.IGNORECASE)
            hits = [c for c in ordered if rx.search(c.name)]
            if len(hits) == 1:
                return view(hits[0], str(rule.get("view", "configured")), rule.get("crop"))
        code = self._codes.get(participant)
        if code:
            rx = re.compile(rf"(^|[_\-. ]){re.escape(code)}($|[_\-. ])", re.IGNORECASE)
            hits = [c for c in ordered if rx.search(c.stem)]
            if len(hits) == 1:
                return view(hits[0], "signer", None)
        # No rule decided: one candidate, or else one linked file, is the session's video.
        single = ordered if len(ordered) == 1 else sorted(linked) if len(linked) == 1 else []
        if single:
            if n_participants > 1:
                crop = (self.cfg.get("joint_view_crops") or {}).get(participant)
                return view(single[0], "joint", list(crop) if crop else None)
            return view(single[0], "single", None)
        status = "missing" if not ordered else "ambiguous"
        return _View(None, "unknown", None, status, names, 0)


def _origin(media: list[MediaDescriptor], path: Path) -> int | None:
    """TIME_ORIGIN of the media descriptor that links this video (None when none does)."""
    for md in media:
        if md.basename.lower() == path.name.lower():
            return md.time_origin_ms
    return None


def _token(participant: str, hand: str, h: _HandAnn) -> Token:
    return Token(
        participant=participant,
        start_ms=h.ann.start_ms or 0,
        end_ms=h.ann.end_ms or 0,
        hands=hand,
        raw_gloss=h.ann.value,
        cve_ref=h.ann.cve_ref,
        codes=h.codes,
        tiers=(h.ann.tier,),
        ann_ids=(h.ann.id,),
    )


def _overlap_share(a: Annotation, b: Annotation) -> float:
    assert a.start_ms is not None and a.end_ms is not None
    assert b.start_ms is not None and b.end_ms is not None
    inter = min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms)
    shorter = min(a.end_ms - a.start_ms, b.end_ms - b.start_ms)
    return max(0.0, inter / shorter) if shorter > 0 else 0.0


def _num_key(s: str) -> tuple[int, str]:
    return (int(s), s) if s.isdigit() else (1 << 30, s)


def _index_videos(video_dir: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(video_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
            out[p.name.lower()].append(p)
    return out


def _imdi_signers(path: Path, name_rx: re.Pattern[str]) -> dict[str, tuple[str, str]]:
    """``{participant: (pair, participant as written)}`` from a session's IMDI metadata.

    CFinSL ships ``<session>.imdi`` beside each EAF; its actors with the role
    ``Speaker/Signer`` are named ``<pair>_<participant>`` (for example ``011_1``, "Pair 11
    signer 1"). The numbering is consistent across the tasks of a pair; it is not checked
    against the sex or age given in the corpus's PDF metadata, which disagrees for at
    least one pair (2014_020).
    """
    try:
        root = SafeET.parse(path).getroot()
    except (SafeET.ParseError, DefusedXmlException, OSError) as e:
        raise DataFormatError(f"{path.name}: unreadable IMDI metadata: {e}") from e
    out: dict[str, tuple[str, str]] = {}
    for actor in root.iter():
        if not actor.tag.endswith("Actor"):
            continue
        roles = [c.text or "" for c in actor if c.tag.endswith("Role")]
        if not any("signer" in r.lower() for r in roles):
            continue
        for name_el in (c for c in actor if c.tag.rsplit("}", 1)[-1] == "Name"):
            m = name_rx.match((name_el.text or "").strip())
            if m:
                out.setdefault(
                    str(int(m.group("participant"))), (m.group("pair"), m.group("participant"))
                )
                break
    return out


def _load_signer_map(path: str | None) -> dict[tuple[str, str], str]:
    """CSV with columns eaf_stem, participant, signer_id."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise InputMissingError(f"signer map not found: {p}")
    out: dict[tuple[str, str], str] = {}
    with p.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                key = (row["eaf_stem"].strip(), row["participant"].strip())
                out[key] = row["signer_id"].strip()
            except KeyError as e:
                raise ConfigError(f"{p}: needs columns eaf_stem, participant, signer_id") from e
    return out


def _unique_gloss_index(index: dict[str, Any]) -> dict[str, int]:
    """Map gloss -> Signbank ID for glosses that name exactly one FinSL entry."""
    counts: Counter[str] = Counter()
    first: dict[str, int] = {}
    for sid, entry in index.get("entries", {}).items():
        g = entry.get("gloss")
        if not g:
            continue
        counts[g] += 1
        first.setdefault(g, int(sid))
    return {g: first[g] for g, n in counts.items() if n == 1}
