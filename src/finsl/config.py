"""Configuration: packaged defaults, an optional YAML file, then command-line overrides.

Every command reads one section of the configuration (``cfinsl``, ``signbank``,
``landmarks``, ``audit``, ``checks``). A value given on the command line wins over the file,
which wins over the defaults below.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError, InputMissingError

DEFAULTS: dict[str, Any] = {
    "cfinsl": {
        "part": "p1",
        "source_version": "unknown",
        "licence": "CC-BY-NC-SA-4.0",
        # Tier names from the CFinSL annotation guidelines: ID_<participant>_<oik|vas>.
        "gloss_tier_pattern": r"^ID_(?P<participant>\d+)_(?P<hand>oik|vas)$",
        "code_tier_pattern": r"^@_(?P<participant>\d+)_(?P<hand>oik|vas)$",
        "hand_names": {"oik": "right", "vas": "left"},
        # File names follow CFINSL<year>_<pair>_<task>; a pair keeps its participant numbers
        # across tasks, so <year>_<pair> plus the participant identifies a signer.
        "signer_pattern": r"^(?P<session>CFINSL\d{4}_\d{3})",
        "signer_map": None,
        # IMDI metadata beside an EAF (<session>.imdi) names each signer <pair>_<participant>;
        # that name, with this prefix, is the signer ID when no signer map entry applies.
        # Files of a session besides those its EAF links: <stem><suffix>.<ext>, e.g. the
        # CFinSL camera files <stem>_CAM2_0.mp4 and the previews <stem>_CAM1_0_small.mp4.
        "session_video_suffix": r"(_CAM\d+_\d+(_small)?)?",
        "imdi_signer_pattern": r"^(?P<pair>\d+)_(?P<participant>\d+)$",
        "imdi_signer_prefix": "cfinsl-",
        # Where no IMDI names a signer (part 2 ships none), the CFinSL file name gives the
        # same ID: CFINSL<year>_<pair>_<task> and the participant -> cfinsl-<year>_<pair>_<n>.
        # Set to null for corpora whose file names do not identify signers.
        "filename_signer_pattern": r"^CFINSL(?P<year>\d{4})_(?P<pair>\d{3})_\d+",
        # Use the tier's PARTICIPANT attribute as the signer ID when it holds a signer code
        # (not a placeholder such as "P1"); a camera file whose name contains that code is
        # taken as the signer's own view.
        "signer_from_participant_attribute": True,
        # Trailing digits of an annotation's CVE_REF are taken as the Signbank gloss ID.
        "cve_id_pattern": r"(\d+)$",
        # Two hand annotations with the same gloss are one two-handed token when they
        # overlap by at least this share of the shorter one.
        "merge_min_overlap": 0.5,
        # Rules that pick the camera view per participant when a session has several videos,
        # tried in order; the first rule matching exactly one candidate wins. CFinSL records
        # up to six cameras: CAM2 and CAM4 film participant 1 from the front (CAM4 closer),
        # CAM3 and CAM5 participant 2, CAM1 is a wide shot of both (participant 1 on the
        # left) and CAM6 another angle. Established by correlating hand height in each
        # camera with each participant's annotated signing (sessions 2014_011, 2015_023).
        "camera_views": [
            {"pattern": r"_CAM2_\d+\.\w+$", "participant": 1, "view": "front", "crop": None},
            {"pattern": r"_CAM3_\d+\.\w+$", "participant": 2, "view": "front", "crop": None},
            {"pattern": r"_CAM4_\d+\.\w+$", "participant": 1, "view": "front-close", "crop": None},
            {"pattern": r"_CAM5_\d+\.\w+$", "participant": 2, "view": "front-close", "crop": None},
            {
                "pattern": r"_CAM1_\d+\.\w+$",
                "participant": 1,
                "view": "wide-left",
                "crop": [0.0, 0.0, 0.5, 1.0],
            },
            {
                "pattern": r"_CAM1_\d+\.\w+$",
                "participant": 2,
                "view": "wide-right",
                "crop": [0.5, 0.0, 1.0, 1.0],
            },
        ],
        # When a single video shows both signers: participant 1 sits on the left.
        "joint_view_crops": {"1": [0.0, 0.0, 0.5, 1.0], "2": [0.5, 0.0, 1.0, 1.0]},
        "privacy_notice_url": None,
        "exclude_eaf_pattern": None,
    },
    "signbank": {
        "source": "signbank",
        "source_version": "unknown",
        "licence": "CC-BY-NC-SA-4.0",
        "languages": ["fse"],
    },
    "landmarks": {
        "backend": "mediapipe-holistic",
        "model_path": None,
        "min_face_detection_confidence": 0.5,
        "min_pose_detection_confidence": 0.5,
        "min_hand_landmarks_confidence": 0.5,
        "swap_hands": False,
    },
    "audit": {"min_tokens": 20, "min_signers": 5},
    "model": {
        # Model frame rate: the CFinSL video rate found by the data audit (25 fps).
        "fps": 25.0,
        # Context kept around each corpus token for boundary augmentation.
        "context_ms": 200,
        # Frame rate assumed for GISLR files, which carry frame numbers but no timestamps.
        "gislr_source_fps": 30.0,
    },
    "checks": {
        "min_candidate_signs": 30,
        "min_hands_detected_share": 0.80,
        "min_landmark_coverage": 0.95,
        "min_fps": 20.0,
        "max_response_ms_p95": 1000.0,
        "benchmark_frames": 300,
        "transfer_min_top5": 0.90,
        # The transfer check decides only on complete experiments: every signer fold, and
        # at least this many training seeds per fold.
        "transfer_folds": 5,
        "transfer_min_seeds": 3,
        "min_test_signers": 3,
    },
}


def load_config(path: str | Path | None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path is None:
        return cfg
    p = Path(path)
    if not p.is_file():
        raise InputMissingError(f"config file not found: {p}")
    try:
        user = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{p}: invalid YAML: {e}") from e
    if not isinstance(user, dict):
        raise ConfigError(f"{p}: top level must be a mapping")
    for section, values in user.items():
        if section not in cfg:
            raise ConfigError(f"{p}: unknown section {section!r}; known: {sorted(cfg)}")
        if not isinstance(values, dict):
            raise ConfigError(f"{p}: section {section!r} must be a mapping")
        unknown = set(values) - set(cfg[section])
        if unknown:
            raise ConfigError(f"{p}: unknown keys in {section!r}: {sorted(unknown)}")
        cfg[section].update(values)
    return cfg


def override(section: dict[str, Any], **values: Any) -> dict[str, Any]:
    """Return a copy of ``section`` with every non-None value applied."""
    out = dict(section)
    out.update({k: v for k, v in values.items() if v is not None})
    return out
