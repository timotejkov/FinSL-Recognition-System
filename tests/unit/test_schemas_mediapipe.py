import os
from pathlib import Path

import numpy as np
import pytest

from finsl.schemas_api import SCHEMA_FILES, load_schema


@pytest.mark.parametrize("name", sorted(SCHEMA_FILES))
def test_schemas_are_valid(name: str) -> None:
    assert load_schema(name)["$schema"].endswith("2020-12/schema")


@pytest.mark.mediapipe
def test_mediapipe_backend_on_blank_video(tmp_path: Path) -> None:
    pytest.importorskip("mediapipe")
    from finsl.config import DEFAULTS
    from finsl.landmarks.backends import default_model_path, make_backend
    from finsl.landmarks.video import iter_frames

    from .conftest import write_video

    model = os.environ.get("FINSL_HOLISTIC_MODEL") or str(default_model_path())
    if not Path(model).is_file():
        pytest.skip("Holistic Landmarker model not available")
    backend = make_backend({**DEFAULTS["landmarks"], "model_path": model})
    seq = backend.process(iter_frames(write_video(tmp_path / "v.avi", frames=5, size=(320, 240))))
    assert seq.n_frames == 5
    assert backend.version.startswith("mediapipe-")
    # Nobody in a blank video: every part missing, as NaN.
    assert not seq.present("left_hand").any()
    assert np.isnan(seq.parts["face"]).all()
