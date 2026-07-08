"""Tests for prediction-contract helpers."""

from __future__ import annotations

import pandas as pd

from utils import detect_target_column


def test_target_detection_uses_notebook_candidates() -> None:
    """Target detection should prefer notebook target names."""

    frame = pd.DataFrame({"age": [50], "target": [1], "other": [0]})
    assert detect_target_column(frame) == "target"

