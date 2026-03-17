"""Test configuration and fixtures."""

import sys
from pathlib import Path

import pytest

# Add src to path for imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def sample_keypoints():
    """Sample keypoints for testing (17 keypoints x 3 values: x, y, confidence)."""
    return [
        [0.5, 0.1, 0.9],   # nose
        [0.48, 0.08, 0.85],  # left_eye
        [0.52, 0.08, 0.85],  # right_eye
        [0.45, 0.1, 0.7],   # left_ear
        [0.55, 0.1, 0.7],   # right_ear
        [0.4, 0.25, 0.9],   # left_shoulder
        [0.6, 0.25, 0.9],   # right_shoulder
        [0.35, 0.4, 0.85],  # left_elbow
        [0.65, 0.4, 0.85],  # right_elbow
        [0.3, 0.55, 0.8],   # left_wrist
        [0.7, 0.55, 0.8],   # right_wrist
        [0.45, 0.5, 0.9],   # left_hip
        [0.55, 0.5, 0.9],   # right_hip
        [0.42, 0.75, 0.85], # left_knee
        [0.58, 0.75, 0.85], # right_knee
        [0.4, 0.95, 0.8],   # left_ankle
        [0.6, 0.95, 0.8],   # right_ankle
    ]


@pytest.fixture
def sample_bbox():
    """Sample bounding box for testing [x1, y1, x2, y2]."""
    return [0.2, 0.1, 0.8, 0.95]