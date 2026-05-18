"""Tests for generated action example videos."""

from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from action.definitions import get_action_classes
from scripts.generate_action_example_videos import ACTION_LABELS, FPS, FRAMES, OUTPUT_DIR


def test_generated_action_examples_cover_default_actions():
    """Generated examples should stay aligned with the default 8 action classes."""
    actions = [action for action, _, _ in ACTION_LABELS]

    assert actions == get_action_classes()
    assert len(actions) == 8


def test_generated_action_example_videos_are_readable():
    """Committed MP4 examples should be readable and contain the expected frames."""
    for _action, slug, _display_name in ACTION_LABELS:
        video_path = OUTPUT_DIR / f"{slug}.mp4"
        cap = cv2.VideoCapture(str(video_path))
        try:
            assert video_path.exists(), f"missing generated example: {video_path}"
            assert cap.isOpened(), f"unreadable generated example: {video_path}"
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAMES
            assert round(cap.get(cv2.CAP_PROP_FPS)) == FPS
        finally:
            cap.release()
