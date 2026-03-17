"""Tests for multi-person tracking."""

import numpy as np
import pytest

from vision.tracker import (
    KeypointSmoother,
    MultiPersonTracker,
    Track,
    compute_iou,
)


class TestComputeIoU:
    """Tests for IoU computation."""

    def test_iou_identical_boxes(self):
        """Test IoU of identical boxes is 1.0."""
        box = [0, 0, 100, 100]
        iou = compute_iou(box, box)
        assert iou == 1.0

    def test_iou_no_overlap(self):
        """Test IoU of non-overlapping boxes is 0."""
        box1 = [0, 0, 50, 50]
        box2 = [100, 100, 150, 150]
        iou = compute_iou(box1, box2)
        assert iou == 0.0

    def test_iu_partial_overlap(self):
        """Test IoU of partially overlapping boxes."""
        box1 = [0, 0, 100, 100]
        box2 = [50, 50, 150, 150]
        iou = compute_iou(box1, box2)
        # Intersection = 50x50 = 2500
        # Union = 10000 + 10000 - 2500 = 17500
        expected = 2500 / 17500
        assert abs(iou - expected) < 0.001


class TestTrack:
    """Tests for Track dataclass."""

    def test_track_creation(self):
        """Test track can be created."""
        track = Track(
            track_id=1,
            bbox=[0, 0, 100, 100],
            confidence=0.9,
        )
        assert track.track_id == 1
        assert track.hits == 1
        assert track.state == "Tentative"

    def test_track_update(self):
        """Test track update."""
        track = Track(
            track_id=1,
            bbox=[0, 0, 100, 100],
            confidence=0.9,
        )
        track.update([10, 10, 110, 110], 0.95)
        assert track.bbox == [10, 10, 110, 110]
        assert track.confidence == 0.95
        assert track.hits == 2
        assert track.time_since_update == 0

    def test_track_confirmation(self):
        """Test track state changes to Confirmed after enough hits."""
        track = Track(
            track_id=1,
            bbox=[0, 0, 100, 100],
            confidence=0.9,
        )
        assert track.state == "Tentative"
        track.update([10, 10, 110, 110], 0.95)
        track.update([20, 20, 120, 120], 0.95)
        assert track.state == "Confirmed"

    def test_track_mark_missed(self):
        """Test track age increases when missed."""
        track = Track(
            track_id=1,
            bbox=[0, 0, 100, 100],
            confidence=0.9,
        )
        track.mark_missed()
        assert track.time_since_update == 1
        assert track.age == 1


class TestMultiPersonTracker:
    """Tests for MultiPersonTracker."""

    def test_tracker_initialization(self):
        """Test tracker can be initialized."""
        tracker = MultiPersonTracker()
        assert len(tracker.tracks) == 0
        assert tracker.next_id == 1

    def test_single_detection(self):
        """Test tracker with single detection."""
        tracker = MultiPersonTracker()
        detections = [{
            "bbox": [0, 0, 100, 100],
            "confidence": 0.9,
        }]
        tracks = tracker.update(detections)
        assert len(tracks) == 1
        assert 1 in tracks

    def test_multiple_detections(self):
        """Test tracker with multiple detections."""
        tracker = MultiPersonTracker()
        detections = [
            {"bbox": [0, 0, 100, 100], "confidence": 0.9},
            {"bbox": [200, 200, 300, 300], "confidence": 0.8},
        ]
        tracks = tracker.update(detections)
        assert len(tracks) == 2

    def test_track_persistence(self):
        """Test track ID persists across frames."""
        tracker = MultiPersonTracker()

        # Frame 1
        detections = [{"bbox": [0, 0, 100, 100], "confidence": 0.9}]
        tracks1 = tracker.update(detections)
        track_id = list(tracks1.keys())[0]

        # Frame 2 (slightly moved)
        detections = [{"bbox": [5, 5, 105, 105], "confidence": 0.9}]
        tracks2 = tracker.update(detections)

        assert track_id in tracks2

    def test_track_removal(self):
        """Test track is removed after max_age frames without detection."""
        from config import TrackingConfig
        config = TrackingConfig(max_age=2)
        tracker = MultiPersonTracker(config)

        # Add detection
        detections = [{"bbox": [0, 0, 100, 100], "confidence": 0.9}]
        tracker.update(detections)
        assert len(tracker.tracks) == 1

        # Miss frames
        tracker.update([])
        tracker.update([])
        tracker.update([])
        assert len(tracker.tracks) == 0

    def test_tracker_reset(self):
        """Test tracker reset clears all tracks."""
        tracker = MultiPersonTracker()
        detections = [{"bbox": [0, 0, 100, 100], "confidence": 0.9}]
        tracker.update(detections)
        assert len(tracker.tracks) == 1

        tracker.reset()
        assert len(tracker.tracks) == 0
        assert tracker.next_id == 1


class TestKeypointSmoother:
    """Tests for KeypointSmoother."""

    def test_smoother_initialization(self):
        """Test smoother can be initialized."""
        smoother = KeypointSmoother()
        assert len(smoother.history) == 0

    def test_smooth_single_keypoint(self):
        """Test smoothing single keypoint frame."""
        smoother = KeypointSmoother()
        keypoints = np.array([[100, 200, 0.9]] * 17)
        smoothed = smoother.smooth(1, keypoints)
        np.testing.assert_array_equal(smoothed, keypoints)

    def test_smooth_multiple_frames(self):
        """Test smoothing over multiple frames."""
        smoother = KeypointSmoother(alpha=0.5)

        # First frame
        kp1 = np.array([[100, 200, 0.9]] * 17)
        smoother.smooth(1, kp1)

        # Second frame
        kp2 = np.array([[120, 220, 0.9]] * 17)
        smoothed = smoother.smooth(1, kp2)

        # Should be between kp1 and kp2
        assert np.all(smoothed[:, 0] > 100) and np.all(smoothed[:, 0] < 120)

    def test_smoother_reset(self):
        """Test smoother reset clears history."""
        smoother = KeypointSmoother()
        keypoints = np.array([[100, 200, 0.9]] * 17)
        smoother.smooth(1, keypoints)
        assert len(smoother.history) == 1

        smoother.reset()
        assert len(smoother.history) == 0