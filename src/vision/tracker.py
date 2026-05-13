"""Multi-person tracking using ByteTrack algorithm."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from config import TrackingConfig, get_config
from logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Track:
    """Single person track with state."""

    track_id: int
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    state: str = "Tentative"  # Tentative, Confirmed, Deleted
    keypoints: Optional[List] = None

    def update(self, bbox: List[float], confidence: float, keypoints: Optional[List] = None):
        """Update track with new detection."""
        self.bbox = bbox
        self.confidence = confidence
        self.keypoints = keypoints
        self.hits += 1
        self.time_since_update = 0
        if self.state == "Tentative" and self.hits >= 3:
            self.state = "Confirmed"

    def mark_missed(self):
        """Mark track as missed (no detection this frame)."""
        self.age += 1
        self.time_since_update += 1

    @property
    def center(self) -> tuple:
        """Get center of bounding box."""
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)

    @property
    def area(self) -> float:
        """Get area of bounding box."""
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


class MultiPersonTracker:
    """
    Multi-person tracker using ByteTrack algorithm.

    ByteTrack associates detections by considering both high and low confidence
    detections, reducing ID switches during occlusion.
    """

    def __init__(self, config: Optional[TrackingConfig] = None):
        """
        Initialize tracker.

        Args:
            config: Tracking configuration. Uses default if not provided.
        """
        self.config = config or get_config().tracking
        self.tracks: Dict[int, Track] = {}
        self.next_id = 1
        self.frame_count = 0

    def update(self, detections: List[dict]) -> Dict[int, Track]:
        """
        Update tracks with new detections.

        Args:
            detections: List of detection dicts with 'bbox', 'confidence', 'keypoints' keys

        Returns:
            Dictionary of track_id -> Track for all active tracks
        """
        self.frame_count += 1

        if not detections:
            for track in self.tracks.values():
                track.mark_missed()
            self._remove_old_tracks()
            return self._get_active_tracks()

        # Separate detections by confidence
        high_thresh = 0.5
        high_dets = [d for d in detections if d["confidence"] >= high_thresh]
        low_dets = [d for d in detections if d["confidence"] < high_thresh]

        # First association: high confidence detections to confirmed tracks
        confirmed_tracks = {tid: t for tid, t in self.tracks.items() if t.state == "Confirmed"}
        matched, unmatched_dets, unmatched_tracks = self._associate(
            high_dets, list(confirmed_tracks.values())
        )

        # Update matched tracks
        for det_idx, track in matched:
            det = high_dets[det_idx]
            track.update(det["bbox"], det["confidence"], det.get("keypoints"))

        # Second association: low confidence detections to unmatched tracks
        unmatched_track_list = [confirmed_tracks[i] for i in unmatched_tracks]
        matched_low, _, _ = self._associate(low_dets, unmatched_track_list)

        for det_idx, track in matched_low:
            det = low_dets[det_idx]
            track.update(det["bbox"], det["confidence"], det.get("keypoints"))

        # Mark remaining unmatched tracks as missed
        for tid in unmatched_tracks:
            if tid in self.tracks:
                self.tracks[tid].mark_missed()

        # Handle tentative tracks (new detections)
        tentative_tracks = {tid: t for tid, t in self.tracks.items() if t.state == "Tentative"}
        matched_tent, unmatched_dets_tent, _ = self._associate(
            [high_dets[i] for i in unmatched_dets], list(tentative_tracks.values())
        )

        for det_idx, track in matched_tent:
            det = [high_dets[i] for i in unmatched_dets][det_idx]
            track.update(det["bbox"], det["confidence"], det.get("keypoints"))

        # Create new tracks for remaining unmatched detections
        remaining_dets = [high_dets[i] for i in unmatched_dets_tent]
        for det in remaining_dets:
            self._create_track(det)

        # Remove old tracks
        self._remove_old_tracks()

        return self._get_active_tracks()

    def _associate(
        self,
        detections: List[dict],
        tracks: List[Track],
    ) -> tuple:
        """
        Associate detections to tracks using IoU.

        Args:
            detections: List of detection dicts
            tracks: List of Track objects

        Returns:
            Tuple of (matched pairs, unmatched_det_indices, unmatched_track_ids)
        """
        if len(detections) == 0:
            return [], [], [t.track_id for t in tracks]

        if len(tracks) == 0:
            return [], list(range(len(detections))), []

        # Compute IoU matrix
        iou_matrix = np.zeros((len(detections), len(tracks)))
        for i, det in enumerate(detections):
            for j, track in enumerate(tracks):
                iou_matrix[i, j] = compute_iou(det["bbox"], track.bbox)

        # Greedy matching
        matched = []
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = [t.track_id for t in tracks]

        while True:
            # Find best match
            max_iou = iou_matrix.max()
            if max_iou < self.config.iou_threshold:
                break

            det_idx, track_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            track = tracks[track_idx]

            matched.append((det_idx, track))
            unmatched_dets.remove(det_idx)
            unmatched_tracks.remove(track.track_id)

            # Zero out row and column
            iou_matrix[det_idx, :] = 0
            iou_matrix[:, track_idx] = 0

        return matched, unmatched_dets, unmatched_tracks

    def _create_track(self, detection: dict) -> Track:
        """Create new track from detection."""
        track = Track(
            track_id=self.next_id,
            bbox=detection["bbox"],
            confidence=detection["confidence"],
            keypoints=detection.get("keypoints"),
            state="Tentative",
        )
        self.tracks[self.next_id] = track
        self.next_id += 1
        logger.debug(f"Created new track {track.track_id}")
        return track

    def _remove_old_tracks(self):
        """Remove tracks that have been missing for too long."""
        to_remove = []
        for tid, track in self.tracks.items():
            if track.time_since_update > self.config.max_age:
                to_remove.append(tid)

        for tid in to_remove:
            del self.tracks[tid]
            logger.debug(f"Removed track {tid}")

    def _get_active_tracks(self) -> Dict[int, Track]:
        """Get all active (non-deleted) tracks."""
        return {
            tid: track
            for tid, track in self.tracks.items()
            if track.state != "Deleted" and track.time_since_update < self.config.max_age
        }

    def get_track(self, track_id: int) -> Optional[Track]:
        """Get track by ID."""
        return self.tracks.get(track_id)

    def get_all_tracks(self) -> Dict[int, Track]:
        """Get all tracks."""
        return self.tracks.copy()

    def reset(self):
        """Reset tracker state."""
        self.tracks.clear()
        self.next_id = 1
        self.frame_count = 0
        logger.info("Tracker reset")


class KeypointSmoother:
    """
    Temporal smoother for keypoint stability.

    Uses exponential moving average to smooth keypoint positions over time.
    """

    def __init__(self, alpha: float = 0.3, window_size: int = 5):
        """
        Initialize smoother.

        Args:
            alpha: Smoothing factor (0-1, higher = less smoothing)
            window_size: Maximum window size for smoothing
        """
        self.alpha = alpha
        self.window_size = window_size
        self.history: Dict[int, List[np.ndarray]] = {}

    def smooth(self, track_id: int, keypoints: np.ndarray) -> np.ndarray:
        """
        Smooth keypoints using exponential moving average.

        Args:
            track_id: Person track ID
            keypoints: Current keypoints [17, 3]

        Returns:
            Smoothed keypoints [17, 3]
        """
        if track_id not in self.history:
            self.history[track_id] = [keypoints.copy()]
            return keypoints.copy()

        history = self.history[track_id]
        history.append(keypoints.copy())

        # Keep only recent history
        if len(history) > self.window_size:
            history.pop(0)

        # Compute exponential moving average
        smoothed = history[0].copy()
        for kp_hist in history[1:]:
            # Only smooth valid keypoints (confidence > 0)
            valid_mask = kp_hist[:, 2] > 0
            smoothed[valid_mask] = self.alpha * kp_hist[valid_mask] + (1 - self.alpha) * smoothed[valid_mask]

        return smoothed

    def reset(self, track_id: Optional[int] = None):
        """Reset smoother for track or all tracks."""
        if track_id is not None:
            self.history.pop(track_id, None)
        else:
            self.history.clear()
