"""Video processing module for pose detection."""

import asyncio
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import threading

import cv2
import numpy as np

from action.classifier import ActionClassifier, create_classifier
from action.features import FeatureExtractor
from action.window import SlidingWindowBuffer
from config import get_config
from logging_config import get_logger
from vision.tracker import KeypointSmoother
from vision.pose_infer import PoseDetector, PoseResult

logger = get_logger(__name__)

# Supported video formats
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_FILE_SIZE_MB = 500
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


@dataclass
class VideoProcessingState:
    """State for a video processing job."""

    video_id: str
    filename: str
    filepath: Path
    status: str = "pending"  # pending, processing, completed, error, cancelled
    total_frames: int = 0
    processed_frames: int = 0
    current_action: Optional[str] = None
    error_message: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    fps: float = 25.0
    duration_seconds: float = 0.0
    action_counts: Dict[str, int] = field(default_factory=dict)
    action_durations: Dict[str, float] = field(default_factory=dict)
    frames_results: List[Dict] = field(default_factory=list)
    cancel_flag: bool = False

    @property
    def percentage_complete(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return (self.processed_frames / self.total_frames) * 100


class VideoProcessor:
    """Manages video upload and processing."""

    def __init__(self):
        self.videos: Dict[str, VideoProcessingState] = {}
        self._lock = threading.Lock()
        self._processing_threads: Dict[str, threading.Thread] = {}
        self._detector: Optional[PoseDetector] = None
        self._detector_lock = threading.Lock()
        self._classifier: Optional[ActionClassifier] = None
        self._feature_extractor = FeatureExtractor()
        self._window_buffer = SlidingWindowBuffer(default_window_size=32)
        self._smoother = KeypointSmoother()
        self._last_actions: Dict[int, Dict[str, float]] = {}

    def validate_file(self, filename: str, file_size: int) -> tuple[bool, str]:
        """Validate uploaded file.

        Returns:
            (is_valid, error_message)
        """
        # Check file extension
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            return False, f"Unsupported format. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"

        # Check file size
        if file_size > MAX_FILE_SIZE_BYTES:
            return False, f"File too large. Maximum size: {MAX_FILE_SIZE_MB}MB"

        return True, ""

    def create_video_id(self) -> str:
        """Generate unique video ID."""
        return f"video_{uuid.uuid4().hex[:8]}"

    def register_video(
        self, video_id: str, filename: str, filepath: Path
    ) -> VideoProcessingState:
        """Register a new video for processing."""
        state = VideoProcessingState(
            video_id=video_id,
            filename=filename,
            filepath=filepath,
        )
        with self._lock:
            self.videos[video_id] = state
        logger.info(f"Registered video {video_id}: {filename}")
        return state

    def get_video(self, video_id: str) -> Optional[VideoProcessingState]:
        """Get video state by ID."""
        return self.videos.get(video_id)

    def cancel_processing(self, video_id: str) -> bool:
        """Cancel video processing."""
        state = self.get_video(video_id)
        if state and state.status == "processing":
            state.cancel_flag = True
            state.status = "cancelled"
            logger.info(f"Cancelled processing for video {video_id}")
            return True
        return False

    def start_processing(self, video_id: str) -> bool:
        """Start processing a video in background thread."""
        state = self.get_video(video_id)
        if not state or state.status != "pending":
            return False

        thread = threading.Thread(
            target=self._process_video_thread,
            args=(video_id,),
            daemon=True,
        )
        self._processing_threads[video_id] = thread
        thread.start()
        return True

    def _process_video_thread(self, video_id: str):
        """Process video in background thread."""
        state = self.get_video(video_id)
        if not state:
            return

        try:
            state.status = "processing"
            state.started_at = time.time()

            # Open video file
            cap = cv2.VideoCapture(str(state.filepath))
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {state.filepath}")

            state.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            state.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            state.duration_seconds = state.total_frames / state.fps if state.fps > 0 else 0

            logger.info(
                f"Processing video {video_id}: {state.total_frames} frames @ {state.fps:.2f} fps"
            )

            frame_idx = 0
            action_counts: Dict[str, int] = {}
            action_durations: Dict[str, float] = {}
            frame_duration = 1.0 / state.fps if state.fps > 0 else 0.0
            self._reset_action_state()

            while not state.cancel_flag:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame with the real YOLO Pose detector.
                result = self._process_frame(frame, frame_idx, state.fps)
                timestamp = frame_idx / state.fps

                # Update state
                state.processed_frames = frame_idx + 1
                state.current_action = result.get("action", "unknown")

                # Track action counts
                frame_actions = result.get("actions", [])
                if frame_actions:
                    for action_event in frame_actions:
                        action = action_event.get("action", "unknown")
                        action_counts[action] = action_counts.get(action, 0) + 1
                        action_durations[action] = action_durations.get(action, 0.0) + frame_duration
                else:
                    action = result.get("action", "unknown")
                    action_counts[action] = action_counts.get(action, 0) + 1
                    action_durations[action] = action_durations.get(action, 0.0) + frame_duration

                # Store frame result
                state.frames_results.append(
                    {
                        "frame_number": frame_idx,
                        "timestamp": timestamp,
                        "detections": result.get("detections", []),
                        "actions": frame_actions,
                    }
                )

                frame_idx += 1

            cap.release()

            if state.cancel_flag:
                state.status = "cancelled"
            else:
                state.status = "completed"
                state.action_counts = action_counts
                state.action_durations = action_durations
                state.completed_at = time.time()
                logger.info(
                    f"Completed processing video {video_id}: {frame_idx} frames"
                )

        except Exception as e:
            state.status = "error"
            state.error_message = str(e)
            logger.error(f"Error processing video {video_id}: {e}")

    def _process_frame(self, frame: np.ndarray, frame_idx: int, fps: float = 25.0) -> Dict:
        """Process a single frame for pose detection.

        Uses the existing keypoint feature pipeline and rule/ensemble classifier
        to emit one of the configured 8 action classes once the temporal window
        is ready.
        """
        pose_results = self._get_detector().infer(frame)
        detections = [
            self._pose_to_detection(pose, track_id=i + 1)
            for i, pose in enumerate(pose_results)
        ]

        if not detections:
            return {
                "action": "none",
                "confidence": 0.0,
                "detections": [],
                "actions": [],
            }

        timestamp = frame_idx / fps if fps > 0 else float(frame_idx)
        frame_actions = []
        for detection in detections:
            track_id = detection["track_id"]
            detection["timestamp"] = timestamp
            keypoints = np.array(
                [
                    [kp["x"], kp["y"], kp["confidence"]]
                    for kp in detection["keypoints"]
                ],
                dtype=np.float32,
            )
            smoothed_keypoints = self._smoother.smooth(track_id, keypoints)
            is_ready, sequence = self._window_buffer.update(
                track_id,
                smoothed_keypoints,
                timestamp,
            )

            if is_ready and sequence is not None:
                features = self._feature_extractor.extract_sequence_features(
                    sequence,
                    image_size=(frame.shape[1], frame.shape[0]),
                    fps=fps,
                )
                action, confidence = self._get_classifier().predict(features)
                self._last_actions[track_id] = {
                    "action": action,
                    "confidence": float(confidence),
                }
            else:
                last_action = self._last_actions.get(track_id)
                action = last_action["action"] if last_action else "collecting/采集中"
                confidence = float(last_action["confidence"]) if last_action else 0.0

            frame_actions.append(
                {
                    "timestamp": timestamp,
                    "track_id": track_id,
                    "action": action,
                    "confidence": float(confidence),
                    "is_start": True,
                }
            )

        primary_action = frame_actions[0]["action"]
        primary_confidence = frame_actions[0]["confidence"]

        return {
            "action": primary_action,
            "confidence": primary_confidence,
            "detections": detections,
            "actions": frame_actions,
        }

    def _get_classifier(self) -> ActionClassifier:
        """Lazily create the shared action classifier for video processing."""
        if self._classifier is None:
            self._classifier = create_classifier("rule")
        return self._classifier

    def _reset_action_state(self):
        """Reset temporal action buffers for a new video processing job."""
        self._window_buffer.clear()
        self._smoother = KeypointSmoother()
        self._last_actions.clear()

    def _get_detector(self) -> PoseDetector:
        """Lazily load the shared YOLO Pose detector for video processing."""
        if self._detector is not None:
            return self._detector

        with self._detector_lock:
            if self._detector is not None:
                return self._detector

            config = get_config()
            config.pose.model_path = str(Path(__file__).resolve().parents[1] / "yolo11n-pose.pt")
            self._detector = PoseDetector(config.pose)
            return self._detector

    def _pose_to_detection(self, pose: PoseResult, track_id: int) -> Dict:
        """Convert a PoseResult to API/export friendly dictionaries."""
        return {
            "track_id": track_id,
            "bbox": [float(v) for v in pose.bbox],
            "confidence": float(pose.confidence),
            "keypoints": [
                {"x": float(kp.x), "y": float(kp.y), "confidence": float(kp.confidence)}
                for kp in pose.keypoints
            ],
        }

    def cleanup_video(self, video_id: str) -> bool:
        """Remove video and its results."""
        state = self.get_video(video_id)
        if not state:
            return False

        # Cancel if processing
        if state.status == "processing":
            self.cancel_processing(video_id)

        # Delete file
        try:
            if state.filepath.exists():
                state.filepath.unlink()
                logger.info(f"Deleted video file: {state.filepath}")
        except Exception as e:
            logger.error(f"Failed to delete video file: {e}")

        # Remove from memory
        with self._lock:
            if video_id in self.videos:
                del self.videos[video_id]

        return True


# Global video processor instance
video_processor = VideoProcessor()
