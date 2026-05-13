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

from config import get_config
from logging_config import get_logger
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

            while not state.cancel_flag:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame with the real YOLO Pose detector.
                result = self._process_frame(frame, frame_idx)
                timestamp = frame_idx / state.fps

                # Update state
                state.processed_frames = frame_idx + 1
                state.current_action = result.get("action", "unknown")

                # Track action counts
                action = result.get("action", "unknown")
                action_counts[action] = action_counts.get(action, 0) + 1

                # Store frame result
                state.frames_results.append(
                    {
                        "frame_number": frame_idx,
                        "timestamp": timestamp,
                        "detections": result.get("detections", []),
                        "actions": [
                            {
                                "timestamp": timestamp,
                                "track_id": det.get("track_id", 0),
                                "action": action,
                                "confidence": result.get("confidence", 0.0),
                                "is_start": True,
                            }
                            for det in result.get("detections", [])
                        ],
                    }
                )

                frame_idx += 1

            cap.release()

            if state.cancel_flag:
                state.status = "cancelled"
            else:
                state.status = "completed"
                state.action_counts = action_counts
                state.completed_at = time.time()
                logger.info(
                    f"Completed processing video {video_id}: {frame_idx} frames"
                )

        except Exception as e:
            state.status = "error"
            state.error_message = str(e)
            logger.error(f"Error processing video {video_id}: {e}")

    def _process_frame(self, frame: np.ndarray, frame_idx: int) -> Dict:
        """Process a single frame for pose detection.

        Action classification is intentionally conservative until a trained
        temporal classifier is wired in; this method only reports pose status.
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
            }

        confidence = float(np.mean([pose.confidence for pose in pose_results]))

        return {
            "action": "pose_detected/采集中",
            "confidence": confidence,
            "detections": detections,
        }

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
