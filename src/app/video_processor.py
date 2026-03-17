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

from logging_config import get_logger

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

                # Process frame (mock detection for now)
                result = self._process_frame(frame, frame_idx)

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
                        "timestamp": frame_idx / state.fps,
                        "detections": result.get("detections", []),
                        "actions": [{"action": action, "confidence": result.get("confidence", 0.85)}],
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

        This is a mock implementation. In production, this would use
        the actual pose detector and action classifier.
        """
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2

        # Generate mock keypoints (17 COCO keypoints)
        keypoints = self._generate_mock_keypoints(frame.shape, frame_idx)

        # Mock action classification
        actions = [
            "standing/walking",
            "running",
            "jumping",
            "squatting",
            "lunging",
            "push-ups",
            "sit-ups",
            "arm_swinging",
        ]
        action_idx = (frame_idx // 60) % len(actions)
        action = actions[action_idx]
        confidence = 0.75 + 0.2 * np.random.random()

        return {
            "action": action,
            "confidence": confidence,
            "detections": [
                {
                    "track_id": 1,
                    "bbox": [
                        float(keypoints[:, 0].min() - 20),
                        float(keypoints[:, 1].min() - 20),
                        float(keypoints[:, 0].max() + 20),
                        float(keypoints[:, 1].max() + 20),
                    ],
                    "confidence": confidence,
                    "keypoints": [
                        {"x": float(kp[0]), "y": float(kp[1]), "confidence": float(kp[2])}
                        for kp in keypoints
                    ],
                }
            ],
        }

    def _generate_mock_keypoints(
        self, frame_shape: tuple, frame_idx: int
    ) -> np.ndarray:
        """Generate mock keypoints for demo."""
        h, w = frame_shape[:2]
        center_x, center_y = w // 2, h // 2

        breath_offset = 3 * np.sin(frame_idx * 0.05)
        arm_offset = 5 * np.sin(frame_idx * 0.08)

        keypoints = [
            [center_x, int(h * 0.15) + breath_offset, 0.9],
            [center_x - 15, int(h * 0.12), 0.85],
            [center_x + 15, int(h * 0.12), 0.85],
            [center_x - 25, int(h * 0.15), 0.7],
            [center_x + 25, int(h * 0.15), 0.7],
            [center_x - 50, int(h * 0.3) + breath_offset, 0.9],
            [center_x + 50, int(h * 0.3) + breath_offset, 0.9],
            [center_x - 70, int(h * 0.45) + arm_offset, 0.85],
            [center_x + 70, int(h * 0.45) - arm_offset, 0.85],
            [center_x - 80, int(h * 0.55) + arm_offset * 1.5, 0.8],
            [center_x + 80, int(h * 0.55) - arm_offset * 1.5, 0.8],
            [center_x - 30, int(h * 0.55) + breath_offset, 0.9],
            [center_x + 30, int(h * 0.55) + breath_offset, 0.9],
            [center_x - 35, int(h * 0.75), 0.85],
            [center_x + 35, int(h * 0.75), 0.85],
            [center_x - 35, int(h * 0.95), 0.8],
            [center_x + 35, int(h * 0.95), 0.8],
        ]

        return np.array(keypoints)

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