"""Sliding window buffer for keypoint sequences."""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from action.definitions import get_window_size
from logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class WindowState:
    """State of a sliding window for one person."""

    track_id: int
    window_size: int
    buffer: deque = field(default_factory=deque)
    timestamps: deque = field(default_factory=deque)

    def __post_init__(self):
        self.buffer = deque(maxlen=self.window_size)
        self.timestamps = deque(maxlen=self.window_size)

    @property
    def is_ready(self) -> bool:
        """Check if window has enough frames."""
        return len(self.buffer) >= self.window_size

    @property
    def current_size(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)

    def append(self, keypoints: np.ndarray, timestamp: float):
        """Add keypoints to buffer."""
        self.buffer.append(keypoints.copy())
        self.timestamps.append(timestamp)

    def get_sequence(self) -> np.ndarray:
        """Get keypoint sequence from buffer."""
        if not self.buffer:
            return np.array([])
        return np.array(list(self.buffer))

    def get_recent_sequence(self, n: Optional[int] = None) -> np.ndarray:
        """Get most recent n frames."""
        if n is None or n > len(self.buffer):
            return self.get_sequence()
        return np.array(list(self.buffer)[-n:])


class SlidingWindowBuffer:
    """
    Sliding window buffer for keypoint sequences per tracked person.

    Maintains separate buffers for each person ID with configurable window sizes.
    """

    def __init__(
        self,
        default_window_size: int = 32,
        action_window_sizes: Optional[Dict[str, int]] = None,
    ):
        """
        Initialize sliding window buffer.

        Args:
            default_window_size: Default window size in frames
            action_window_sizes: Window sizes per action type
        """
        self.default_window_size = default_window_size
        self.action_window_sizes = action_window_sizes or {}
        self.windows: Dict[int, WindowState] = {}

    def update(
        self,
        track_id: int,
        keypoints: np.ndarray,
        timestamp: float,
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Update buffer for a tracked person.

        Args:
            track_id: Person track ID
            keypoints: Keypoints array [17, 3]
            timestamp: Frame timestamp

        Returns:
            Tuple of (is_ready, sequence)
        """
        # Create window if not exists
        if track_id not in self.windows:
            self.windows[track_id] = WindowState(
                track_id=track_id,
                window_size=self.default_window_size,
            )

        # Add to buffer
        window = self.windows[track_id]
        window.append(keypoints, timestamp)

        # Return sequence if ready
        if window.is_ready:
            return True, window.get_sequence()
        return False, None

    def is_ready(self, track_id: int) -> bool:
        """Check if window is ready for a track."""
        if track_id not in self.windows:
            return False
        return self.windows[track_id].is_ready

    def get_sequence(self, track_id: int) -> Optional[np.ndarray]:
        """Get current sequence for a track."""
        if track_id not in self.windows:
            return None
        return self.windows[track_id].get_sequence()

    def get_window_state(self, track_id: int) -> Optional[WindowState]:
        """Get window state for a track."""
        return self.windows.get(track_id)

    def remove_track(self, track_id: int):
        """Remove buffer for a track (when person leaves)."""
        if track_id in self.windows:
            del self.windows[track_id]
            logger.debug(f"Removed window for track {track_id}")

    def clear(self):
        """Clear all buffers."""
        self.windows.clear()

    def get_active_track_ids(self) -> List[int]:
        """Get list of active track IDs."""
        return list(self.windows.keys())

    def get_fill_status(self) -> Dict[int, Tuple[int, int]]:
        """Get fill status for all windows.

        Returns:
            Dict of track_id -> (current_size, target_size)
        """
        return {
            tid: (window.current_size, window.window_size)
            for tid, window in self.windows.items()
        }

    def set_window_size(self, track_id: int, window_size: int):
        """Set window size for a specific track."""
        if track_id in self.windows:
            old_buffer = list(self.windows[track_id].buffer)
            old_timestamps = list(self.windows[track_id].timestamps)

            self.windows[track_id] = WindowState(
                track_id=track_id,
                window_size=window_size,
            )

            # Re-add old data
            for kp, ts in zip(old_buffer, old_timestamps):
                self.windows[track_id].append(kp, ts)


class MultiWindowBuffer:
    """
    Multiple sliding windows with different sizes per action type.

    Useful when different actions require different window sizes.
    """

    def __init__(self, action_window_sizes: Dict[str, int]):
        """
        Initialize multi-window buffer.

        Args:
            action_window_sizes: Dict mapping action name to window size
        """
        self.action_window_sizes = action_window_sizes
        self.buffers: Dict[str, SlidingWindowBuffer] = {}

        for action_name, window_size in action_window_sizes.items():
            self.buffers[action_name] = SlidingWindowBuffer(
                default_window_size=window_size,
            )

    def update(
        self,
        track_id: int,
        keypoints: np.ndarray,
        timestamp: float,
    ) -> Dict[str, Tuple[bool, Optional[np.ndarray]]]:
        """
        Update all windows for a track.

        Returns:
            Dict of action_name -> (is_ready, sequence)
        """
        results = {}
        for action_name, buffer in self.buffers.items():
            is_ready, sequence = buffer.update(track_id, keypoints, timestamp)
            results[action_name] = (is_ready, sequence)
        return results

    def remove_track(self, track_id: int):
        """Remove track from all windows."""
        for buffer in self.buffers.values():
            buffer.remove_track(track_id)

    def clear(self):
        """Clear all buffers."""
        for buffer in self.buffers.values():
            buffer.clear()