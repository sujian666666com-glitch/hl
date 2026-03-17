"""Statistics aggregation for action recognition."""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from action.definitions import get_action_classes
from logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ActionEvent:
    """Represents an action state change event."""

    timestamp: float
    track_id: int
    action: str
    confidence: float
    is_start: bool  # True if action started, False if ended
    previous_action: Optional[str] = None


@dataclass
class TrackStats:
    """Statistics for a single tracked person."""

    track_id: int
    first_seen: float
    last_seen: float

    # Duration per action (seconds)
    action_durations: Dict[str, float] = field(default_factory=lambda: defaultdict(float))

    # Repetition counts for periodic actions
    repetition_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    # Action sequence (for timeline)
    action_sequence: List[Tuple[float, str]] = field(default_factory=list)

    # Current state
    current_action: str = "unknown"
    action_start_time: float = 0.0

    @property
    def total_duration(self) -> float:
        """Total track duration in seconds."""
        return self.last_seen - self.first_seen

    def get_action_percentages(self) -> Dict[str, float]:
        """Get percentage of time spent in each action."""
        total = sum(self.action_durations.values())
        if total == 0:
            return {}
        return {k: v / total * 100 for k, v in self.action_durations.items()}


class StatisticsAggregator:
    """
    Aggregates statistics for action recognition results.

    Tracks:
    - Duration per action
    - Repetition counts
    - Action transitions
    - Quality metrics
    """

    def __init__(self, fps: float = 15.0):
        """
        Initialize statistics aggregator.

        Args:
            fps: Video frames per second
        """
        self.fps = fps
        self.track_stats: Dict[int, TrackStats] = {}
        self.events: List[ActionEvent] = []
        self.start_time: Optional[float] = None

        # Periodic actions that can be counted
        self.countable_actions = {"squatting", "push-ups", "sit-ups", "lunging", "jumping"}

        # State for repetition counting
        self.repetition_state: Dict[int, Dict[str, str]] = {}  # track_id -> action -> state

    def start_session(self, timestamp: Optional[float] = None):
        """Start a new session."""
        self.start_time = timestamp or datetime.now().timestamp()
        self.track_stats.clear()
        self.events.clear()
        self.repetition_state.clear()
        logger.info(f"Started statistics session at {self.start_time}")

    def update(
        self,
        track_id: int,
        action: str,
        confidence: float,
        timestamp: float,
        joint_angles: Optional[Dict[str, float]] = None,
    ):
        """
        Update statistics with new action result.

        Args:
            track_id: Person track ID
            action: Detected action name
            confidence: Detection confidence
            timestamp: Frame timestamp
            joint_angles: Optional joint angles for repetition counting
        """
        # Initialize track stats if needed
        if track_id not in self.track_stats:
            self.track_stats[track_id] = TrackStats(
                track_id=track_id,
                first_seen=timestamp,
                last_seen=timestamp,
            )

        stats = self.track_stats[track_id]
        stats.last_seen = timestamp

        # Handle action change
        previous_action = stats.current_action
        if action != previous_action:
            # Record previous action duration
            if previous_action != "unknown":
                duration = timestamp - stats.action_start_time
                stats.action_durations[previous_action] += duration

                # Create end event
                self.events.append(ActionEvent(
                    timestamp=timestamp,
                    track_id=track_id,
                    action=previous_action,
                    confidence=confidence,
                    is_start=False,
                    previous_action=None,
                ))

            # Start new action
            stats.current_action = action
            stats.action_start_time = timestamp
            stats.action_sequence.append((timestamp, action))

            # Create start event
            self.events.append(ActionEvent(
                timestamp=timestamp,
                track_id=track_id,
                action=action,
                confidence=confidence,
                is_start=True,
                previous_action=previous_action,
            ))

            logger.debug(f"Track {track_id}: Action changed {previous_action} -> {action}")

        # Update repetition count if applicable
        if joint_angles and action in self.countable_actions:
            self._update_repetition(track_id, action, joint_angles)

    def _update_repetition(
        self,
        track_id: int,
        action: str,
        joint_angles: Dict[str, float],
    ):
        """Update repetition count based on joint angles."""
        # Initialize state if needed
        if track_id not in self.repetition_state:
            self.repetition_state[track_id] = {}
        if action not in self.repetition_state[track_id]:
            self.repetition_state[track_id][action] = "up"

        state = self.repetition_state[track_id][action]

        # Define angle thresholds for each action
        if action == "squatting":
            # Use knee angle
            knee_angle = (joint_angles.get("left_knee", 180) + joint_angles.get("right_knee", 180)) / 2
            if state == "up" and knee_angle < 100:
                self.repetition_state[track_id][action] = "down"
            elif state == "down" and knee_angle > 150:
                self.repetition_state[track_id][action] = "up"
                self.track_stats[track_id].repetition_counts[action] += 1

        elif action == "push-ups":
            elbow_angle = (joint_angles.get("left_elbow", 180) + joint_angles.get("right_elbow", 180)) / 2
            if state == "up" and elbow_angle < 100:
                self.repetition_state[track_id][action] = "down"
            elif state == "down" and elbow_angle > 150:
                self.repetition_state[track_id][action] = "up"
                self.track_stats[track_id].repetition_counts[action] += 1

        elif action == "sit-ups":
            hip_angle = (joint_angles.get("left_hip", 180) + joint_angles.get("right_hip", 180)) / 2
            if state == "up" and hip_angle < 100:
                self.repetition_state[track_id][action] = "down"
            elif state == "down" and hip_angle > 150:
                self.repetition_state[track_id][action] = "up"
                self.track_stats[track_id].repetition_counts[action] += 1

    def end_session(self, timestamp: Optional[float] = None):
        """End the current session."""
        timestamp = timestamp or datetime.now().timestamp()

        # Finalize durations for all tracks
        for stats in self.track_stats.values():
            if stats.current_action != "unknown":
                duration = timestamp - stats.action_start_time
                stats.action_durations[stats.current_action] += duration

        logger.info(f"Ended statistics session at {timestamp}")

    def get_track_stats(self, track_id: int) -> Optional[TrackStats]:
        """Get statistics for a specific track."""
        return self.track_stats.get(track_id)

    def get_all_stats(self) -> Dict[int, TrackStats]:
        """Get all track statistics."""
        return self.track_stats.copy()

    def get_global_stats(self) -> Dict:
        """
        Get global statistics across all tracks.

        Returns:
            Dict with total_duration, action_totals, total_repetitions
        """
        global_durations = defaultdict(float)
        global_repetitions = defaultdict(int)

        for stats in self.track_stats.values():
            for action, duration in stats.action_durations.items():
                global_durations[action] += duration
            for action, count in stats.repetition_counts.items():
                global_repetitions[action] += count

        return {
            "total_tracks": len(self.track_stats),
            "total_events": len(self.events),
            "action_durations": dict(global_durations),
            "action_repetitions": dict(global_repetitions),
        }

    def get_action_timeline(self, track_id: int) -> List[Dict]:
        """Get action timeline for a track."""
        stats = self.track_stats.get(track_id)
        if not stats:
            return []

        timeline = []
        for timestamp, action in stats.action_sequence:
            timeline.append({
                "timestamp": timestamp,
                "action": action,
            })

        return timeline

    def export_events(self) -> List[Dict]:
        """Export all events as list of dicts."""
        return [
            {
                "timestamp": e.timestamp,
                "track_id": e.track_id,
                "action": e.action,
                "confidence": e.confidence,
                "is_start": e.is_start,
                "previous_action": e.previous_action,
            }
            for e in self.events
        ]