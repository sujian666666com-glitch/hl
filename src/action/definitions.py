"""Action definitions and time window configurations."""

from dataclasses import dataclass
from typing import Dict, List

from config import ActionConfig, get_config


@dataclass
class ActionDefinition:
    """Definition of an action category."""

    name: str
    display_name: str
    window_size: int  # Number of frames
    key_features: List[str]
    color: str  # Hex color for visualization


# Default action definitions
ACTION_DEFINITIONS: Dict[str, ActionDefinition] = {
    "standing/walking": ActionDefinition(
        name="standing/walking",
        display_name="站立/行走",
        window_size=32,
        key_features=["low_frequency", "stability"],
        color="#4CAF50",  # Green
    ),
    "running": ActionDefinition(
        name="running",
        display_name="跑步",
        window_size=48,
        key_features=["periodicity", "ankle_velocity"],
        color="#F44336",  # Red
    ),
    "jumping": ActionDefinition(
        name="jumping",
        display_name="跳跃",
        window_size=24,
        key_features=["airborne_phase", "vertical_velocity"],
        color="#FF9800",  # Orange
    ),
    "squatting": ActionDefinition(
        name="squatting",
        display_name="深蹲",
        window_size=64,
        key_features=["knee_angle_cycle", "hip_angle"],
        color="#2196F3",  # Blue
    ),
    "lunging": ActionDefinition(
        name="lunging",
        display_name="弓步",
        window_size=48,
        key_features=["leg_asymmetry", "hip_knee_angle"],
        color="#9C27B0",  # Purple
    ),
    "push-ups": ActionDefinition(
        name="push-ups",
        display_name="俯卧撑",
        window_size=64,
        key_features=["elbow_angle_cycle", "torso_height"],
        color="#00BCD4",  # Cyan
    ),
    "sit-ups": ActionDefinition(
        name="sit-ups",
        display_name="仰卧起坐",
        window_size=64,
        key_features=["torso_curl", "shoulder_hip_displacement"],
        color="#FF5722",  # Deep Orange
    ),
    "arm_swinging": ActionDefinition(
        name="arm_swinging",
        display_name="挥臂",
        window_size=32,
        key_features=["wrist_shoulder_velocity", "angular_speed"],
        color="#795548",  # Brown
    ),
}


# COCO-17 keypoint indices
KEYPOINT_INDICES = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}

# Joint pairs for angle calculation
JOINT_PAIRS = {
    "left_elbow": (KEYPOINT_INDICES["left_shoulder"], KEYPOINT_INDICES["left_elbow"], KEYPOINT_INDICES["left_wrist"]),
    "right_elbow": (KEYPOINT_INDICES["right_shoulder"], KEYPOINT_INDICES["right_elbow"], KEYPOINT_INDICES["right_wrist"]),
    "left_knee": (KEYPOINT_INDICES["left_hip"], KEYPOINT_INDICES["left_knee"], KEYPOINT_INDICES["left_ankle"]),
    "right_knee": (KEYPOINT_INDICES["right_hip"], KEYPOINT_INDICES["right_knee"], KEYPOINT_INDICES["right_ankle"]),
    "left_hip": (KEYPOINT_INDICES["left_shoulder"], KEYPOINT_INDICES["left_hip"], KEYPOINT_INDICES["left_knee"]),
    "right_hip": (KEYPOINT_INDICES["right_shoulder"], KEYPOINT_INDICES["right_hip"], KEYPOINT_INDICES["right_knee"]),
    "left_shoulder": (KEYPOINT_INDICES["left_elbow"], KEYPOINT_INDICES["left_shoulder"], KEYPOINT_INDICES["left_hip"]),
    "right_shoulder": (KEYPOINT_INDICES["right_elbow"], KEYPOINT_INDICES["right_shoulder"], KEYPOINT_INDICES["right_hip"]),
}


def get_action_classes() -> List[str]:
    """Get list of action class names."""
    return list(ACTION_DEFINITIONS.keys())


def get_window_size(action_name: str) -> int:
    """Get window size for an action."""
    if action_name in ACTION_DEFINITIONS:
        return ACTION_DEFINITIONS[action_name].window_size
    return 32  # Default


def get_action_color(action_name: str) -> str:
    """Get color for an action."""
    if action_name in ACTION_DEFINITIONS:
        return ACTION_DEFINITIONS[action_name].color
    return "#808080"  # Gray default