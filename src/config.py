"""Application configuration management using Pydantic settings."""

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field


class PoseModelConfig(BaseModel):
    """Configuration for pose detection model."""

    model_path: str = Field(default="yolo11n-pose.pt", description="Path to model file (.pt, .onnx, .engine)")
    input_size: int = Field(default=640, description="Input image size (width=height)")
    confidence_threshold: float = Field(default=0.5, description="Detection confidence threshold")
    iou_threshold: float = Field(default=0.7, description="NMS IoU threshold")
    device: Literal["cpu", "cuda", "auto"] = Field(default="auto", description="Inference device")


class TrackingConfig(BaseModel):
    """Configuration for multi-person tracking."""

    max_age: int = Field(default=30, description="Maximum frames to keep track without detection")
    min_hits: int = Field(default=3, description="Minimum hits before track is confirmed")
    iou_threshold: float = Field(default=0.3, description="IoU threshold for track association")


class ActionConfig(BaseModel):
    """Configuration for action recognition."""

    # Action categories
    action_classes: list[str] = Field(
        default=[
            "standing/walking",
            "running",
            "jumping",
            "squatting",
            "lunging",
            "push-ups",
            "sit-ups",
            "arm_swinging",
        ],
        description="List of action categories",
    )

    # Time windows (in frames at 15 FPS)
    default_window_size: int = Field(default=32, description="Default sliding window size")
    window_sizes: dict[str, int] = Field(
        default={
            "standing/walking": 32,
            "running": 48,
            "jumping": 24,
            "squatting": 64,
            "lunging": 48,
            "push-ups": 64,
            "sit-ups": 64,
            "arm_swinging": 32,
        },
        description="Window size per action type",
    )

    # Confidence thresholds
    classification_threshold: float = Field(default=0.6, description="Minimum confidence for action classification")


class FeatureConfig(BaseModel):
    """Configuration for feature extraction."""

    # Keypoint indices (COCO-17)
    keypoint_names: list[str] = Field(
        default=[
            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle",
        ],
        description="COCO-17 keypoint names",
    )
    confidence_threshold: float = Field(default=0.3, description="Minimum keypoint confidence to use")


class AnalyticsConfig(BaseModel):
    """Configuration for analytics and statistics."""

    export_dir: Path = Field(default=Path("exports"), description="Directory for exported reports")
    session_timeout: int = Field(default=300, description="Session timeout in seconds")


class ServerConfig(BaseModel):
    """Configuration for FastAPI server."""

    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    websocket_path: str = Field(default="/ws", description="WebSocket endpoint path")


class AppConfig(BaseModel):
    """Main application configuration."""

    pose: PoseModelConfig = Field(default_factory=PoseModelConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    feature: FeatureConfig = Field(default_factory=FeatureConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    # Global settings
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    target_fps: int = Field(default=15, description="Target frames per second")


# Global config instance
_config: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Get application configuration singleton."""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config


def reload_config(config: Optional[AppConfig] = None) -> AppConfig:
    """Reload configuration from file or create new instance."""
    global _config
    if config is not None:
        _config = config
    else:
        _config = AppConfig()
    return _config