"""Pydantic schemas for API data models."""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class KeypointSchema(BaseModel):
    """Single keypoint data."""

    x: float
    y: float
    confidence: float = Field(ge=0, le=1)


class PoseFrame(BaseModel):
    """Pose detection result for a single frame."""

    timestamp: float
    track_id: int
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    keypoints: List[KeypointSchema]  # 17 COCO keypoints

    class Config:
        json_schema_extra = {
            "example": {
                "timestamp": 1234567890.123,
                "track_id": 1,
                "bbox": [100, 50, 300, 400],
                "confidence": 0.95,
                "keypoints": [
                    {"x": 200, "y": 100, "confidence": 0.9},
                ],
            }
        }


class ActionEvent(BaseModel):
    """Action recognition event."""

    timestamp: float
    track_id: int
    action: str
    confidence: float
    previous_action: Optional[str] = None
    is_start: bool = True

    class Config:
        json_schema_extra = {
            "example": {
                "timestamp": 1234567890.123,
                "track_id": 1,
                "action": "squatting",
                "confidence": 0.85,
                "previous_action": "standing/walking",
                "is_start": True,
            }
        }


class SessionStats(BaseModel):
    """Session statistics summary."""

    session_id: str
    start_time: float
    end_time: Optional[float] = None
    total_tracks: int
    total_events: int
    action_durations: Dict[str, float]
    action_repetitions: Dict[str, int]
    track_stats: Dict[str, Dict]

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "session_20240101_120000",
                "start_time": 1234567890.0,
                "end_time": 1234567920.0,
                "total_tracks": 2,
                "total_events": 15,
                "action_durations": {"squatting": 30.5, "standing/walking": 45.2},
                "action_repetitions": {"squatting": 10},
                "track_stats": {},
            }
        }


class WebSocketMessage(BaseModel):
    """WebSocket message format."""

    type: str  # "pose", "action", "stats", "error"
    data: Dict
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())


class SessionCreate(BaseModel):
    """Request to create a new session."""

    source: str = "camera"  # "camera", "file", "rtsp"
    source_path: Optional[str] = None
    config: Optional[Dict] = None


class SessionResponse(BaseModel):
    """Response for session creation."""

    session_id: str
    status: str
    message: str


class ReportRequest(BaseModel):
    """Request for report export."""

    session_id: str
    format: str = "json"  # "json", "csv", "html", "pdf"


class ReportResponse(BaseModel):
    """Response for report download."""

    download_url: str
    format: str
    size_bytes: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str
    uptime_seconds: float
    active_sessions: int
    gpu_available: bool


# Video Upload Schemas

class VideoUploadResponse(BaseModel):
    """Response for video upload."""

    video_id: str
    filename: str
    status: str = "uploaded"
    message: str = ""
    file_size_bytes: int


class VideoProcessingStatus(BaseModel):
    """Video processing status."""

    video_id: str
    status: str  # "pending", "processing", "completed", "error", "cancelled"
    total_frames: int = 0
    processed_frames: int = 0
    percentage_complete: float = 0.0
    current_action: Optional[str] = None
    error_message: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    @model_validator(mode="after")
    def derive_percentage_complete(self):
        """Derive progress percentage when callers only provide frame counts."""
        if self.total_frames > 0 and self.processed_frames > 0 and self.percentage_complete == 0.0:
            self.percentage_complete = min(
                100.0,
                (self.processed_frames / self.total_frames) * 100,
            )
        return self


class FrameDetectionResult(BaseModel):
    """Detection result for a single frame."""

    frame_number: int
    timestamp: float
    detections: List[PoseFrame]
    actions: List[ActionEvent]


class VideoDetectionResults(BaseModel):
    """Complete detection results for a video."""

    video_id: str
    filename: str
    total_frames: int
    fps: float
    duration_seconds: float
    processing_time_seconds: float
    action_counts: Dict[str, int]
    action_durations: Dict[str, float]
    frames: List[FrameDetectionResult]


class VideoExportRequest(BaseModel):
    """Request for video results export."""

    video_id: str
    format: str = "json"  # "json", "csv"


class VideoExportResponse(BaseModel):
    """Response for video results export."""

    video_id: str
    download_url: str
    format: str
    size_bytes: int
