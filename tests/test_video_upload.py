"""Tests for video upload and processing functionality."""

import pytest
from pathlib import Path
import tempfile
import sys

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from app.video_processor import (
    VideoProcessor,
    VideoProcessingState,
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    MAX_FILE_SIZE_BYTES,
)
from action.classifier import ActionClassifier
from vision.pose_infer import Keypoint, PoseResult


class StubActionClassifier(ActionClassifier):
    """Deterministic classifier for video processing tests."""

    def predict(self, features):
        return "squatting", 0.85

    def predict_proba(self, features):
        return {"squatting": 1.0}


class TestVideoProcessor:
    """Tests for VideoProcessor class."""

    @pytest.fixture
    def processor(self):
        """Create a fresh VideoProcessor instance."""
        return VideoProcessor()

    def test_allowed_extensions(self):
        """Test that allowed extensions are defined correctly."""
        assert "mp4" in ALLOWED_EXTENSIONS
        assert "avi" in ALLOWED_EXTENSIONS
        assert "mov" in ALLOWED_EXTENSIONS
        assert "mkv" in ALLOWED_EXTENSIONS
        assert "webm" in ALLOWED_EXTENSIONS
        assert "pdf" not in ALLOWED_EXTENSIONS
        assert "doc" not in ALLOWED_EXTENSIONS

    def test_max_file_size(self):
        """Test that max file size is 500MB."""
        assert MAX_FILE_SIZE_MB == 500
        assert MAX_FILE_SIZE_BYTES == 500 * 1024 * 1024

    def test_validate_file_valid(self, processor):
        """Test validation of valid files."""
        is_valid, error = processor.validate_file("test.mp4", 1024)
        assert is_valid is True
        assert error == ""

    def test_validate_file_invalid_extension(self, processor):
        """Test validation rejects invalid file extensions."""
        is_valid, error = processor.validate_file("test.pdf", 1024)
        assert is_valid is False
        assert "Unsupported format" in error

    def test_validate_file_no_extension(self, processor):
        """Test validation rejects files without extension."""
        is_valid, error = processor.validate_file("testfile", 1024)
        assert is_valid is False
        assert "Unsupported format" in error

    def test_validate_file_too_large(self, processor):
        """Test validation rejects files over size limit."""
        large_size = MAX_FILE_SIZE_BYTES + 1
        is_valid, error = processor.validate_file("test.mp4", large_size)
        assert is_valid is False
        assert "too large" in error

    def test_validate_file_exact_size_limit(self, processor):
        """Test validation accepts files at exactly size limit."""
        exact_size = MAX_FILE_SIZE_BYTES
        is_valid, error = processor.validate_file("test.mp4", exact_size)
        assert is_valid is True
        assert error == ""

    def test_create_video_id(self, processor):
        """Test video ID generation."""
        id1 = processor.create_video_id()
        id2 = processor.create_video_id()

        assert id1.startswith("video_")
        assert id2.startswith("video_")
        assert id1 != id2  # Should be unique

    def test_register_video(self, processor):
        """Test video registration."""
        video_id = "test_video_123"
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            filepath = Path(f.name)

        try:
            state = processor.register_video(video_id, "test.mp4", filepath)

            assert state.video_id == video_id
            assert state.filename == "test.mp4"
            assert state.filepath == filepath
            assert state.status == "pending"

            # Check it's stored in processor
            retrieved = processor.get_video(video_id)
            assert retrieved is state
        finally:
            filepath.unlink(missing_ok=True)

    def test_get_video_not_found(self, processor):
        """Test getting non-existent video."""
        state = processor.get_video("nonexistent")
        assert state is None

    def test_cancel_processing_not_running(self, processor):
        """Test cancelling non-processing video."""
        video_id = "test_video_123"
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            filepath = Path(f.name)

        try:
            processor.register_video(video_id, "test.mp4", filepath)
            result = processor.cancel_processing(video_id)
            assert result is False  # Cannot cancel non-processing video
        finally:
            filepath.unlink(missing_ok=True)

    def test_cleanup_video(self, processor):
        """Test video cleanup."""
        video_id = "test_video_cleanup"
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            filepath = Path(f.name)

        try:
            processor.register_video(video_id, "test.mp4", filepath)
            result = processor.cleanup_video(video_id)

            assert result is True
            assert processor.get_video(video_id) is None
            assert not filepath.exists()
        finally:
            filepath.unlink(missing_ok=True)

    def test_process_frame_uses_real_pose_detector_result(self, processor):
        """Test frame processing returns detector output instead of mock keypoints."""

        class StubDetector:
            def infer(self, frame):
                return [
                    PoseResult(
                        bbox=[10, 20, 110, 220],
                        confidence=0.9,
                        keypoints=[
                            Keypoint(x=float(i), y=float(i + 1), confidence=0.8)
                            for i in range(17)
                        ],
                    )
                ]

        processor._detector = StubDetector()
        result = processor._process_frame(np.zeros((240, 320, 3), dtype=np.uint8), 0)

        assert result["action"] == "collecting/采集中"
        assert result["confidence"] == pytest.approx(0.0)
        assert len(result["detections"]) == 1
        detection = result["detections"][0]
        assert detection["track_id"] == 1
        assert detection["timestamp"] == 0.0
        assert detection["bbox"] == [10.0, 20.0, 110.0, 220.0]
        assert len(detection["keypoints"]) == 17
        assert detection["keypoints"][0] == {"x": 0.0, "y": 1.0, "confidence": 0.8}
        assert result["actions"] == [
            {
                "timestamp": 0.0,
                "track_id": 1,
                "action": "collecting/采集中",
                "confidence": 0.0,
                "is_start": True,
            }
        ]

    def test_process_frame_outputs_action_after_window_ready(self, processor):
        """Test video processing emits a configured action after enough frames."""

        class StubDetector:
            def infer(self, frame):
                return [
                    PoseResult(
                        bbox=[10, 20, 110, 220],
                        confidence=0.9,
                        keypoints=[
                            Keypoint(x=float(i), y=float(i + 1), confidence=0.8)
                            for i in range(17)
                        ],
                    )
                ]

        processor._detector = StubDetector()
        processor._classifier = StubActionClassifier()

        result = {}
        for frame_idx in range(32):
            result = processor._process_frame(
                np.zeros((240, 320, 3), dtype=np.uint8),
                frame_idx,
                fps=16.0,
            )

        assert result["action"] == "squatting"
        assert result["confidence"] == pytest.approx(0.85)
        assert result["actions"][0]["action"] == "squatting"
        assert result["actions"][0]["confidence"] == pytest.approx(0.85)

    def test_process_frame_returns_empty_detection_when_no_person(self, processor):
        """Test no-person frames do not produce a fake centered skeleton."""

        class StubDetector:
            def infer(self, frame):
                return []

        processor._detector = StubDetector()
        result = processor._process_frame(np.zeros((240, 320, 3), dtype=np.uint8), 0)

        assert result == {
            "action": "none",
            "confidence": 0.0,
            "detections": [],
            "actions": [],
        }


class TestVideoProcessingState:
    """Tests for VideoProcessingState dataclass."""

    def test_default_values(self):
        """Test default state values."""
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            state = VideoProcessingState(
                video_id="test",
                filename="test.mp4",
                filepath=Path(f.name),
            )

        assert state.status == "pending"
        assert state.total_frames == 0
        assert state.processed_frames == 0
        assert state.current_action is None
        assert state.error_message is None
        assert state.cancel_flag is False

    def test_percentage_complete_zero(self):
        """Test percentage when no frames processed."""
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            state = VideoProcessingState(
                video_id="test",
                filename="test.mp4",
                filepath=Path(f.name),
                total_frames=100,
                processed_frames=0,
            )

        assert state.percentage_complete == 0.0

    def test_percentage_complete_partial(self):
        """Test percentage with partial progress."""
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            state = VideoProcessingState(
                video_id="test",
                filename="test.mp4",
                filepath=Path(f.name),
                total_frames=100,
                processed_frames=50,
            )

        assert state.percentage_complete == 50.0

    def test_percentage_complete_full(self):
        """Test percentage when complete."""
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            state = VideoProcessingState(
                video_id="test",
                filename="test.mp4",
                filepath=Path(f.name),
                total_frames=100,
                processed_frames=100,
            )

        assert state.percentage_complete == 100.0


class TestVideoUploadSchemas:
    """Tests for video upload Pydantic schemas."""

    def test_video_upload_response(self):
        """Test VideoUploadResponse schema."""
        from app.schemas import VideoUploadResponse

        response = VideoUploadResponse(
            video_id="video_123",
            filename="test.mp4",
            file_size_bytes=1024,
        )

        assert response.video_id == "video_123"
        assert response.status == "uploaded"
        assert response.message == ""
        assert response.file_size_bytes == 1024

    def test_video_processing_status(self):
        """Test VideoProcessingStatus schema."""
        from app.schemas import VideoProcessingStatus

        status = VideoProcessingStatus(
            video_id="video_123",
            status="processing",
            total_frames=100,
            processed_frames=50,
        )

        assert status.video_id == "video_123"
        assert status.status == "processing"
        assert status.total_frames == 100
        assert status.processed_frames == 50
        assert status.percentage_complete == 50.0
        assert status.current_action is None
        assert status.error_message is None

    def test_video_detection_results(self):
        """Test VideoDetectionResults schema."""
        from app.schemas import VideoDetectionResults, FrameDetectionResult

        results = VideoDetectionResults(
            video_id="video_123",
            filename="test.mp4",
            total_frames=100,
            fps=30.0,
            duration_seconds=3.33,
            processing_time_seconds=1.5,
            action_counts={"standing": 50, "squatting": 50},
            action_durations={"standing": 1.66, "squatting": 1.67},
            frames=[],
        )

        assert results.video_id == "video_123"
        assert results.total_frames == 100
        assert results.fps == 30.0
        assert results.action_counts == {"standing": 50, "squatting": 50}
