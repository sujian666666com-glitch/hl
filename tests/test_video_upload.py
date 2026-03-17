"""Tests for video upload and processing functionality."""

import pytest
from pathlib import Path
import tempfile
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from app.video_processor import (
    VideoProcessor,
    VideoProcessingState,
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_MB,
    MAX_FILE_SIZE_BYTES,
)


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