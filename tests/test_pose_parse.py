"""Tests for pose detection module."""

import numpy as np
import pytest

from vision.pose_infer import Keypoint, PoseDetector, PoseResult


class TestKeypoint:
    """Tests for Keypoint dataclass."""

    def test_keypoint_creation(self):
        """Test keypoint can be created with valid values."""
        kp = Keypoint(x=100.0, y=200.0, confidence=0.9)
        assert kp.x == 100.0
        assert kp.y == 200.0
        assert kp.confidence == 0.9

    def test_keypoint_is_valid(self):
        """Test is_valid property."""
        valid_kp = Keypoint(x=100.0, y=200.0, confidence=0.9)
        assert valid_kp.is_valid is True

        invalid_kp = Keypoint(x=-1.0, y=200.0, confidence=0.0)
        assert invalid_kp.is_valid is False


class TestPoseResult:
    """Tests for PoseResult dataclass."""

    def test_pose_result_creation(self, sample_keypoints, sample_bbox):
        """Test pose result can be created."""
        keypoints = [Keypoint(x=kp[0], y=kp[1], confidence=kp[2]) for kp in sample_keypoints]
        result = PoseResult(
            bbox=sample_bbox,
            confidence=0.95,
            keypoints=keypoints,
        )
        assert len(result.keypoints) == 17
        assert result.confidence == 0.95

    def test_keypoints_array(self, sample_keypoints, sample_bbox):
        """Test keypoints_array property returns correct shape."""
        keypoints = [Keypoint(x=kp[0], y=kp[1], confidence=kp[2]) for kp in sample_keypoints]
        result = PoseResult(
            bbox=sample_bbox,
            confidence=0.95,
            keypoints=keypoints,
        )
        arr = result.keypoints_array
        assert arr.shape == (17, 3)
        assert np.allclose(arr[:, 0], [kp[0] for kp in sample_keypoints])

    def test_bbox_center(self, sample_keypoints, sample_bbox):
        """Test bbox_center property."""
        keypoints = [Keypoint(x=kp[0], y=kp[1], confidence=kp[2]) for kp in sample_keypoints]
        result = PoseResult(
            bbox=sample_bbox,
            confidence=0.95,
            keypoints=keypoints,
        )
        center = result.bbox_center
        expected_x = (sample_bbox[0] + sample_bbox[2]) / 2
        expected_y = (sample_bbox[1] + sample_bbox[3]) / 2
        assert center[0] == expected_x
        assert center[1] == expected_y

    def test_bbox_area(self, sample_keypoints, sample_bbox):
        """Test bbox_area property."""
        keypoints = [Keypoint(x=kp[0], y=kp[1], confidence=kp[2]) for kp in sample_keypoints]
        result = PoseResult(
            bbox=sample_bbox,
            confidence=0.95,
            keypoints=keypoints,
        )
        area = result.bbox_area
        expected = (sample_bbox[2] - sample_bbox[0]) * (sample_bbox[3] - sample_bbox[1])
        assert area == expected


class TestPoseDetector:
    """Tests for PoseDetector class."""

    def test_detect_format_pytorch(self):
        """Test format detection for .pt files."""
        from config import PoseModelConfig
        config = PoseModelConfig(model_path="yolo11n-pose.pt")
        detector = PoseDetector.__new__(PoseDetector)
        detector.config = config
        assert detector._detect_format() == "pytorch"

    def test_detect_format_onnx(self):
        """Test format detection for .onnx files."""
        from config import PoseModelConfig
        config = PoseModelConfig(model_path="model.onnx")
        detector = PoseDetector.__new__(PoseDetector)
        detector.config = config
        assert detector._detect_format() == "onnx"

    def test_detect_format_tensorrt(self):
        """Test format detection for .engine files."""
        from config import PoseModelConfig
        config = PoseModelConfig(model_path="model.engine")
        detector = PoseDetector.__new__(PoseDetector)
        detector.config = config
        assert detector._detect_format() == "tensorrt"

    def test_preprocess(self):
        """Test image preprocessing."""
        from config import PoseModelConfig
        config = PoseModelConfig(input_size=640)
        detector = PoseDetector.__new__(PoseDetector)
        detector.config = config

        # Create test image
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        tensor, orig_shape, pad_info = detector.preprocess(image)

        assert tensor.shape == (1, 3, 640, 640)
        assert orig_shape == (480, 640)
        assert len(pad_info) == 3

    def test_parse_pytorch_results_uses_xy_and_conf(self):
        """Test Ultralytics xy/conf keypoints are preserved."""

        class FakeTensor:
            def __init__(self, value):
                self.value = np.array(value)

            def __getitem__(self, item):
                return FakeTensor(self.value[item])

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        class FakeBoxes:
            xyxy = FakeTensor([[10, 20, 110, 220]])
            conf = FakeTensor([0.88])

            def __len__(self):
                return 1

        class FakeKeypoints:
            xy = FakeTensor([[[10 + i, 20 + i] for i in range(17)]])
            conf = FakeTensor([[0.1 + i * 0.05 for i in range(17)]])

            def __len__(self):
                return 1

        class FakeResult:
            boxes = FakeBoxes()
            keypoints = FakeKeypoints()

        detector = PoseDetector.__new__(PoseDetector)
        results = detector._parse_pytorch_results(FakeResult(), (480, 640), (1.0, 0, 0))

        assert len(results) == 1
        assert results[0].bbox == [10, 20, 110, 220]
        assert results[0].confidence == pytest.approx(0.88)
        assert results[0].keypoints[0].x == 10
        assert results[0].keypoints[0].y == 20
        assert results[0].keypoints[0].confidence == pytest.approx(0.1)
        assert results[0].keypoints[16].confidence == pytest.approx(0.9)


class TestSkeletonConnections:
    """Tests for skeleton connections."""

    def test_skeleton_connection_count(self):
        """Test number of skeleton connections."""
        from vision.pose_infer import SKELETON_CONNECTIONS
        assert len(SKELETON_CONNECTIONS) == 19  # COCO-17 has 19 skeleton connections

    def test_skeleton_connection_validity(self):
        """Test skeleton connections use valid keypoint indices."""
        from vision.pose_infer import SKELETON_CONNECTIONS
        for i, j in SKELETON_CONNECTIONS:
            assert 0 <= i < 17, f"Invalid keypoint index {i}"
            assert 0 <= j < 17, f"Invalid keypoint index {j}"
