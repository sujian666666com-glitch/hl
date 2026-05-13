"""Pose detection using YOLO-based models."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Union

import cv2
import numpy as np

from config import PoseModelConfig, get_config
from logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class Keypoint:
    """Single keypoint with position and confidence."""

    x: float
    y: float
    confidence: float

    @property
    def is_valid(self) -> bool:
        """Check if keypoint has valid coordinates."""
        return self.confidence > 0 and self.x >= 0 and self.y >= 0


@dataclass
class PoseResult:
    """Result of pose detection for a single person."""

    bbox: List[float]  # [x1, y1, x2, y2] in pixel coordinates
    confidence: float
    keypoints: List[Keypoint]  # 17 COCO keypoints
    person_id: Optional[int] = None

    @property
    def keypoints_array(self) -> np.ndarray:
        """Get keypoints as numpy array [17, 3] with x, y, confidence."""
        return np.array([[kp.x, kp.y, kp.confidence] for kp in self.keypoints])

    @property
    def bbox_center(self) -> tuple:
        """Get center of bounding box."""
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)

    @property
    def bbox_area(self) -> float:
        """Get area of bounding box."""
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


# COCO-17 skeleton connections for visualization
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # Head
    (5, 6),  # Shoulders
    (3, 5), (4, 6),  # Ears to shoulders
    (5, 7), (7, 9),  # Left arm
    (6, 8), (8, 10),  # Right arm
    (5, 11), (6, 12),  # Torso
    (11, 12),  # Hips
    (11, 13), (13, 15),  # Left leg
    (12, 14), (14, 16),  # Right leg
    (0, 5),  # Nose to left shoulder for upper-body continuity
]

# Colors for skeleton (BGR)
SKELETON_COLORS = [
    (255, 200, 100),  # Head connections
    (255, 200, 100),
    (255, 200, 100),
    (255, 200, 100),
    (0, 255, 0),  # Shoulders
    (0, 255, 255),  # Left arm
    (0, 255, 255),
    (0, 255, 255),
    (255, 255, 0),  # Right arm
    (255, 255, 0),
    (255, 255, 0),
    (255, 0, 255),  # Torso
    (255, 0, 255),
    (0, 255, 0),  # Hips
    (255, 128, 0),  # Left leg
    (255, 128, 0),
    (255, 128, 0),
    (0, 128, 255),  # Right leg
    (0, 128, 255),
    (0, 128, 255),
]


class PoseDetector:
    """
    YOLO-based pose detector supporting multiple model formats.

    Supports:
    - PyTorch (.pt) models via Ultralytics
    - ONNX (.onnx) models via ONNX Runtime
    - TensorRT (.engine) models
    """

    def __init__(self, config: Optional[PoseModelConfig] = None):
        """
        Initialize pose detector.

        Args:
            config: Pose model configuration. Uses default if not provided.
        """
        self.config = config or get_config().pose
        self.model = None
        self.model_format = self._detect_format()
        self._load_model()

    def _detect_format(self) -> Literal["pytorch", "onnx", "tensorrt"]:
        """Detect model format from file extension."""
        path = Path(self.config.model_path)
        ext = path.suffix.lower()

        if ext == ".pt":
            return "pytorch"
        elif ext == ".onnx":
            return "onnx"
        elif ext in [".engine", ".plan"]:
            return "tensorrt"
        else:
            logger.warning(f"Unknown extension {ext}, defaulting to pytorch")
            return "pytorch"

    def _load_model(self):
        """Load model based on format."""
        logger.info(f"Loading pose model from {self.config.model_path} (format: {self.model_format})")

        if self.model_format == "pytorch":
            self._load_pytorch_model()
        elif self.model_format == "onnx":
            self._load_onnx_model()
        elif self.model_format == "tensorrt":
            self._load_tensorrt_model()

    def _load_pytorch_model(self):
        """Load PyTorch model using Ultralytics."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.config.model_path)

            # Set device
            if self.config.device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.config.device

            self.model.to(device)
            logger.info(f"PyTorch model loaded on {device}")

        except ImportError:
            raise ImportError("ultralytics package required for PyTorch models. Install with: pip install ultralytics")

    def _load_onnx_model(self):
        """Load ONNX model using ONNX Runtime."""
        try:
            import onnxruntime as ort

            # Select execution provider
            if self.config.device == "cuda":
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            self.model = ort.InferenceSession(self.config.model_path, providers=providers)
            self.input_name = self.model.get_inputs()[0].name
            self.output_names = [o.name for o in self.model.get_outputs()]
            logger.info(f"ONNX model loaded with providers {providers}")

        except ImportError:
            raise ImportError("onnxruntime package required for ONNX models. Install with: pip install onnxruntime")

    def _load_tensorrt_model(self):
        """Load TensorRT engine."""
        # TensorRT inference is handled through ONNX Runtime with TensorRT EP
        # or direct TensorRT bindings
        try:
            import onnxruntime as ort

            providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            self.model = ort.InferenceSession(self.config.model_path, providers=providers)
            self.input_name = self.model.get_inputs()[0].name
            self.output_names = [o.name for o in self.model.get_outputs()]
            logger.info("TensorRT engine loaded")

        except ImportError:
            raise ImportError("TensorRT requires onnxruntime-gpu. Install with: pip install onnxruntime-gpu")

    def preprocess(self, image: np.ndarray) -> tuple:
        """
        Preprocess image for inference.

        Args:
            image: Input image (BGR format)

        Returns:
            Tuple of (preprocessed tensor, original shape, scale factor)
        """
        # Get input size
        input_size = self.config.input_size

        # Store original shape
        orig_shape = image.shape[:2]  # (height, width)

        # Letterbox resize (maintain aspect ratio)
        h, w = image.shape[:2]
        scale = min(input_size / h, input_size / w)
        new_h, new_w = int(h * scale), int(w * scale)

        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to square
        pad_h = (input_size - new_h) // 2
        pad_w = (input_size - new_w) // 2

        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        # Convert to RGB and normalize
        image_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        image_normalized = image_rgb.astype(np.float32) / 255.0

        # Transpose to CHW format
        image_chw = np.transpose(image_normalized, (2, 0, 1))

        # Add batch dimension
        image_batch = np.expand_dims(image_chw, 0)

        return image_batch, orig_shape, (scale, pad_h, pad_w)

    def infer(self, image: np.ndarray) -> List[PoseResult]:
        """
        Detect poses in image.

        Args:
            image: Input image (BGR format)

        Returns:
            List of PoseResult objects, one per detected person
        """
        # Preprocess
        input_tensor, orig_shape, pad_info = self.preprocess(image)
        scale, pad_h, pad_w = pad_info

        # Run inference
        if self.model_format == "pytorch":
            results = self.model(
                image,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                verbose=False,
            )
            return self._parse_pytorch_results(results[0], orig_shape, pad_info)
        else:
            outputs = self.model.run(self.output_names, {self.input_name: input_tensor})
            return self._parse_onnx_results(outputs, orig_shape, pad_info)

    def _parse_pytorch_results(self, result, orig_shape: tuple, pad_info: tuple) -> List[PoseResult]:
        """Parse Ultralytics inference results."""
        pose_results = []

        if result.keypoints is None or len(result.keypoints) == 0:
            return pose_results

        scale, pad_h, pad_w = pad_info
        orig_h, orig_w = orig_shape

        boxes = result.boxes
        keypoints = result.keypoints

        for i in range(len(boxes)):
            # Get bounding box (in original image coordinates)
            box = boxes.xyxyn[i].cpu().numpy()  # Normalized [x1, y1, x2, y2]
            conf = float(boxes.conf[i].cpu().numpy())

            # Convert to pixel coordinates
            x1 = int((box[0] * orig_w - pad_w) / scale)
            y1 = int((box[1] * orig_h - pad_h) / scale)
            x2 = int((box[2] * orig_w - pad_w) / scale)
            y2 = int((box[3] * orig_h - pad_h) / scale)

            # Get keypoints
            kpts = keypoints.xyn[i].cpu().numpy()  # Normalized [17, 3]

            keypoint_list = []
            for j in range(len(kpts)):
                # Convert to pixel coordinates
                kx = (kpts[j, 0] * orig_w - pad_w) / scale if kpts[j, 0] > 0 else 0
                ky = (kpts[j, 1] * orig_h - pad_h) / scale if kpts[j, 1] > 0 else 0
                kconf = float(kpts[j, 2]) if len(kpts[j]) > 2 else 0.0

                keypoint_list.append(Keypoint(x=float(kx), y=float(ky), confidence=kconf))

            pose_results.append(PoseResult(
                bbox=[max(0, x1), max(0, y1), min(orig_w, x2), min(orig_h, y2)],
                confidence=conf,
                keypoints=keypoint_list,
            ))

        return pose_results

    def _parse_onnx_results(self, outputs: List[np.ndarray], orig_shape: tuple, pad_info: tuple) -> List[PoseResult]:
        """Parse ONNX inference results."""
        # Output format: [batch, num_detections, 4 + 1 + 17*3] (bbox + conf + keypoints)
        # This is a simplified parser - actual format depends on export settings

        pose_results = []
        scale, pad_h, pad_w = pad_info
        orig_h, orig_w = orig_shape

        output = outputs[0][0]  # Remove batch dimension

        for det in output:
            # Extract confidence
            conf = det[4]
            if conf < self.config.confidence_threshold:
                continue

            # Extract bounding box (center format to corner format)
            cx, cy, w, h = det[:4]
            x1 = (cx - w / 2 - pad_w) / scale
            y1 = (cy - h / 2 - pad_h) / scale
            x2 = (cx + w / 2 - pad_w) / scale
            y2 = (cy + h / 2 - pad_h) / scale

            # Extract keypoints (17 x 3)
            kpts_data = det[5:].reshape(17, 3)
            keypoints = []
            for kpt in kpts_data:
                kx = (kpt[0] - pad_w) / scale if kpt[0] > 0 else 0
                ky = (kpt[1] - pad_h) / scale if kpt[1] > 0 else 0
                kconf = float(kpt[2]) if len(kpt) > 2 else 0.0
                keypoints.append(Keypoint(x=float(kx), y=float(ky), confidence=kconf))

            pose_results.append(PoseResult(
                bbox=[max(0, x1), max(0, y1), min(orig_w, x2), min(orig_h, y2)],
                confidence=float(conf),
                keypoints=keypoints,
            ))

        return pose_results

    def warmup(self, input_size: Optional[int] = None):
        """Warmup model with dummy inference."""
        size = input_size or self.config.input_size
        dummy_image = np.zeros((size, size, 3), dtype=np.uint8)
        _ = self.infer(dummy_image)
        logger.info(f"Model warmup complete with input size {size}")
