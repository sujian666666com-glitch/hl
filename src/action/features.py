"""Feature extraction from keypoints."""

from typing import Dict, List, Optional, Tuple

import numpy as np

from action.definitions import JOINT_PAIRS, KEYPOINT_INDICES
from config import FeatureConfig, get_config
from logging_config import get_logger

logger = get_logger(__name__)


class FeatureExtractor:
    """
    Extract features from keypoint sequences for action recognition.

    Features include:
    - Joint angles (elbow, knee, hip, shoulder)
    - Velocities and accelerations
    - Spatial relationships (wrist-to-shoulder distance, etc.)
    - Normalized coordinates
    """

    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize feature extractor.

        Args:
            config: Feature extraction configuration
        """
        self.config = config or get_config().feature
        self.confidence_threshold = self.config.confidence_threshold

    def normalize_keypoints(
        self,
        keypoints: np.ndarray,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Normalize keypoints to be invariant to position and scale.

        Uses pelvis center as origin and torso length as scale.

        Args:
            keypoints: Keypoints array [17, 3] (x, y, confidence)
            image_size: Optional (width, height) for pixel normalization

        Returns:
            Normalized keypoints [17, 3]
        """
        normalized = keypoints.copy()

        # Normalize to 0-1 range if pixel coordinates
        if image_size is not None:
            width, height = image_size
            normalized[:, 0] = normalized[:, 0] / width
            normalized[:, 1] = normalized[:, 1] / height

        # Get pelvis center (midpoint of hips)
        left_hip = normalized[KEYPOINT_INDICES["left_hip"]]
        right_hip = normalized[KEYPOINT_INDICES["right_hip"]]

        if left_hip[2] > self.confidence_threshold and right_hip[2] > self.confidence_threshold:
            pelvis_x = (left_hip[0] + right_hip[0]) / 2
            pelvis_y = (left_hip[1] + right_hip[1]) / 2
        else:
            # Fallback to image center
            pelvis_x, pelvis_y = 0.5, 0.5

        # Translate to pelvis center
        normalized[:, 0] -= pelvis_x
        normalized[:, 1] -= pelvis_y

        # Scale by torso length (shoulder to hip distance)
        left_shoulder = normalized[KEYPOINT_INDICES["left_shoulder"]]
        right_shoulder = normalized[KEYPOINT_INDICES["right_shoulder"]]

        if left_shoulder[2] > self.confidence_threshold and right_shoulder[2] > self.confidence_threshold:
            shoulder_center_y = (left_shoulder[1] + right_shoulder[1]) / 2
            torso_length = abs(shoulder_center_y - pelvis_y)

            if torso_length > 0.01:  # Avoid division by zero
                normalized[:, 0] /= torso_length
                normalized[:, 1] /= torso_length

        return normalized

    def compute_angle(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray,
    ) -> float:
        """
        Compute angle at p2 formed by p1-p2-p3.

        Args:
            p1, p2, p3: Points as [x, y] or [x, y, confidence]

        Returns:
            Angle in degrees (0-180)
        """
        # Extract x, y
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])

        # Compute angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_angle = np.clip(cos_angle, -1, 1)
        angle = np.arccos(cos_angle)

        return np.degrees(angle)

    def compute_joint_angles(
        self,
        keypoints: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute joint angles from keypoints.

        Args:
            keypoints: Keypoints array [17, 3]

        Returns:
            Dictionary of joint name -> angle in degrees
        """
        angles = {}

        for joint_name, (i1, i2, i3) in JOINT_PAIRS.items():
            p1, p2, p3 = keypoints[i1], keypoints[i2], keypoints[i3]

            # Check confidence
            if p1[2] > self.confidence_threshold and p2[2] > self.confidence_threshold and p3[2] > self.confidence_threshold:
                angles[joint_name] = self.compute_angle(p1, p2, p3)
            else:
                angles[joint_name] = 180.0  # Default to straight

        return angles

    def compute_velocities(
        self,
        keypoints_sequence: np.ndarray,
        fps: float = 15.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute velocities and accelerations from keypoint sequence.

        Args:
            keypoints_sequence: Sequence of keypoints [T, 17, 3]
            fps: Frames per second

        Returns:
            Tuple of (velocities [T-1, 17, 2], accelerations [T-2, 17, 2])
        """
        # Extract positions
        positions = keypoints_sequence[:, :, :2]  # [T, 17, 2]

        # Compute velocities (first derivative)
        dt = 1.0 / fps
        velocities = np.diff(positions, axis=0) / dt  # [T-1, 17, 2]

        # Compute accelerations (second derivative)
        accelerations = np.diff(velocities, axis=0) / dt  # [T-2, 17, 2]

        return velocities, accelerations

    def compute_spatial_features(
        self,
        keypoints: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute spatial relationship features.

        Args:
            keypoints: Keypoints array [17, 3]

        Returns:
            Dictionary of feature name -> value
        """
        features = {}

        # Wrist to shoulder distances
        for side in ["left", "right"]:
            wrist = keypoints[KEYPOINT_INDICES[f"{side}_wrist"]]
            shoulder = keypoints[KEYPOINT_INDICES[f"{side}_shoulder"]]

            if wrist[2] > self.confidence_threshold and shoulder[2] > self.confidence_threshold:
                dist = np.sqrt((wrist[0] - shoulder[0])**2 + (wrist[1] - shoulder[1])**2)
                features[f"{side}_wrist_shoulder_dist"] = dist
            else:
                features[f"{side}_wrist_shoulder_dist"] = 0.0

        # Ankle to hip distances
        for side in ["left", "right"]:
            ankle = keypoints[KEYPOINT_INDICES[f"{side}_ankle"]]
            hip = keypoints[KEYPOINT_INDICES[f"{side}_hip"]]

            if ankle[2] > self.confidence_threshold and hip[2] > self.confidence_threshold:
                dist = np.sqrt((ankle[0] - hip[0])**2 + (ankle[1] - hip[1])**2)
                features[f"{side}_ankle_hip_dist"] = dist
            else:
                features[f"{side}_ankle_hip_dist"] = 0.0

        # Body height (shoulder to ankle)
        left_shoulder = keypoints[KEYPOINT_INDICES["left_shoulder"]]
        right_shoulder = keypoints[KEYPOINT_INDICES["right_shoulder"]]
        left_ankle = keypoints[KEYPOINT_INDICES["left_ankle"]]
        right_ankle = keypoints[KEYPOINT_INDICES["right_ankle"]]

        shoulder_y = 0.0
        ankle_y = 0.0
        valid = False

        if left_shoulder[2] > self.confidence_threshold and right_shoulder[2] > self.confidence_threshold:
            shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
            valid = True

        if left_ankle[2] > self.confidence_threshold and right_ankle[2] > self.confidence_threshold:
            ankle_y = (left_ankle[1] + right_ankle[1]) / 2
            valid = valid and True

        if valid:
            features["body_height"] = abs(shoulder_y - ankle_y)
        else:
            features["body_height"] = 0.0

        # Torso inclination
        left_hip = keypoints[KEYPOINT_INDICES["left_hip"]]
        right_hip = keypoints[KEYPOINT_INDICES["right_hip"]]

        if left_shoulder[2] > self.confidence_threshold and right_shoulder[2] > self.confidence_threshold and \
           left_hip[2] > self.confidence_threshold and right_hip[2] > self.confidence_threshold:
            shoulder_center_x = (left_shoulder[0] + right_shoulder[0]) / 2
            hip_center_x = (left_hip[0] + right_hip[0]) / 2
            shoulder_center_y = (left_shoulder[1] + right_shoulder[1]) / 2
            hip_center_y = (left_hip[1] + right_hip[1]) / 2

            # Angle from vertical
            dx = shoulder_center_x - hip_center_x
            dy = shoulder_center_y - hip_center_y
            inclination = np.degrees(np.arctan2(dx, -dy))  # Negative dy because y increases downward
            features["torso_inclination"] = inclination
        else:
            features["torso_inclination"] = 0.0

        return features

    def extract_frame_features(
        self,
        keypoints: np.ndarray,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Extract feature vector for a single frame.

        Args:
            keypoints: Keypoints array [17, 3]
            image_size: Optional image dimensions for normalization

        Returns:
            Feature vector
        """
        # Normalize keypoints
        normalized = self.normalize_keypoints(keypoints, image_size)

        # Compute joint angles
        angles = self.compute_joint_angles(normalized)

        # Compute spatial features
        spatial = self.compute_spatial_features(normalized)

        # Build feature vector
        features = []

        # Normalized keypoints (x, y only, confidence used for masking)
        for kp in normalized:
            if kp[2] > self.confidence_threshold:
                features.extend([kp[0], kp[1]])
            else:
                features.extend([0.0, 0.0])

        # Joint angles
        for joint in JOINT_PAIRS.keys():
            features.append(angles.get(joint, 180.0) / 180.0)  # Normalize to 0-1

        # Spatial features
        features.extend(spatial.values())

        return np.array(features, dtype=np.float32)

    def extract_sequence_features(
        self,
        keypoints_sequence: np.ndarray,
        image_size: Optional[Tuple[int, int]] = None,
        fps: float = 15.0,
    ) -> np.ndarray:
        """
        Extract features from a keypoint sequence.

        Args:
            keypoints_sequence: Sequence of keypoints [T, 17, 3]
            image_size: Optional image dimensions
            fps: Frames per second

        Returns:
            Feature array [T, feature_dim]
        """
        T = len(keypoints_sequence)
        frame_features = []

        for t in range(T):
            features = self.extract_frame_features(keypoints_sequence[t], image_size)
            frame_features.append(features)

        return np.array(frame_features)


def get_feature_dim() -> int:
    """Get feature dimension for a single frame."""
    # 17 keypoints * 2 (x, y) = 34
    # 8 joint angles = 8
    # Spatial features = 7
    # Total = 49
    return 49