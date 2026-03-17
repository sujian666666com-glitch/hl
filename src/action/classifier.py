"""Action classification from keypoint sequences."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from action.definitions import ACTION_DEFINITIONS, get_action_classes
from action.features import FeatureExtractor
from config import ActionConfig, get_config
from logging_config import get_logger

logger = get_logger(__name__)


class ActionClassifier(ABC):
    """Base class for action classifiers."""

    @abstractmethod
    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Predict action from features.

        Args:
            features: Feature array [T, feature_dim] or [feature_dim]

        Returns:
            Tuple of (action_name, confidence)
        """
        pass

    @abstractmethod
    def predict_proba(self, features: np.ndarray) -> Dict[str, float]:
        """
        Predict action probabilities.

        Args:
            features: Feature array

        Returns:
            Dict of action_name -> probability
        """
        pass


class RuleBasedClassifier(ActionClassifier):
    """
    Rule-based action classifier using joint angles and thresholds.

    Uses simple rules based on:
    - Joint angles (knee, elbow, hip)
    - Velocities
    - Spatial relationships

    Useful as a baseline and fallback when ML model confidence is low.
    """

    def __init__(self, config: Optional[ActionConfig] = None):
        """Initialize rule-based classifier."""
        self.config = config or get_config().action
        self.action_classes = get_action_classes()
        self.feature_extractor = FeatureExtractor()

        # Define thresholds for each action
        self.thresholds = {
            "squatting": {
                "knee_angle_min": 70,
                "knee_angle_max": 140,
                "hip_angle_min": 60,
                "hip_angle_max": 120,
            },
            "push-ups": {
                "elbow_angle_min": 70,
                "elbow_angle_max": 160,
                "torso_inclination": 80,  # Nearly horizontal
            },
            "sit-ups": {
                "hip_angle_min": 30,
                "hip_angle_max": 120,
                "torso_vertical": True,
            },
            "lunging": {
                "knee_asymmetry": 20,  # Degrees difference between knees
            },
            "jumping": {
                "ankle_velocity": 2.0,  # Threshold for detecting jump
                "airborne": True,
            },
            "running": {
                "ankle_velocity": 1.0,
                "periodicity": True,
            },
            "arm_swinging": {
                "wrist_velocity": 2.0,
            },
        }

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """Predict action from keypoint sequence."""
        probs = self.predict_proba(features)
        best_action = max(probs, key=probs.get)
        return best_action, probs[best_action]

    def predict_proba(self, features: np.ndarray) -> Dict[str, float]:
        """
        Compute action probabilities based on rules.

        Uses heuristic scoring based on joint angles and patterns.
        """
        # Initialize scores
        scores = {action: 0.0 for action in self.action_classes}

        if len(features.shape) == 1:
            # Single frame - extract features differently
            return self._score_single_frame(features)

        # Multi-frame sequence
        T = features.shape[0]

        # Compute velocities
        velocities = np.diff(features, axis=0)

        # Compute joint angles (assuming they're in the features)
        # Feature indices: 34-41 are joint angles (normalized 0-1)
        angle_indices = {
            "left_elbow": 34,
            "right_elbow": 35,
            "left_knee": 36,
            "right_knee": 37,
            "left_hip": 38,
            "right_hip": 39,
            "left_shoulder": 40,
            "right_shoulder": 41,
        }

        # Average angles across sequence
        avg_angles = {}
        for name, idx in angle_indices.items():
            if idx < features.shape[1]:
                avg_angles[name] = np.mean(features[:, idx]) * 180  # Denormalize

        # Score based on angles
        # Squatting: bent knees
        knee_avg = (avg_angles.get("left_knee", 180) + avg_angles.get("right_knee", 180)) / 2
        if 70 < knee_avg < 140:
            scores["squatting"] += 0.3

        # Push-ups: extended body, bent elbows
        elbow_avg = (avg_angles.get("left_elbow", 180) + avg_angles.get("right_elbow", 180)) / 2
        if 70 < elbow_avg < 160:
            scores["push-ups"] += 0.2

        # Check for periodic motion (running, jumping)
        ankle_velocities = []
        for ankle_idx in [15, 16]:  # left_ankle, right_ankle
            if ankle_velocities < features.shape[1] - 2:
                ankle_velocities.extend(velocities[:, ankle_idx * 2])  # x velocity
                ankle_velocities.extend(velocities[:, ankle_idx * 2 + 1])  # y velocity

        if ankle_velocities:
            ankle_vel_std = np.std(ankle_velocities)
            if ankle_vel_std > 1.0:
                scores["running"] += 0.3
            if ankle_vel_std > 2.0:
                scores["jumping"] += 0.2

        # Arm movement
        wrist_velocities = []
        for wrist_idx in [9, 10]:  # left_wrist, right_wrist
            if wrist_idx * 2 + 1 < features.shape[1]:
                wrist_velocities.extend(velocities[:, wrist_idx * 2])
                wrist_velocities.extend(velocities[:, wrist_idx * 2 + 1])

        if wrist_velocities:
            wrist_vel_std = np.std(wrist_velocities)
            if wrist_vel_std > 2.0:
                scores["arm_swinging"] += 0.3

        # Default to standing/walking if no strong signal
        if max(scores.values()) < 0.2:
            scores["standing/walking"] = 0.5

        # Normalize scores to probabilities
        total = sum(scores.values())
        if total > 0:
            probs = {k: v / total for k, v in scores.items()}
        else:
            probs = {k: 1.0 / len(scores) for k in scores}

        return probs

    def _score_single_frame(self, features: np.ndarray) -> Dict[str, float]:
        """Score single frame features."""
        scores = {action: 0.0 for action in self.action_classes}

        # Default to standing/walking for single frame
        scores["standing/walking"] = 1.0

        total = sum(scores.values())
        return {k: v / total for k, v in scores.items()}


class TCNClassifier(ActionClassifier):
    """
    Temporal Convolutional Network classifier for action recognition.

    Uses 1D convolutions over time to classify keypoint sequences.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[ActionConfig] = None,
    ):
        """Initialize TCN classifier."""
        self.config = config or get_config().action
        self.action_classes = get_action_classes()
        self.model = None
        self.feature_extractor = FeatureExtractor()

        if model_path and Path(model_path).exists():
            self.load_model(model_path)

    def load_model(self, model_path: str):
        """Load model from file."""
        try:
            import torch
            self.model = torch.load(model_path)
            self.model.eval()
            logger.info(f"Loaded TCN model from {model_path}")
        except ImportError:
            logger.warning("PyTorch not available, TCN classifier will use rule-based fallback")
            self.model = None
        except Exception as e:
            logger.error(f"Failed to load TCN model: {e}")
            self.model = None

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """Predict action using TCN model."""
        if self.model is None:
            # Fallback to rule-based
            classifier = RuleBasedClassifier(self.config)
            return classifier.predict(features)

        try:
            import torch

            # Prepare input
            if len(features.shape) == 2:
                x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)  # Add batch dim
            else:
                x = torch.tensor(features, dtype=torch.float32)

            # Predict
            with torch.no_grad():
                output = self.model(x)
                probs = torch.softmax(output, dim=-1)
                pred_idx = torch.argmax(probs, dim=-1).item()
                confidence = probs[0, pred_idx].item()

            action_name = self.action_classes[pred_idx]
            return action_name, confidence

        except Exception as e:
            logger.error(f"TCN prediction failed: {e}")
            classifier = RuleBasedClassifier(self.config)
            return classifier.predict(features)

    def predict_proba(self, features: np.ndarray) -> Dict[str, float]:
        """Predict action probabilities."""
        if self.model is None:
            classifier = RuleBasedClassifier(self.config)
            return classifier.predict_proba(features)

        try:
            import torch

            if len(features.shape) == 2:
                x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            else:
                x = torch.tensor(features, dtype=torch.float32)

            with torch.no_grad():
                output = self.model(x)
                probs = torch.softmax(output, dim=-1).squeeze().numpy()

            return {name: float(probs[i]) for i, name in enumerate(self.action_classes)}

        except Exception as e:
            logger.error(f"TCN prediction failed: {e}")
            classifier = RuleBasedClassifier(self.config)
            return classifier.predict_proba(features)


class EnsembleClassifier(ActionClassifier):
    """
    Ensemble classifier combining rule-based and ML models.

    Uses ML model as primary and rule-based as fallback.
    """

    def __init__(
        self,
        ml_classifier: Optional[ActionClassifier] = None,
        confidence_threshold: float = 0.6,
    ):
        """
        Initialize ensemble classifier.

        Args:
            ml_classifier: ML-based classifier (TCN, etc.)
            confidence_threshold: Threshold to use rule-based fallback
        """
        self.ml_classifier = ml_classifier or TCNClassifier()
        self.rule_classifier = RuleBasedClassifier()
        self.confidence_threshold = confidence_threshold

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """Predict action using ensemble."""
        # Try ML classifier first
        action, confidence = self.ml_classifier.predict(features)

        # Use rule-based if confidence is low
        if confidence < self.confidence_threshold:
            rule_action, rule_conf = self.rule_classifier.predict(features)
            if rule_conf > confidence:
                return rule_action, rule_conf

        return action, confidence

    def predict_proba(self, features: np.ndarray) -> Dict[str, float]:
        """Predict action probabilities."""
        ml_probs = self.ml_classifier.predict_proba(features)
        rule_probs = self.rule_classifier.predict_proba(features)

        # Weighted combination
        max_ml_prob = max(ml_probs.values())
        weight = max_ml_prob / (max_ml_prob + 0.5)  # Higher ML confidence = more weight

        combined = {}
        for action in ml_probs:
            combined[action] = weight * ml_probs[action] + (1 - weight) * rule_probs.get(action, 0)

        # Normalize
        total = sum(combined.values())
        return {k: v / total for k, v in combined.items()}


def create_classifier(
    classifier_type: str = "ensemble",
    model_path: Optional[str] = None,
    config: Optional[ActionConfig] = None,
) -> ActionClassifier:
    """
    Factory function to create action classifier.

    Args:
        classifier_type: Type of classifier ("rule", "tcn", "ensemble")
        model_path: Path to model weights (for TCN)
        config: Action configuration

    Returns:
        ActionClassifier instance
    """
    config = config or get_config().action

    if classifier_type == "rule":
        return RuleBasedClassifier(config)
    elif classifier_type == "tcn":
        return TCNClassifier(model_path, config)
    elif classifier_type == "ensemble":
        ml = TCNClassifier(model_path, config) if model_path else None
        return EnsembleClassifier(ml, config.classification_threshold)
    else:
        logger.warning(f"Unknown classifier type {classifier_type}, using ensemble")
        return EnsembleClassifier()