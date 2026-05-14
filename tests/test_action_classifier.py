"""Tests for action classification behavior."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from action.classifier import RuleBasedClassifier
from action.definitions import get_action_classes
from action.features import FeatureExtractor


def test_rule_based_classifier_returns_all_action_probabilities(sample_keypoints):
    """Rule classifier should score the configured 8 actions without crashing."""
    extractor = FeatureExtractor()
    keypoints = np.array(sample_keypoints, dtype=np.float32)
    sequence = np.stack([keypoints.copy() for _ in range(32)])
    features = extractor.extract_sequence_features(sequence, image_size=(640, 480))

    probabilities = RuleBasedClassifier().predict_proba(features)

    assert set(probabilities) == set(get_action_classes())
    assert len(probabilities) == 8
    assert sum(probabilities.values()) == pytest.approx(1.0)
