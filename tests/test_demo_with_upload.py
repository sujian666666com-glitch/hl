"""Tests for the Flask upload demo UI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import demo_with_upload as demo


def test_index_renders_eight_action_cards():
    """The right panel should always expose the configured 8 action classes."""
    client = demo.app.test_client()

    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    for label in ["站立/行走", "跑步", "跳跃", "深蹲", "弓步", "俯卧撑", "仰卧起坐", "挥臂"]:
        assert label in html
    assert "pose_detected/采集中" not in html


def test_action_summary_counts_only_eight_action_classes():
    """Action summary should count recognized actions and keep zero-count cards."""
    counts = demo.create_action_counts()
    counts["squatting"] = 3
    counts["running"] = 1
    counts["collecting/采集中"] = 8
    counts["none"] = 2

    summary = demo.build_action_summary(counts)
    by_action = {item["action"]: item for item in summary}

    assert len(summary) == 8
    assert by_action["squatting"]["label"] == "深蹲"
    assert by_action["squatting"]["count"] == 3
    assert by_action["squatting"]["percentage"] == 75.0
    assert by_action["running"]["percentage"] == 25.0
    assert by_action["jumping"]["count"] == 0
