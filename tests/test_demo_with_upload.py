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
    assert "<title>人体姿态识别系统</title>" in html
    assert "<h1>人体姿态识别系统</h1>" in html
    assert "Pose Action MVP" not in html
    assert "正在请求摄像头权限" in html
    assert "getCameraErrorMessage" in html
    assert "showStoppedStatus: false" in html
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


def test_overlay_action_names_are_ascii_safe():
    """OpenCV overlay labels should not include Chinese fallback text."""
    assert demo.get_action_overlay_name("collecting/采集中") == "collecting"
    assert demo.get_action_overlay_name("arm_swinging") == "arm swinging"
    assert "?" not in demo.get_action_overlay_name("collecting/采集中")


def test_panel_current_action_falls_back_to_recognized_stats():
    """The right panel should not stay at none when recognized stats exist."""
    original_current = demo.processing_stats["current_action"]
    original_counts = demo.processing_stats["action_counts"]
    try:
        counts = demo.create_action_counts()
        counts["running"] = 2
        counts["squatting"] = 5
        demo.processing_stats["current_action"] = "none"
        demo.processing_stats["action_counts"] = counts

        assert demo.get_panel_current_action() == "squatting"
    finally:
        demo.processing_stats["current_action"] = original_current
        demo.processing_stats["action_counts"] = original_counts


def test_processed_metadata_restores_panel_state(tmp_path):
    """Processed video metadata should restore right-panel state after restart."""
    video_path = tmp_path / "processed_demo.mp4"
    video_path.write_bytes(b"demo")

    original_current = demo.processing_stats["current_action"]
    original_counts = demo.processing_stats["action_counts"]
    original_total = demo.processing_stats["total_frames"]
    try:
        counts = demo.create_action_counts()
        counts["running"] = 4
        demo.processing_stats["current_action"] = "running"
        demo.processing_stats["action_counts"] = counts
        demo.processing_stats["total_frames"] = 12
        demo.save_processed_metadata(str(video_path))

        demo.processing_stats["current_action"] = "none"
        demo.processing_stats["action_counts"] = demo.create_action_counts()
        demo.processing_stats["total_frames"] = 0

        assert demo.load_processed_metadata(str(video_path)) is True
        assert demo.processing_stats["current_action"] == "running"
        assert demo.processing_stats["action_counts"]["running"] == 4
        assert demo.processing_stats["total_frames"] == 12
    finally:
        demo.processing_stats["current_action"] = original_current
        demo.processing_stats["action_counts"] = original_counts
        demo.processing_stats["total_frames"] = original_total
