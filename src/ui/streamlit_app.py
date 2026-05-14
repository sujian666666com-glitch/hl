"""Streamlit 姿态动作识别演示应用."""

import asyncio
import time
import tempfile
import json
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from action.classifier import create_classifier
from action.features import FeatureExtractor
from action.window import SlidingWindowBuffer
from analytics.exporter import ReportExporter
from analytics.stats import StatisticsAggregator
from config import get_config
from logging_config import setup_logging
from vision.overlay import PoseOverlay
from vision.pose_infer import PoseDetector, PoseResult
from vision.tracker import KeypointSmoother, MultiPersonTracker

# 动作中英文映射
ACTION_NAMES = {
    "standing": "站立",
    "walking": "行走",
    "running": "跑步",
    "jumping": "跳跃",
    "squatting": "深蹲",
    "lunging": "弓步",
    "push_up": "俯卧撑",
    "sit_up": "仰卧起坐",
    "arm_swinging": "挥臂",
    "other": "其他",
}


def get_action_name(action: str) -> str:
    """获取动作的中文名称."""
    return ACTION_NAMES.get(action, action)


def main():
    """主应用程序."""
    st.set_page_config(
        page_title="姿态动作识别系统",
        page_icon="🏃",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    setup_logging("INFO")

    st.title("🏃 实时姿态动作识别系统")
    st.markdown("基于 YOLO 深度学习的人体姿态估计与动作识别系统")

    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 参数配置")

        model_path = st.text_input(
            "模型路径",
            value="yolo11n-pose.pt",
            help="YOLO 姿态模型路径（支持 .pt、.onnx、.engine 格式）",
        )

        input_source = st.selectbox(
            "输入源",
            options=["摄像头", "视频文件", "RTSP 流"],
            index=0,
        )

        if input_source == "摄像头":
            camera_id = st.number_input("摄像头编号", value=0, min_value=0)
            source = camera_id
        elif input_source == "视频文件":
            uploaded_file = st.file_uploader(
                "上传视频",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                help="支持格式：MP4、AVI、MOV、MKV、WEBM（最大 500MB）",
            )
            source = uploaded_file
        else:
            rtsp_url = st.text_input("RTSP 地址", value="rtsp://")
            source = rtsp_url

        st.subheader("处理参数")
        confidence_threshold = st.slider(
            "检测置信度",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )
        target_fps = st.slider("目标帧率", min_value=5, max_value=30, value=15)

        st.subheader("分类器设置")
        classifier_type = st.selectbox(
            "分类器类型",
            options=["ensemble", "rule", "tcn"],
            index=0,
        )

        st.subheader("数据导出")
        export_format = st.selectbox("导出格式", ["JSON", "CSV", "HTML"])
        if st.button("导出报告", type="primary"):
            if "stats" in st.session_state and st.session_state.stats:
                exporter = ReportExporter()
                paths = exporter.export_all(st.session_state.stats, formats=[export_format.lower()])
                st.success(f"已导出至: {list(paths.values())}")
            else:
                st.warning("暂无数据可导出")

    # 主内容区域
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("📹 视频画面")
        video_placeholder = st.empty()
        fps_placeholder = st.empty()
        progress_placeholder = st.empty()

    with col2:
        st.header("📊 统计数据")

        action_chart = st.empty()

        st.subheader("动作次数")
        rep_placeholder = st.empty()

        st.subheader("当前检测")
        detection_placeholder = st.empty()

    # 控制按钮
    col_start, col_stop, col_reset = st.columns(3)
    with col_start:
        start_button = st.button("▶️ 开始", type="primary")
    with col_stop:
        stop_button = st.button("⏹️ 停止")
    with col_reset:
        reset_button = st.button("🔄 重置统计")

    # 初始化会话状态
    if "running" not in st.session_state:
        st.session_state.running = False
    if "stats" not in st.session_state:
        st.session_state.stats = StatisticsAggregator(fps=target_fps)
    if "video_results" not in st.session_state:
        st.session_state.video_results = None

    if start_button:
        st.session_state.running = True
        st.session_state.stats.start_session()

    if stop_button:
        st.session_state.running = False
        st.session_state.stats.end_session()

    if reset_button:
        st.session_state.stats = StatisticsAggregator(fps=target_fps)
        st.session_state.video_results = None

    # 视频结果导出
    if st.session_state.video_results:
        st.subheader("📥 导出检测结果")
        col_json, col_csv = st.columns(2)
        with col_json:
            if st.button("导出 JSON"):
                export_video_results(st.session_state.video_results, "json")
        with col_csv:
            if st.button("导出 CSV"):
                export_video_results(st.session_state.video_results, "csv")

    # 运行视频处理
    if st.session_state.running:
        run_video_processing(
            model_path=model_path,
            source=source if input_source != "摄像头" else camera_id,
            confidence_threshold=confidence_threshold,
            target_fps=target_fps,
            classifier_type=classifier_type,
            video_placeholder=video_placeholder,
            fps_placeholder=fps_placeholder,
            progress_placeholder=progress_placeholder,
            action_chart=action_chart,
            rep_placeholder=rep_placeholder,
            detection_placeholder=detection_placeholder,
            input_source=input_source,
        )


def export_video_results(results: Dict, format: str):
    """导出视频检测结果."""
    if format == "json":
        json_str = json.dumps(results, indent=2, ensure_ascii=False)
        st.download_button(
            label="下载 JSON 文件",
            data=json_str,
            file_name="video_detection_results.json",
            mime="application/json",
        )
    elif format == "csv":
        lines = ["帧号,时间戳,动作,置信度"]
        for frame in results.get("frames", []):
            for action in frame.get("actions", []):
                lines.append(
                    f"{frame['frame_number']},{frame['timestamp']},"
                    f"{get_action_name(action['action'])},{action['confidence']}"
                )
        csv_str = "\n".join(lines)
        st.download_button(
            label="下载 CSV 文件",
            data=csv_str,
            file_name="video_detection_results.csv",
            mime="text/csv",
        )


def run_video_processing(
    model_path: str,
    source,
    confidence_threshold: float,
    target_fps: int,
    classifier_type: str,
    video_placeholder,
    fps_placeholder,
    progress_placeholder,
    action_chart,
    rep_placeholder,
    detection_placeholder,
    input_source: str,
):
    """视频处理主循环."""
    try:
        config = get_config()
        config.pose.model_path = model_path
        config.pose.confidence_threshold = confidence_threshold

        with st.spinner("正在加载模型，请稍候..."):
            detector = PoseDetector(config.pose)
            detector.warmup()

        tracker = MultiPersonTracker(config.tracking)
        smoother = KeypointSmoother()
        overlay = PoseOverlay()
        classifier = create_classifier(classifier_type)
        feature_extractor = FeatureExtractor()
        window_buffer = SlidingWindowBuffer(default_window_size=32)

        total_frames = 0
        temp_file = None

        if isinstance(source, int):
            cap = cv2.VideoCapture(source)
        elif isinstance(source, str) and source.startswith("rtsp://"):
            cap = cv2.VideoCapture(source)
        else:
            if source is not None:
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                temp_file.write(source.read())
                temp_file.close()
                cap = cv2.VideoCapture(temp_file.name)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            else:
                st.error("请上传视频文件")
                return

        if not cap.isOpened():
            st.error("无法打开视频源")
            return

        frame_time = 1.0 / target_fps
        frame_count = 0
        start_time = time.time()

        video_results = {
            "filename": getattr(source, "name", "camera"),
            "total_frames": total_frames,
            "fps": cap.get(cv2.CAP_PROP_FPS) or target_fps,
            "frames": [],
            "action_counts": {},
        }

        progress_bar = None
        if total_frames > 0:
            progress_bar = st.progress(0)

        while st.session_state.running and cap.isOpened():
            loop_start = time.time()

            ret, frame = cap.read()
            if not ret:
                if input_source == "视频文件":
                    st.session_state.running = False
                    st.session_state.stats.end_session()
                    st.session_state.video_results = video_results
                    st.success("视频处理完成！")
                break

            pose_results = detector.infer(frame)

            detections = [
                {
                    "bbox": p.bbox,
                    "confidence": p.confidence,
                    "keypoints": p.keypoints,
                }
                for p in pose_results
            ]
            tracks = tracker.update(detections)

            action_labels = []
            frame_actions = []
            for track_id, track in tracks.items():
                if track.keypoints is None:
                    continue

                kp_array = np.array([[kp.x, kp.y, kp.confidence] for kp in track.keypoints])
                smoothed_kp = smoother.smooth(track_id, kp_array)

                is_ready, sequence = window_buffer.update(track_id, smoothed_kp, time.time())

                if is_ready and sequence is not None:
                    features = feature_extractor.extract_sequence_features(sequence)
                    action, confidence = classifier.predict(features)

                    joint_angles = feature_extractor.compute_joint_angles(smoothed_kp)
                    st.session_state.stats.update(
                        track_id=track_id,
                        action=action,
                        confidence=confidence,
                        timestamp=time.time(),
                        joint_angles=joint_angles,
                    )

                    action_labels.append((action, confidence))
                    frame_actions.append({
                        "track_id": track_id,
                        "action": action,
                        "confidence": confidence,
                    })

                    video_results["action_counts"][action] = (
                        video_results["action_counts"].get(action, 0) + 1
                    )

                for pose in pose_results:
                    if abs(pose.bbox[0] - track.bbox[0]) < 10:
                        pose.person_id = track_id

            if len(video_results["frames"]) < 10000:
                video_results["frames"].append({
                    "frame_number": frame_count,
                    "timestamp": frame_count / (cap.get(cv2.CAP_PROP_FPS) or 25),
                    "actions": frame_actions,
                })

            frame_with_overlay = overlay.draw(frame, pose_results, action_labels)

            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            frame_with_overlay = overlay.draw_fps(frame_with_overlay, fps)

            video_placeholder.image(
                cv2.cvtColor(frame_with_overlay, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )
            fps_placeholder.metric("帧率 (FPS)", f"{fps:.1f}")

            if progress_bar and total_frames > 0:
                progress = min(frame_count / total_frames, 1.0)
                progress_bar.progress(progress)
                progress_placeholder.text(f"帧进度: {frame_count} / {total_frames} ({progress*100:.1f}%)")

            update_stats_display(
                action_chart=action_chart,
                rep_placeholder=rep_placeholder,
                detection_placeholder=detection_placeholder,
                stats=st.session_state.stats,
                tracks=tracks,
            )

            elapsed_time = time.time() - loop_start
            if elapsed_time < frame_time:
                time.sleep(frame_time - elapsed_time)

            frame_count += 1

        cap.release()

        if temp_file:
            try:
                Path(temp_file.name).unlink()
            except:
                pass

    except Exception as e:
        st.error(f"发生错误: {e}")
        import traceback
        st.code(traceback.format_exc())


def update_stats_display(
    action_chart,
    rep_placeholder,
    detection_placeholder,
    stats: StatisticsAggregator,
    tracks: Dict,
):
    """更新统计数据显示."""
    import pandas as pd

    global_stats = stats.get_global_stats()

    # 动作分布图（中文标签）
    durations = global_stats["action_durations"]
    if durations:
        df = pd.DataFrame({
            "动作": [get_action_name(k) for k in durations.keys()],
            "时长 (秒)": list(durations.values()),
        })
        action_chart.bar_chart(df.set_index("动作"))

    # 动作次数
    reps = global_stats["action_repetitions"]
    if reps:
        rep_text = "\n".join([f"**{get_action_name(k)}**: {v} 次" for k, v in reps.items()])
        rep_placeholder.markdown(rep_text)
    else:
        rep_placeholder.info("暂无动作计数")

    # 当前检测
    if tracks:
        det_text = "\n".join([
            f"人员 {tid}: 跟踪中"
            for tid, track in tracks.items()
        ])
        detection_placeholder.markdown(det_text)
    else:
        detection_placeholder.info("未检测到人员")


if __name__ == "__main__":
    main()
