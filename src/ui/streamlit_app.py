"""Streamlit demo application for pose action recognition."""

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

# Add src to path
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


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Pose Action Recognition",
        page_icon="🏃",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Setup logging
    setup_logging("INFO")

    # Title
    st.title("🏃 Real-time Pose Action Recognition")
    st.markdown("Human pose estimation and action recognition system using YOLO")

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Model selection
        model_path = st.text_input(
            "Model Path",
            value="yolo11n-pose.pt",
            help="Path to YOLO pose model (.pt, .onnx, .engine)",
        )

        # Input source
        input_source = st.selectbox(
            "Input Source",
            options=["Camera", "Video File", "RTSP Stream"],
            index=0,
        )

        if input_source == "Camera":
            camera_id = st.number_input("Camera ID", value=0, min_value=0)
            source = camera_id
        elif input_source == "Video File":
            uploaded_file = st.file_uploader(
                "Upload Video",
                type=["mp4", "avi", "mov", "mkv", "webm"],
                help="Supported formats: MP4, AVI, MOV, MKV, WEBM (max 500MB)"
            )
            source = uploaded_file
        else:
            rtsp_url = st.text_input("RTSP URL", value="rtsp://")
            source = rtsp_url

        # Processing settings
        st.subheader("Processing Settings")
        confidence_threshold = st.slider(
            "Detection Confidence",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )
        target_fps = st.slider("Target FPS", min_value=5, max_value=30, value=15)

        # Classifier settings
        st.subheader("Classifier Settings")
        classifier_type = st.selectbox(
            "Classifier Type",
            options=["ensemble", "rule", "tcn"],
            index=0,
        )

        # Export settings
        st.subheader("Export")
        export_format = st.selectbox("Export Format", ["JSON", "CSV", "HTML"])
        if st.button("Export Report", type="primary"):
            if "stats" in st.session_state and st.session_state.stats:
                exporter = ReportExporter()
                paths = exporter.export_all(st.session_state.stats, formats=[export_format.lower()])
                st.success(f"Exported to: {list(paths.values())}")
            else:
                st.warning("No session data to export")

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("📹 Video Feed")
        video_placeholder = st.empty()
        fps_placeholder = st.empty()
        progress_placeholder = st.empty()

    with col2:
        st.header("📊 Statistics")

        # Action distribution chart
        action_chart = st.empty()

        # Repetition counts
        st.subheader("Repetitions")
        rep_placeholder = st.empty()

        # Current detections
        st.subheader("Current Detections")
        detection_placeholder = st.empty()

    # Control buttons
    col_start, col_stop, col_reset = st.columns(3)
    with col_start:
        start_button = st.button("▶️ Start", type="primary")
    with col_stop:
        stop_button = st.button("⏹️ Stop")
    with col_reset:
        reset_button = st.button("🔄 Reset Stats")

    # Initialize session state
    if "running" not in st.session_state:
        st.session_state.running = False
    if "stats" not in st.session_state:
        st.session_state.stats = StatisticsAggregator(fps=target_fps)
    if "video_results" not in st.session_state:
        st.session_state.video_results = None

    # Handle button clicks
    if start_button:
        st.session_state.running = True
        st.session_state.stats.start_session()

    if stop_button:
        st.session_state.running = False
        st.session_state.stats.end_session()

    if reset_button:
        st.session_state.stats = StatisticsAggregator(fps=target_fps)
        st.session_state.video_results = None

    # Export video results button
    if st.session_state.video_results:
        st.subheader("📥 Export Video Results")
        col_json, col_csv = st.columns(2)
        with col_json:
            if st.button("Export JSON"):
                export_video_results(st.session_state.video_results, "json")
        with col_csv:
            if st.button("Export CSV"):
                export_video_results(st.session_state.video_results, "csv")

    # Run video processing
    if st.session_state.running:
        run_video_processing(
            model_path=model_path,
            source=source if input_source != "Camera" else camera_id,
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
    """Export video detection results to file."""
    if format == "json":
        json_str = json.dumps(results, indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name="video_detection_results.json",
            mime="application/json",
        )
    elif format == "csv":
        # Create CSV from frame results
        lines = ["frame_number,timestamp,action,confidence"]
        for frame in results.get("frames", []):
            for action in frame.get("actions", []):
                lines.append(
                    f"{frame['frame_number']},{frame['timestamp']},{action['action']},{action['confidence']}"
                )
        csv_str = "\n".join(lines)
        st.download_button(
            label="Download CSV",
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
    """Run video processing loop."""
    try:
        # Initialize components
        config = get_config()
        config.pose.model_path = model_path
        config.pose.confidence_threshold = confidence_threshold

        with st.spinner("Loading model..."):
            detector = PoseDetector(config.pose)
            detector.warmup()

        tracker = MultiPersonTracker(config.tracking)
        smoother = KeypointSmoother()
        overlay = PoseOverlay()
        classifier = create_classifier(classifier_type)
        feature_extractor = FeatureExtractor()
        window_buffer = SlidingWindowBuffer(default_window_size=32)

        # Open video source
        total_frames = 0
        temp_file = None

        if isinstance(source, int):
            cap = cv2.VideoCapture(source)
        elif isinstance(source, str) and source.startswith("rtsp://"):
            cap = cv2.VideoCapture(source)
        else:
            # Handle uploaded file
            if source is not None:
                # Save to temp file for video processing
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                temp_file.write(source.read())
                temp_file.close()
                cap = cv2.VideoCapture(temp_file.name)

                # Get total frames for progress
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            else:
                st.error("Please upload a video file")
                return

        if not cap.isOpened():
            st.error("Failed to open video source")
            return

        frame_time = 1.0 / target_fps
        frame_count = 0
        start_time = time.time()

        # Video results storage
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
                # End of video - stop processing
                if input_source == "Video File":
                    st.session_state.running = False
                    st.session_state.stats.end_session()
                    st.session_state.video_results = video_results
                    st.success("Video processing completed!")
                break

            # Run pose detection
            pose_results = detector.infer(frame)

            # Update tracking
            detections = [
                {
                    "bbox": p.bbox,
                    "confidence": p.confidence,
                    "keypoints": p.keypoints,
                }
                for p in pose_results
            ]
            tracks = tracker.update(detections)

            # Process each tracked person
            action_labels = []
            frame_actions = []
            for track_id, track in tracks.items():
                if track.keypoints is None:
                    continue

                # Smooth keypoints
                kp_array = np.array([[kp.x, kp.y, kp.confidence] for kp in track.keypoints])
                smoothed_kp = smoother.smooth(track_id, kp_array)

                # Update window buffer
                is_ready, sequence = window_buffer.update(track_id, smoothed_kp, time.time())

                # Classify action if window is ready
                if is_ready and sequence is not None:
                    features = feature_extractor.extract_sequence_features(sequence)
                    action, confidence = classifier.predict(features)

                    # Update statistics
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

                    # Update action counts
                    video_results["action_counts"][action] = (
                        video_results["action_counts"].get(action, 0) + 1
                    )

                # Update pose result with track ID
                for pose in pose_results:
                    if abs(pose.bbox[0] - track.bbox[0]) < 10:
                        pose.person_id = track_id

            # Store frame results (limit to avoid memory issues)
            if len(video_results["frames"]) < 10000:
                video_results["frames"].append({
                    "frame_number": frame_count,
                    "timestamp": frame_count / (cap.get(cv2.CAP_PROP_FPS) or 25),
                    "actions": frame_actions,
                })

            # Draw overlay
            frame_with_overlay = overlay.draw(frame, pose_results, action_labels)

            # Draw FPS
            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0
            frame_with_overlay = overlay.draw_fps(frame_with_overlay, fps)

            # Update display
            video_placeholder.image(
                cv2.cvtColor(frame_with_overlay, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )
            fps_placeholder.metric("FPS", f"{fps:.1f}")

            # Update progress for video files
            if progress_bar and total_frames > 0:
                progress = min(frame_count / total_frames, 1.0)
                progress_bar.progress(progress)
                progress_placeholder.text(f"Frame {frame_count} / {total_frames} ({progress*100:.1f}%)")

            # Update statistics display
            update_stats_display(
                action_chart=action_chart,
                rep_placeholder=rep_placeholder,
                detection_placeholder=detection_placeholder,
                stats=st.session_state.stats,
                tracks=tracks,
            )

            # Control frame rate
            elapsed_time = time.time() - loop_start
            if elapsed_time < frame_time:
                time.sleep(frame_time - elapsed_time)

            frame_count += 1

        cap.release()

        # Cleanup temp file
        if temp_file:
            try:
                Path(temp_file.name).unlink()
            except:
                pass

    except Exception as e:
        st.error(f"Error: {e}")
        import traceback
        st.code(traceback.format_exc())


def update_stats_display(
    action_chart,
    rep_placeholder,
    detection_placeholder,
    stats: StatisticsAggregator,
    tracks: Dict,
):
    """Update statistics display in UI."""
    import pandas as pd

    # Get global stats
    global_stats = stats.get_global_stats()

    # Action distribution
    durations = global_stats["action_durations"]
    if durations:
        df = pd.DataFrame({
            "Action": list(durations.keys()),
            "Duration (s)": list(durations.values()),
        })
        action_chart.bar_chart(df.set_index("Action"))

    # Repetition counts
    reps = global_stats["action_repetitions"]
    if reps:
        rep_text = "\n".join([f"**{k}**: {v}" for k, v in reps.items()])
        rep_placeholder.markdown(rep_text)
    else:
        rep_placeholder.info("No repetitions counted yet")

    # Current detections
    if tracks:
        det_text = "\n".join([
            f"ID {tid}: {track.state}"
            for tid, track in tracks.items()
        ])
        detection_placeholder.markdown(det_text)
    else:
        detection_placeholder.info("No detections")


if __name__ == "__main__":
    main()