"""
姿态识别演示脚本 - 支持视频文件上传和预览
"""

import os
import sys
from pathlib import Path
import tempfile
import time
import json
import csv
import base64
import threading
import subprocess
import html
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "src"))

import cv2
import numpy as np
from flask import Flask, render_template_string, request, redirect, url_for, flash, send_file, jsonify
from werkzeug.utils import secure_filename

from action.classifier import create_classifier
from action.definitions import get_action_classes
from action.features import FeatureExtractor
from action.window import SlidingWindowBuffer
from vision.tracker import KeypointSmoother

# 创建 Flask 应用
app = Flask(__name__)
app.secret_key = 'pose_action_mvp_secret_key'
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['PROCESSED_FOLDER'] = os.path.join(tempfile.gettempdir(), 'pose_processed')
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# COCO-17 关键点定义
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# 骨架连接
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # 头部
    (5, 6),  # 肩膀
    (5, 7), (7, 9),  # 左臂
    (6, 8), (8, 10),  # 右臂
    (5, 11), (6, 12),  # 躯干
    (11, 12),  # 臀部
    (11, 13), (13, 15),  # 左腿
    (12, 14), (14, 16),  # 右腿
]

# 骨架颜色
SKELETON_COLORS = [
    (255, 0, 0), (255, 0, 0), (255, 0, 0), (255, 0, 0),  # 头部-蓝色
    (0, 255, 0),  # 肩膀-绿色
    (0, 255, 255), (0, 255, 255),  # 左臂-黄色
    (255, 255, 0), (255, 255, 0),  # 右臂-青色
    (255, 0, 255), (255, 0, 255),  # 躯干-紫色
    (255, 0, 255),  # 臀部
    (0, 165, 255), (0, 165, 255),  # 左腿-橙色
    (255, 165, 0), (255, 165, 0),  # 右腿-蓝色
]

# 默认 8 类动作，另保留采集/无人状态用于运行提示。
ACTION_CLASSES = get_action_classes()
STATUS_ACTIONS = ["collecting/采集中", "none"]
DISPLAY_ACTIONS = ACTION_CLASSES + STATUS_ACTIONS
ACTION_DISPLAY_NAMES = {
    "standing/walking": "站立/行走",
    "running": "跑步",
    "jumping": "跳跃",
    "squatting": "深蹲",
    "lunging": "弓步",
    "push-ups": "俯卧撑",
    "sit-ups": "仰卧起坐",
    "arm_swinging": "挥臂",
    "collecting/采集中": "采集中",
    "none": "未检测到人体",
    "waiting": "等待检测",
    "processed_video_ready": "已生成处理视频",
}
ACTION_OVERLAY_NAMES = {
    "standing/walking": "standing/walking",
    "running": "running",
    "jumping": "jumping",
    "squatting": "squatting",
    "lunging": "lunging",
    "push-ups": "push-ups",
    "sit-ups": "sit-ups",
    "arm_swinging": "arm swinging",
    "collecting/采集中": "collecting",
    "none": "none",
    "waiting": "waiting",
    "processed_video_ready": "processed video ready",
}

ACTION_COLORS = {
    "standing/walking": "#4CAF50",
    "running": "#F44336",
    "jumping": "#FF9800",
    "squatting": "#2196F3",
    "lunging": "#9C27B0",
    "push-ups": "#00BCD4",
    "sit-ups": "#FF5722",
    "arm_swinging": "#795548",
    "collecting/采集中": "#607D8B",
    "none": "#9E9E9E",
    "waiting": "#9E9E9E",
    "processed_video_ready": "#00BCD4",
}

# 全局状态
current_video_path = None
processed_video_path = None
processing_stats = {
    'total_frames': 0,
    'processed_frames': 0,
    'action_counts': {action: 0 for action in DISPLAY_ACTIONS},
    'action_durations': {action: 0.0 for action in DISPLAY_ACTIONS},
    'is_processing': False,
    'current_action': 'none',
    'fps': 25.0,
    'duration': 0.0
}
camera_detector = None
camera_detector_error = None
camera_detector_lock = threading.Lock()
camera_stats = {
    'frames': 0,
    'person_count': 0,
    'action_counts': {action: 0 for action in DISPLAY_ACTIONS},
    'current_action': 'waiting',
    'last_latency_ms': 0.0
}
video_action_runtime = None
camera_action_runtime = None


class ActionRecognitionRuntime:
    """基于现有关键点窗口和规则分类器的轻量动作识别运行态。"""

    def __init__(self, default_window_size=32):
        self.feature_extractor = FeatureExtractor()
        self.window_buffer = SlidingWindowBuffer(default_window_size=default_window_size)
        self.smoother = KeypointSmoother()
        self.classifier = create_classifier("rule")
        self.last_actions = {}

    def reset(self):
        self.window_buffer.clear()
        self.smoother.reset()
        self.last_actions.clear()

    def predict(self, track_id, pose, frame_shape, timestamp, fps):
        keypoints = np.array(
            [[kp.x, kp.y, kp.confidence] for kp in pose.keypoints],
            dtype=np.float32,
        )
        smoothed_keypoints = self.smoother.smooth(track_id, keypoints)
        is_ready, sequence = self.window_buffer.update(track_id, smoothed_keypoints, timestamp)

        if not is_ready or sequence is None:
            last_action = self.last_actions.get(track_id)
            if last_action:
                return last_action["action"], last_action["confidence"]
            return "collecting/采集中", float(pose.confidence)

        features = self.feature_extractor.extract_sequence_features(
            sequence,
            image_size=(frame_shape[1], frame_shape[0]),
            fps=fps,
        )
        action, confidence = self.classifier.predict(features)
        self.last_actions[track_id] = {
            "action": action,
            "confidence": float(confidence),
        }
        return action, float(confidence)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def create_action_counts():
    """创建包含 8 类动作和运行状态的计数字典，确保右侧卡片固定展示。"""
    return {action: 0 for action in DISPLAY_ACTIONS}


def get_action_display_name(action):
    """获取动作中文显示名。"""
    return ACTION_DISPLAY_NAMES.get(action, action)


def get_action_overlay_name(action):
    """获取 OpenCV 可安全绘制的英文动作名，避免中文被渲染成问号。"""
    return ACTION_OVERLAY_NAMES.get(action, action)


def build_action_summary(action_counts):
    """构建右侧动作统计摘要，只统计默认 8 类动作占比。"""
    total_recognized = sum(action_counts.get(action, 0) for action in ACTION_CLASSES)
    summary = []
    for action in ACTION_CLASSES:
        count = action_counts.get(action, 0)
        percentage = (count / total_recognized * 100) if total_recognized > 0 else 0.0
        summary.append({
            "action": action,
            "label": get_action_display_name(action),
            "count": count,
            "percentage": percentage,
            "color": ACTION_COLORS.get(action, "#808080"),
        })
    return summary


def get_panel_current_action():
    """获取右侧面板当前动作，服务重启后用已有统计里的最高频动作兜底。"""
    current_action = processing_stats.get('current_action', 'none')
    if current_action in ACTION_CLASSES or current_action == 'collecting/采集中':
        return current_action

    counts = processing_stats.get('action_counts', {})
    recognized = {
        action: counts.get(action, 0)
        for action in ACTION_CLASSES
        if counts.get(action, 0) > 0
    }
    if recognized:
        return max(recognized, key=recognized.get)
    if get_available_processed_video_path():
        return "processed_video_ready"
    return current_action


def get_processed_metadata_path(video_path):
    """获取处理后视频对应的统计元数据路径。"""
    return f"{video_path}.json"


def save_processed_metadata(video_path):
    """保存处理结果统计，供服务重启后恢复右侧面板状态。"""
    metadata = {
        "current_action": processing_stats.get('current_action', 'none'),
        "action_counts": processing_stats.get('action_counts', create_action_counts()),
        "action_durations": processing_stats.get('action_durations', {}),
        "total_frames": processing_stats.get('total_frames', 0),
        "processed_frames": processing_stats.get('processed_frames', 0),
        "fps": processing_stats.get('fps', 25.0),
        "duration": processing_stats.get('duration', 0.0),
    }
    with open(get_processed_metadata_path(video_path), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def load_processed_metadata(video_path):
    """从处理结果元数据恢复右侧统计状态。"""
    metadata_path = get_processed_metadata_path(video_path)
    if not os.path.exists(metadata_path):
        return False

    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    counts = create_action_counts()
    counts.update(metadata.get("action_counts", {}))
    durations = {action: 0.0 for action in DISPLAY_ACTIONS}
    durations.update(metadata.get("action_durations", {}))
    processing_stats['current_action'] = metadata.get("current_action", "none")
    processing_stats['action_counts'] = counts
    processing_stats['action_durations'] = durations
    processing_stats['total_frames'] = int(metadata.get("total_frames", 0))
    processing_stats['processed_frames'] = int(metadata.get("processed_frames", 0))
    processing_stats['fps'] = float(metadata.get("fps", 25.0))
    processing_stats['duration'] = float(metadata.get("duration", 0.0))
    return True


def get_available_processed_video_path():
    """获取当前可播放的处理后视频，内存状态丢失时回退到最新文件。"""
    if processed_video_path and os.path.exists(processed_video_path):
        load_processed_metadata(processed_video_path)
        return processed_video_path

    processed_dir = app.config['PROCESSED_FOLDER']
    try:
        candidates = [
            os.path.join(processed_dir, name)
            for name in os.listdir(processed_dir)
            if name.endswith('.mp4')
        ]
    except FileNotFoundError:
        return None

    if not candidates:
        return None
    latest = max(candidates, key=os.path.getmtime)
    load_processed_metadata(latest)
    return latest


def get_camera_detector():
    """懒加载真实 YOLO Pose 检测器，避免页面启动时阻塞。"""
    global camera_detector, camera_detector_error

    if camera_detector is not None:
        return camera_detector
    if camera_detector_error:
        raise RuntimeError(camera_detector_error)

    with camera_detector_lock:
        if camera_detector is not None:
            return camera_detector

        try:
            from config import get_config
            from vision.pose_infer import PoseDetector

            config = get_config()
            model_path = Path(__file__).parent / "src" / "yolo11n-pose.pt"
            config.pose.model_path = str(model_path)
            camera_detector = PoseDetector(config.pose)
            return camera_detector
        except Exception as exc:
            camera_detector_error = f"摄像头检测模型加载失败: {exc}"
            raise RuntimeError(camera_detector_error) from exc


def pose_result_to_dict(pose):
    """将 PoseResult 转成前端可消费的 JSON 数据。"""
    return {
        "bbox": [float(v) for v in pose.bbox],
        "confidence": float(pose.confidence),
        "keypoints": [
            {
                "name": KEYPOINT_NAMES[idx] if idx < len(KEYPOINT_NAMES) else f"keypoint_{idx}",
                "x": float(kp.x),
                "y": float(kp.y),
                "confidence": float(kp.confidence),
            }
            for idx, kp in enumerate(pose.keypoints)
        ],
    }


def classify_pose_actions(pose_results, frame, frame_idx, fps, runtime):
    """对当前帧每个人体姿态输出动作标签，窗口未就绪时返回采集状态。"""
    if not pose_results:
        return "none", 0.0, []

    timestamp = frame_idx / fps if fps > 0 else float(frame_idx)
    action_labels = []
    for track_id, pose in enumerate(pose_results, start=1):
        action, confidence = runtime.predict(
            track_id=track_id,
            pose=pose,
            frame_shape=frame.shape,
            timestamp=timestamp,
            fps=fps,
        )
        action_labels.append((action, confidence))

    primary_action, primary_confidence = action_labels[0]
    return primary_action, primary_confidence, action_labels


def process_video_to_file(input_path, output_path):
    """处理视频并保存到文件"""
    global processing_stats, video_action_runtime

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return False, "Cannot open video file"

    # 获取视频属性
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 重置统计
    processing_stats['total_frames'] = total_frames
    processing_stats['processed_frames'] = 0
    processing_stats['action_counts'] = create_action_counts()
    processing_stats['action_durations'] = {action: 0.0 for action in DISPLAY_ACTIONS}
    processing_stats['fps'] = fps
    processing_stats['duration'] = total_frames / fps if fps > 0 else 0
    processing_stats['is_processing'] = True
    processing_stats['current_action'] = 'collecting/采集中'
    video_action_runtime = ActionRecognitionRuntime()

    temp_output_path = f"{output_path}.raw.avi"
    if os.path.exists(temp_output_path):
        os.unlink(temp_output_path)
    if os.path.exists(output_path):
        os.unlink(output_path)

    # 先写 MJPG/AVI，最后用 ffmpeg 封装为浏览器兼容的 H.264 MP4。
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        processing_stats['is_processing'] = False
        return False, "Cannot create processed video writer"

    try:
        detector = get_camera_detector()
    except Exception as exc:
        cap.release()
        out.release()
        processing_stats['is_processing'] = False
        if os.path.exists(temp_output_path):
            os.unlink(temp_output_path)
        return False, str(exc)

    frame_idx = 0
    action_counts = create_action_counts()
    action_durations = {action: 0.0 for action in DISPLAY_ACTIONS}
    frame_duration = 1.0 / fps if fps > 0 else 0.0

    from vision.overlay import PoseOverlay
    overlay_drawer = PoseOverlay()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pose_results = detector.infer(frame)
        action, confidence, action_labels = classify_pose_actions(
            pose_results,
            frame,
            frame_idx,
            fps,
            video_action_runtime,
        )
        if pose_results:
            overlay_action_labels = [
                (get_action_overlay_name(label_action), label_confidence)
                for label_action, label_confidence in action_labels
            ]
            frame = overlay_drawer.draw(
                frame,
                pose_results,
                overlay_action_labels,
            )
        else:
            cv2.putText(frame, "No person detected", (20, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # 更新统计
        action_counts[action] = action_counts.get(action, 0) + 1
        action_durations[action] = action_durations.get(action, 0.0) + frame_duration
        processing_stats['current_action'] = action

        # 绘制信息面板
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 文字信息
        cv2.putText(frame, f"Status: {get_action_overlay_name(action)}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Frame: {frame_idx+1}/{total_frames}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # 绘制进度条
        progress = (frame_idx + 1) / total_frames
        bar_width = width - 40
        cv2.rectangle(frame, (20, height - 40), (20 + int(bar_width * progress), height - 25), (0, 255, 0), -1)
        cv2.rectangle(frame, (20, height - 40), (20 + bar_width, height - 25), (255, 255, 255), 1)

        out.write(frame)

        processing_stats['processed_frames'] = frame_idx + 1
        frame_idx += 1

    cap.release()
    out.release()

    processing_stats['action_counts'] = action_counts
    processing_stats['action_durations'] = action_durations
    processing_stats['is_processing'] = False

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                temp_output_path,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                output_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        if os.path.exists(output_path):
            os.unlink(output_path)
        message = getattr(exc, "stderr", "") or str(exc)
        return False, f"Failed to encode browser-compatible MP4: {message}"
    finally:
        if os.path.exists(temp_output_path):
            os.unlink(temp_output_path)

    save_processed_metadata(output_path)
    return True, "Processing completed"


# HTML 模板
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>人体姿态识别系统</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        :root {
            --bg: #09111f;
            --panel: rgba(14, 24, 42, 0.82);
            --panel-strong: rgba(18, 31, 54, 0.94);
            --line: rgba(148, 163, 184, 0.18);
            --muted: #94a3b8;
            --text: #eef6ff;
            --cyan: #20d3ff;
            --blue: #3b82f6;
            --green: #22c55e;
        }
        body {
            font-family: Inter, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
            background:
                radial-gradient(circle at 20% 0%, rgba(32, 211, 255, 0.14), transparent 28%),
                radial-gradient(circle at 86% 12%, rgba(59, 130, 246, 0.16), transparent 30%),
                linear-gradient(135deg, #08111f 0%, #111827 48%, #101827 100%);
            min-height: 100vh;
            color: var(--text);
        }
        .container { max-width: 1440px; margin: 0 auto; padding: 28px; }
        header {
            text-align: left;
            padding: 28px 32px;
            margin-bottom: 22px;
            border: 1px solid var(--line);
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(15, 35, 58, 0.72));
            box-shadow: 0 18px 60px rgba(0, 0, 0, 0.32);
        }
        header h1 {
            font-size: 2.4em;
            line-height: 1.1;
            letter-spacing: 0;
            background: linear-gradient(90deg, #f8fbff, var(--cyan));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        header p { color: var(--muted); margin-top: 12px; font-size: 1em; }

        /* 上传区域 */
        .upload-section {
            background: var(--panel);
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 22px;
            border: 1px dashed rgba(32, 211, 255, 0.32);
            text-align: center;
            transition: all 0.3s;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.18);
        }
        .upload-section:hover { border-color: var(--cyan); background: rgba(14, 32, 55, 0.9); }
        .upload-section h3 { color: var(--cyan); margin-bottom: 15px; }
        .upload-section p { color: var(--muted); margin-bottom: 20px; }

        .file-input-wrapper {
            position: relative;
            display: inline-block;
        }
        .file-input-wrapper input[type="file"] {
            position: absolute;
            left: 0;
            top: 0;
            opacity: 0;
            cursor: pointer;
            width: 100%;
            height: 100%;
        }
        .btn {
            padding: 12px 30px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.3s;
            display: inline-block;
            margin: 5px;
            text-decoration: none;
            font-weight: 700;
        }
        .btn-primary {
            background: linear-gradient(90deg, var(--cyan), var(--blue));
            color: white;
            box-shadow: 0 12px 28px rgba(32, 211, 255, 0.2);
        }
        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(0, 210, 255, 0.4);
        }
        .btn-secondary {
            background: rgba(148, 163, 184, 0.14);
            color: white;
            border: 1px solid var(--line);
        }
        .btn-secondary:hover { background: rgba(148, 163, 184, 0.22); }
        .btn-danger { background: #f44336; color: white; }
        .btn-success { background: var(--green); color: white; }

        /* 主内容 */
        .main-content {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 22px;
        }

        /* 视频区域 */
        .video-section {
            background: var(--panel-strong);
            border: 1px solid var(--line);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
        }
        .video-header {
            padding: 16px 20px;
            background: rgba(8, 17, 31, 0.72);
            border-bottom: 1px solid var(--line);
        }
        .video-header h3 { color: var(--cyan); font-size: 1.08em; }
        .video-container {
            width: 100%;
            background: #000;
            display: flex;
            align-items: center;
            justify-content: center;
            min-height: 400px;
        }
        .video-container video {
            width: 100%;
            max-height: 500px;
            object-fit: contain;
        }
        .video-placeholder {
            text-align: center;
            color: #555;
            padding: 100px 20px;
        }
        .video-placeholder .icon { font-size: 80px; margin-bottom: 20px; }

        /* 进度条 */
        .progress-section {
            padding: 15px 20px;
            background: rgba(8, 17, 31, 0.62);
        }
        .progress-bar {
            width: 100%;
            height: 8px;
            background: rgba(148, 163, 184, 0.18);
            border-radius: 4px;
            overflow: hidden;
        }
        .progress-bar .fill {
            height: 100%;
            background: linear-gradient(90deg, var(--cyan), var(--blue));
            transition: width 0.3s;
        }
        .progress-text {
            display: flex;
            justify-content: space-between;
            margin-top: 8px;
            font-size: 12px;
            color: var(--muted);
        }

        /* 姿势统计面板 */
        .stats-panel {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 20px;
            backdrop-filter: blur(10px);
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.24);
        }
        .stats-panel h3 {
            color: var(--cyan);
            margin-bottom: 15px;
            font-size: 1.1em;
            border-bottom: 1px solid var(--line);
            padding-bottom: 10px;
        }

        /* 动作卡片 */
        .action-cards {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
            margin-bottom: 20px;
        }
        .action-card {
            background: rgba(8, 17, 31, 0.58);
            border-radius: 12px;
            padding: 14px;
            text-align: center;
            border-left: 3px solid;
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.04);
        }
        .action-card .count {
            font-size: 1.8em;
            font-weight: bold;
            color: #fff;
        }
        .action-card .label {
            font-size: 0.75em;
            color: var(--muted);
            margin-top: 5px;
        }

        /* 当前动作 */
        .current-action {
            background: linear-gradient(135deg, rgba(32, 211, 255, 0.16), rgba(59, 130, 246, 0.2));
            border: 1px solid rgba(32, 211, 255, 0.22);
            border-radius: 14px;
            padding: 20px;
            text-align: center;
            margin-bottom: 20px;
        }
        .current-action .action-name {
            font-size: 1.5em;
            font-weight: bold;
            color: var(--cyan);
        }
        .current-action .confidence {
            font-size: 0.9em;
            color: var(--muted);
            margin-top: 5px;
        }

        /* 视频信息 */
        .video-info {
            background: rgba(8, 17, 31, 0.58);
            border-radius: 12px;
            padding: 15px;
            margin-bottom: 20px;
        }
        .info-row {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        .info-row:last-child { border-bottom: none; }
        .info-label { color: var(--muted); }
        .info-value { color: var(--cyan); font-weight: bold; }

        /* 按钮 */
        .action-buttons {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .action-buttons .btn { flex: 1; min-width: 120px; }
        .export-menu {
            position: relative;
            flex: 1;
            min-width: 150px;
        }
        .export-menu > .btn {
            width: 100%;
            margin: 5px 0;
        }
        .export-options {
            display: none;
            position: absolute;
            right: 0;
            top: calc(100% + 4px);
            width: 190px;
            padding: 8px;
            border-radius: 12px;
            background: rgba(8, 17, 31, 0.98);
            border: 1px solid var(--line);
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.36);
            z-index: 20;
        }
        .export-menu:hover .export-options,
        .export-menu:focus-within .export-options {
            display: block;
        }
        .export-options a {
            display: block;
            padding: 10px 12px;
            border-radius: 8px;
            color: var(--text);
            text-decoration: none;
            font-size: 14px;
        }
        .export-options a:hover {
            background: rgba(32, 211, 255, 0.14);
            color: var(--cyan);
        }

        .flash-message {
            padding: 10px 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            text-align: center;
        }
        .flash-success { background: rgba(76, 175, 80, 0.2); border: 1px solid #4CAF50; }
        .flash-error { background: rgba(244, 67, 54, 0.2); border: 1px solid #f44336; }
        .flash-info { background: rgba(33, 150, 243, 0.2); border: 1px solid #2196F3; }

        .mode-tabs {
            display: inline-flex;
            gap: 8px;
            padding: 6px;
            margin-bottom: 20px;
            background: rgba(15, 23, 42, 0.74);
            border: 1px solid var(--line);
            border-radius: 12px;
        }
        .mode-tab {
            padding: 10px 18px;
            border: 0;
            border-radius: 7px;
            background: transparent;
            color: #b9c3d4;
            cursor: pointer;
            font-size: 14px;
        }
        .mode-tab.active {
            background: var(--cyan);
            color: #07111f;
            font-weight: 700;
        }
        .mode-panel.hidden { display: none; }
        .camera-section {
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 20px;
        }
        .camera-layout {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
        }
        .camera-stage {
            position: relative;
            min-height: 420px;
            background: #000;
            border-radius: 12px;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        #camera-video, #camera-overlay {
            width: 100%;
            max-height: 560px;
            object-fit: contain;
        }
        #camera-video {
            display: block;
            position: relative;
            z-index: 1;
        }
        #camera-overlay {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            object-fit: contain;
            z-index: 2;
            pointer-events: none;
        }
        #camera-video.hidden, #camera-overlay.hidden, #camera-canvas { display: none; }
        .camera-empty {
            color: #6d7788;
            text-align: center;
            padding: 80px 24px;
        }
        .camera-controls {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 14px;
        }
        .camera-metrics {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
        }
        .metric-card {
            background: rgba(8, 17, 31, 0.58);
            border-radius: 12px;
            padding: 14px;
        }
        .metric-label { color: #8d99aa; font-size: 12px; }
        .metric-value { color: var(--cyan); font-size: 22px; font-weight: 700; margin-top: 6px; }
        .camera-status {
            min-height: 42px;
            margin-top: 14px;
            padding: 12px;
            border-radius: 10px;
            background: rgba(8, 17, 31, 0.58);
            color: #cbd5e1;
        }
        .camera-actions {
            margin-top: 14px;
            color: #cbd5e1;
            line-height: 1.7;
        }

        @media (max-width: 900px) {
            .main-content { grid-template-columns: 1fr; }
            .action-cards { grid-template-columns: repeat(4, 1fr); }
            .camera-layout { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>人体姿态识别系统</h1>
            <p>实时人体姿态检测与动作识别平台</p>
        </header>

        {% with messages = get_flashed_messages() %}
            {% if messages %}
                {% for message in messages %}
                    <div class="flash-message flash-success">{{ message }}</div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        <div class="mode-tabs" role="tablist" aria-label="检测模式">
            <button class="mode-tab active" type="button" data-mode="upload">上传视频</button>
            <button class="mode-tab" type="button" data-mode="camera">摄像头实时检测</button>
        </div>

        <!-- 上传区域 -->
        <div id="upload-panel" class="mode-panel upload-section">
            <h3>📁 上传视频文件进行处理</h3>
            <p>支持格式: MP4, AVI, MOV, MKV, WEBM (最大 500MB)</p>

            <form method="POST" action="{{ url_for('upload_video') }}" enctype="multipart/form-data">
                <div class="file-input-wrapper">
                    <button type="button" class="btn btn-secondary">选择视频文件</button>
                    <input type="file" name="video" accept=".mp4,.avi,.mov,.mkv,.webm" required>
                </div>
                <button type="submit" class="btn btn-primary">📤 上传并处理</button>
            </form>
        </div>

        <div id="camera-panel" class="mode-panel camera-section hidden">
            <div class="camera-layout">
                <div>
                    <div class="camera-stage">
                        <video id="camera-video" class="hidden" autoplay playsinline muted></video>
                        <img id="camera-overlay" class="hidden" alt="摄像头检测叠加画面">
                        <canvas id="camera-canvas"></canvas>
                        <div id="camera-empty" class="camera-empty">
                            <div style="font-size: 64px; margin-bottom: 12px;">📷</div>
                            <p>点击开始后授权摄像头，系统会按帧返回 YOLO Pose 骨架检测结果</p>
                        </div>
                    </div>
                    <div class="camera-controls">
                        <button id="camera-start" type="button" class="btn btn-primary">开始检测</button>
                        <button id="camera-stop" type="button" class="btn btn-danger" disabled>停止</button>
                        <button id="camera-pause" type="button" class="btn btn-secondary" disabled>暂停画面</button>
                    </div>
                </div>
                <div class="stats-panel">
                    <h3>📊 摄像头检测</h3>
                    <div class="camera-metrics">
                        <div class="metric-card">
                            <div class="metric-label">前端 FPS</div>
                            <div id="camera-fps" class="metric-value">0.0</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">检测人数</div>
                            <div id="camera-persons" class="metric-value">0</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">后端耗时</div>
                            <div id="camera-latency" class="metric-value">0ms</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">检测帧数</div>
                            <div id="camera-frames" class="metric-value">0</div>
                        </div>
                    </div>
                    <div class="camera-status" id="camera-status">摄像头未启动</div>
                    <div class="camera-actions" id="camera-actions">动作统计将在检测后显示</div>
                </div>
            </div>
        </div>

        <div id="upload-results" class="main-content">
            <!-- 视频预览区域 -->
            <div class="video-section">
                <div class="video-header">
                    <h3>🎬 视频预览 {% if video_name %}- {{ video_name }}{% endif %}</h3>
                </div>
                <div class="video-container">
                    {% if processed_video %}
                        <video controls autoplay loop>
                            <source src="{{ url_for('serve_processed_video') }}" type="video/mp4">
                            您的浏览器不支持视频播放
                        </video>
                    {% elif processing %}
                        <div class="video-placeholder">
                            <div class="icon">⏳</div>
                            <p>正在处理视频...</p>
                            <p style="margin-top: 10px; color: #00d2ff;">{{ processed_frames }} / {{ total_frames }} 帧</p>
                        </div>
                    {% else %}
                        <div class="video-placeholder">
                            <div class="icon">🎬</div>
                            <p>上传视频文件开始处理</p>
                            <p style="color: #888; margin-top: 10px;">将自动生成带骨架叠加的处理视频</p>
                        </div>
                    {% endif %}
                </div>

                {% if total_frames > 0 %}
                <div class="progress-section">
                    <div class="progress-bar">
                        <div class="fill" style="width: {{ progress_percent }}%"></div>
                    </div>
                    <div class="progress-text">
                        <span>处理进度: {{ processed_frames }} / {{ total_frames }} 帧</span>
                        <span>{{ progress_percent|round(1) }}%</span>
                    </div>
                </div>
                {% endif %}
            </div>

            <!-- 姿势统计面板 -->
            <div class="stats-panel">
                <h3>📊 姿势分析结果</h3>

                <!-- 当前检测 -->
                <div class="current-action">
                    <div style="color: #888; font-size: 0.85em;">当前动作</div>
                    <div class="action-name">{{ current_action_label }}</div>
                    <div class="confidence">{{ current_action }}</div>
                </div>

                <!-- 视频信息 -->
                {% if video_name %}
                <div class="video-info">
                    <div class="info-row">
                        <span class="info-label">视频时长</span>
                        <span class="info-value">{{ video_duration }}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">帧率</span>
                        <span class="info-value">{{ video_fps }} FPS</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">总帧数</span>
                        <span class="info-value">{{ total_frames }}</span>
                    </div>
                    <div class="info-row">
                        <span class="info-label">关键点</span>
                        <span class="info-value">17 (COCO)</span>
                    </div>
                </div>
                {% endif %}

                <!-- 动作统计 -->
                <h3>🎯 动作统计</h3>
                <div class="action-cards">
                    {% for item in action_summary %}
                    <div class="action-card" style="border-color: {{ item.color }}">
                        <div class="count">{{ item.count }}</div>
                        <div class="label">{{ item.label }}</div>
                        <div class="label">{{ item.percentage|round(1) }}%</div>
                    </div>
                    {% endfor %}
                </div>

                <!-- 操作按钮 -->
                <div class="action-buttons">
                    {% if processed_video %}
                    <a href="{{ url_for('download_video') }}" class="btn btn-success">📥 下载处理视频</a>
                    <div class="export-menu">
                        <button type="button" class="btn btn-primary">📊 导出报告 ▾</button>
                        <div class="export-options" role="menu" aria-label="导出报告格式">
                            <a href="{{ url_for('export_results', format='json') }}">导出 JSON</a>
                            <a href="{{ url_for('export_results', format='csv') }}">导出 CSV</a>
                            <a href="{{ url_for('export_results', format='html') }}">导出 HTML</a>
                        </div>
                    </div>
                    <a href="{{ url_for('clear_video') }}" class="btn btn-danger">🗑️ 清除</a>
                    {% endif %}
                </div>
            </div>
        </div>
    </div>

    <script>
        const tabs = document.querySelectorAll('.mode-tab');
        const uploadPanel = document.getElementById('upload-panel');
        const uploadResults = document.getElementById('upload-results');
        const cameraPanel = document.getElementById('camera-panel');
        const cameraVideo = document.getElementById('camera-video');
        const cameraOverlay = document.getElementById('camera-overlay');
        const cameraCanvas = document.getElementById('camera-canvas');
        const cameraEmpty = document.getElementById('camera-empty');
        const startBtn = document.getElementById('camera-start');
        const stopBtn = document.getElementById('camera-stop');
        const pauseBtn = document.getElementById('camera-pause');
        const statusEl = document.getElementById('camera-status');
        const fpsEl = document.getElementById('camera-fps');
        const personsEl = document.getElementById('camera-persons');
        const latencyEl = document.getElementById('camera-latency');
        const framesEl = document.getElementById('camera-frames');
        const actionsEl = document.getElementById('camera-actions');

        let cameraStream = null;
        let cameraTimer = null;
        let sendingFrame = false;
        let cameraStarting = false;
        let paused = false;
        let sentFrames = 0;
        let fpsWindowStart = performance.now();
        const cameraDetectIntervalMs = 400;
        const cameraUploadWidth = 480;

        function setMode(mode) {
            tabs.forEach(tab => tab.classList.toggle('active', tab.dataset.mode === mode));
            uploadPanel.classList.toggle('hidden', mode !== 'upload');
            uploadResults.classList.toggle('hidden', mode !== 'upload');
            cameraPanel.classList.toggle('hidden', mode !== 'camera');
        }

        tabs.forEach(tab => {
            tab.addEventListener('click', () => setMode(tab.dataset.mode));
        });

        function setCameraStatus(message, isError = false) {
            statusEl.textContent = message;
            statusEl.style.border = isError ? '1px solid #f44336' : '1px solid rgba(255,255,255,0.08)';
            statusEl.style.color = isError ? '#ffb4b4' : '#cbd5e1';
        }

        function getCameraErrorMessage(error) {
            if (!window.isSecureContext) {
                return '浏览器要求在 localhost 或 HTTPS 页面中调用摄像头';
            }
            if (!error || !error.name) {
                return error && error.message ? error.message : '未知错误';
            }
            if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
                return '摄像头权限被拒绝，请在浏览器地址栏或系统隐私设置中允许摄像头访问';
            }
            if (error.name === 'NotFoundError' || error.name === 'DevicesNotFoundError') {
                return '没有找到可用摄像头设备';
            }
            if (error.name === 'NotReadableError' || error.name === 'TrackStartError') {
                return '摄像头被其他应用占用，关闭占用摄像头的应用后再试';
            }
            if (error.name === 'SecurityError') {
                return '当前浏览器安全策略阻止摄像头访问，请使用 localhost 或系统浏览器打开';
            }
            return error.message || error.name;
        }

        async function startCamera() {
            if (cameraStarting) {
                return;
            }
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                setCameraStatus('当前浏览器不支持摄像头 API', true);
                return;
            }

            cameraStarting = true;
            startBtn.disabled = true;
            startBtn.textContent = '请求权限中...';
            setCameraStatus('正在请求摄像头权限，请在浏览器弹窗中选择允许');

            try {
                cameraStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' },
                    audio: false
                });
                cameraVideo.srcObject = cameraStream;
                await cameraVideo.play();

                startBtn.disabled = true;
                stopBtn.disabled = false;
                pauseBtn.disabled = false;
                paused = false;
                startBtn.textContent = '检测中';
                pauseBtn.textContent = '暂停画面';
                sentFrames = 0;
                fpsWindowStart = performance.now();
                cameraVideo.classList.remove('hidden');
                cameraOverlay.classList.add('hidden');
                cameraEmpty.style.display = 'none';
                setCameraStatus('摄像头已启动，正在加载模型并检测...');

                cameraTimer = window.setInterval(sendCameraFrame, cameraDetectIntervalMs);
                sendCameraFrame();
            } catch (error) {
                stopCamera({ showStoppedStatus: false });
                setCameraStatus(`摄像头启动失败: ${getCameraErrorMessage(error)}`, true);
            } finally {
                cameraStarting = false;
                if (!cameraStream) {
                    startBtn.disabled = false;
                    startBtn.textContent = '开始检测';
                }
            }
        }

        function stopCamera(options = {}) {
            if (options instanceof Event) {
                options = {};
            }
            if (cameraTimer) {
                window.clearInterval(cameraTimer);
                cameraTimer = null;
            }
            if (cameraStream) {
                cameraStream.getTracks().forEach(track => track.stop());
                cameraStream = null;
            }
            cameraVideo.srcObject = null;
            cameraVideo.classList.add('hidden');
            cameraOverlay.classList.add('hidden');
            cameraEmpty.style.display = 'block';
            startBtn.disabled = false;
            startBtn.textContent = '开始检测';
            stopBtn.disabled = true;
            pauseBtn.disabled = true;
            sendingFrame = false;
            cameraStarting = false;
            paused = false;
            if (options.showStoppedStatus !== false) {
                setCameraStatus('摄像头已停止');
            }
        }

        function togglePause() {
            paused = !paused;
            pauseBtn.textContent = paused ? '继续检测' : '暂停画面';
            setCameraStatus(paused ? '已暂停抽帧检测，摄像头仍保持打开' : '已恢复抽帧检测');
        }

        async function sendCameraFrame() {
            if (!cameraStream || sendingFrame || paused || cameraVideo.readyState < 2) {
                return;
            }
            sendingFrame = true;

            try {
                const sourceWidth = cameraVideo.videoWidth || 640;
                const sourceHeight = cameraVideo.videoHeight || 360;
                const scale = Math.min(1, cameraUploadWidth / sourceWidth);
                const width = Math.round(sourceWidth * scale);
                const height = Math.round(sourceHeight * scale);
                cameraCanvas.width = width;
                cameraCanvas.height = height;
                const ctx = cameraCanvas.getContext('2d');
                ctx.drawImage(cameraVideo, 0, 0, width, height);

                const blob = await new Promise(resolve => cameraCanvas.toBlob(resolve, 'image/jpeg', 0.82));
                if (!blob) {
                    throw new Error('摄像头帧编码失败');
                }

                const formData = new FormData();
                formData.append('frame', blob, 'camera-frame.jpg');
                const response = await fetch('/api/camera/frame', { method: 'POST', body: formData });
                const data = await response.json();

                if (!response.ok || !data.ok) {
                    throw new Error(data.error || '检测接口返回异常');
                }

                sentFrames += 1;
                const elapsed = (performance.now() - fpsWindowStart) / 1000;
                const fps = elapsed > 0 ? sentFrames / elapsed : 0;

                cameraOverlay.src = data.overlay_image;
                cameraOverlay.classList.remove('hidden');
                fpsEl.textContent = fps.toFixed(1);
                personsEl.textContent = data.person_count;
                latencyEl.textContent = `${Math.round(data.latency_ms)}ms`;
                framesEl.textContent = data.frame_count;

                const actionRows = (data.action_summary || [])
                    .map((item) => `<div>${item.label}: ${item.count} (${Number(item.percentage || 0).toFixed(1)}%)</div>`)
                    .join('');
                actionsEl.innerHTML = actionRows || '暂未识别到动作';
                setCameraStatus(`当前动作: ${data.action_label || data.action}，置信度 ${Number(data.action_confidence || 0).toFixed(2)}`);
            } catch (error) {
                setCameraStatus(`检测失败: ${error.message}`, true);
            } finally {
                sendingFrame = false;
            }
        }

        startBtn.addEventListener('click', startCamera);
        stopBtn.addEventListener('click', stopCamera);
        pauseBtn.addEventListener('click', togglePause);
        window.addEventListener('beforeunload', stopCamera);
    </script>

    {% if processing %}
    <script>
        // 自动刷新页面以更新进度
        setTimeout(() => location.reload(), 1000);
    </script>
    {% endif %}
</body>
</html>
"""


@app.route('/')
def index():
    """主页"""
    available_processed_video = get_available_processed_video_path()
    progress_percent = 0
    if processing_stats['total_frames'] > 0:
        progress_percent = (processing_stats['processed_frames'] / processing_stats['total_frames']) * 100

    # 格式化视频时长
    duration_str = "0:00"
    if processing_stats['duration'] > 0:
        mins = int(processing_stats['duration'] // 60)
        secs = int(processing_stats['duration'] % 60)
        duration_str = f"{mins}:{secs:02d}"
    panel_current_action = get_panel_current_action()

    return render_template_string(HTML_TEMPLATE,
        video_name=os.path.basename(current_video_path) if current_video_path else None,
        processed_video=available_processed_video is not None,
        processing=processing_stats['is_processing'],
        processed_frames=processing_stats['processed_frames'],
        total_frames=processing_stats['total_frames'],
        progress_percent=progress_percent,
        current_action=panel_current_action,
        current_action_label=get_action_display_name(panel_current_action),
        video_fps=f"{processing_stats['fps']:.1f}",
        video_duration=duration_str,
        action_counts=processing_stats['action_counts'],
        action_colors=ACTION_COLORS,
        action_summary=build_action_summary(processing_stats['action_counts'])
    )


@app.route('/upload', methods=['POST'])
def upload_video():
    """上传并处理视频"""
    global current_video_path, processed_video_path

    if 'video' not in request.files:
        flash('没有选择文件')
        return redirect(url_for('index'))

    file = request.files['video']
    if file.filename == '':
        flash('没有选择文件')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"input_{filename}")
        file.save(filepath)
        current_video_path = filepath

        # 生成处理后视频路径
        processed_video_path = os.path.join(
            app.config['PROCESSED_FOLDER'],
            f"processed_{os.path.splitext(filename)[0]}.mp4"
        )

        flash(f'视频上传成功: {filename}，正在处理...')

        # 处理视频
        success, message = process_video_to_file(filepath, processed_video_path)

        if success:
            flash(f'处理完成！共处理 {processing_stats["total_frames"]} 帧')
        else:
            processed_video_path = None
            flash(f'处理失败: {message}', 'error')

        return redirect(url_for('index'))
    else:
        flash('不支持的文件格式')
        return redirect(url_for('index'))


@app.route('/processed_video')
def serve_processed_video():
    """提供处理后的视频"""
    available_processed_video = get_available_processed_video_path()
    if available_processed_video:
        return send_file(available_processed_video, mimetype='video/mp4')
    return "No processed video", 404


@app.route('/download')
def download_video():
    """下载处理后的视频"""
    available_processed_video = get_available_processed_video_path()
    if available_processed_video:
        filename = os.path.basename(available_processed_video)
        return send_file(available_processed_video, as_attachment=True, download_name=filename)
    flash('没有可下载的视频')
    return redirect(url_for('index'))


def build_detection_report():
    """构建检测报告数据。"""
    return {
        "export_time": datetime.now().isoformat(),
        "video_info": {
            "filename": os.path.basename(current_video_path) if current_video_path else None,
            "total_frames": processing_stats['total_frames'],
            "fps": processing_stats['fps'],
            "duration_seconds": processing_stats['duration']
        },
        "action_counts": processing_stats['action_counts'],
        "action_durations": processing_stats['action_durations'],
        "action_summary": build_action_summary(processing_stats['action_counts']),
        "keypoint_info": {
            "model": "COCO-17",
            "keypoints": KEYPOINT_NAMES
        }
    }


def export_report_json(report):
    """导出 JSON 报告。"""
    report_path = os.path.join(app.config['PROCESSED_FOLDER'], 'detection_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return send_file(report_path, as_attachment=True, download_name='detection_report.json')


def export_report_csv(report):
    """导出 CSV 报告。"""
    report_path = os.path.join(app.config['PROCESSED_FOLDER'], 'detection_report.csv')
    with open(report_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(["section", "name", "value", "duration_seconds", "percentage"])
        writer.writerow(["video", "filename", report["video_info"]["filename"] or "", "", ""])
        writer.writerow(["video", "total_frames", report["video_info"]["total_frames"], "", ""])
        writer.writerow(["video", "fps", report["video_info"]["fps"], "", ""])
        writer.writerow(["video", "duration_seconds", report["video_info"]["duration_seconds"], "", ""])
        for item in report["action_summary"]:
            action = item["action"]
            writer.writerow([
                "action",
                item["label"],
                item["count"],
                f"{report['action_durations'].get(action, 0.0):.2f}",
                f"{item['percentage']:.1f}",
            ])
    return send_file(report_path, as_attachment=True, download_name='detection_report.csv')


def export_report_html(report):
    """导出 HTML 报告。"""
    rows = "\n".join(
        f"<tr><td>{html.escape(item['label'])}</td><td>{item['count']}</td>"
        f"<td>{report['action_durations'].get(item['action'], 0.0):.2f}</td>"
        f"<td>{item['percentage']:.1f}%</td></tr>"
        for item in report["action_summary"]
    )
    video_name = html.escape(report["video_info"]["filename"] or "未命名视频")
    report_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>人体姿态识别报告</title>
    <style>
        body {{ font-family: Arial, 'Microsoft YaHei', sans-serif; margin: 32px; color: #111827; }}
        h1 {{ color: #0f172a; }}
        .meta {{ margin: 16px 0 24px; color: #475569; line-height: 1.8; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ border: 1px solid #dbe3ef; padding: 10px 12px; text-align: left; }}
        th {{ background: #eef6ff; }}
    </style>
</head>
<body>
    <h1>人体姿态识别报告</h1>
    <div class="meta">
        <div>视频文件：{video_name}</div>
        <div>总帧数：{report["video_info"]["total_frames"]}</div>
        <div>帧率：{report["video_info"]["fps"]:.1f} FPS</div>
        <div>视频时长：{report["video_info"]["duration_seconds"]:.1f} 秒</div>
        <div>导出时间：{html.escape(report["export_time"])}</div>
    </div>
    <table>
        <thead><tr><th>动作</th><th>识别次数</th><th>持续时长(秒)</th><th>占比</th></tr></thead>
        <tbody>{rows}</tbody>
    </table>
</body>
</html>"""
    report_path = os.path.join(app.config['PROCESSED_FOLDER'], 'detection_report.html')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_html)
    return send_file(report_path, as_attachment=True, download_name='detection_report.html')


@app.route('/export')
def export_results():
    """导出检测结果报告"""
    if not processing_stats['total_frames']:
        flash('没有可导出的数据')
        return redirect(url_for('index'))

    export_format = request.args.get('format', 'json').lower()
    report = build_detection_report()
    if export_format == 'csv':
        return export_report_csv(report)
    if export_format == 'html':
        return export_report_html(report)
    if export_format != 'json':
        flash('不支持的导出格式')
        return redirect(url_for('index'))
    return export_report_json(report)


@app.route('/clear')
def clear_video():
    """清除当前视频"""
    global current_video_path, processed_video_path, video_action_runtime

    # 删除文件
    if current_video_path and os.path.exists(current_video_path):
        os.unlink(current_video_path)
    if processed_video_path and os.path.exists(processed_video_path):
        os.unlink(processed_video_path)
    if processed_video_path and os.path.exists(get_processed_metadata_path(processed_video_path)):
        os.unlink(get_processed_metadata_path(processed_video_path))

    current_video_path = None
    processed_video_path = None

    # 重置统计
    processing_stats['total_frames'] = 0
    processing_stats['processed_frames'] = 0
    processing_stats['action_counts'] = create_action_counts()
    processing_stats['action_durations'] = {action: 0.0 for action in DISPLAY_ACTIONS}
    processing_stats['is_processing'] = False
    processing_stats['current_action'] = 'none'
    video_action_runtime = None

    flash('已清除视频')
    return redirect(url_for('index'))


@app.route('/api/camera/frame', methods=['POST'])
def detect_camera_frame():
    """API: 接收浏览器摄像头 JPEG 帧并返回真实 YOLO Pose 检测结果。"""
    global camera_action_runtime
    started_at = time.time()

    if 'frame' not in request.files:
        return jsonify({"ok": False, "error": "缺少 frame 文件字段"}), 400

    frame_file = request.files['frame']
    frame_bytes = frame_file.read()
    if not frame_bytes:
        return jsonify({"ok": False, "error": "摄像头帧为空"}), 400

    image_array = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"ok": False, "error": "无法解析摄像头 JPEG 帧"}), 400

    try:
        detector = get_camera_detector()
        pose_results = detector.infer(frame)
        if camera_action_runtime is None:
            camera_action_runtime = ActionRecognitionRuntime()

        action, action_confidence, action_labels = classify_pose_actions(
            pose_results,
            frame,
            camera_stats['frames'],
            15.0,
            camera_action_runtime,
        )
        overlay_action_labels = [
            (get_action_overlay_name(label_action), label_confidence)
            for label_action, label_confidence in action_labels
        ]

        from vision.overlay import PoseOverlay
        overlay = PoseOverlay()
        overlay_frame = overlay.draw(frame, pose_results, overlay_action_labels)

        latency_ms = (time.time() - started_at) * 1000
        camera_stats['frames'] += 1
        camera_stats['person_count'] = len(pose_results)
        camera_stats['current_action'] = action
        camera_stats['last_latency_ms'] = latency_ms
        camera_stats['action_counts'][action] = camera_stats['action_counts'].get(action, 0) + 1

        ok, encoded = cv2.imencode('.jpg', overlay_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return jsonify({"ok": False, "error": "骨架叠加图编码失败"}), 500

        return jsonify({
            "ok": True,
            "person_count": len(pose_results),
            "detections": [pose_result_to_dict(pose) for pose in pose_results],
            "action": action,
            "action_label": get_action_display_name(action),
            "action_confidence": action_confidence,
            "latency_ms": latency_ms,
            "frame_count": camera_stats['frames'],
            "action_counts": camera_stats['action_counts'],
            "action_summary": build_action_summary(camera_stats['action_counts']),
            "overlay_image": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii"),
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route('/api/stats')
def api_stats():
    """API: 获取处理统计"""
    return {
        "total_frames": processing_stats['total_frames'],
        "processed_frames": processing_stats['processed_frames'],
        "action_counts": processing_stats['action_counts'],
        "action_summary": build_action_summary(processing_stats['action_counts']),
        "current_action": processing_stats['current_action'],
        "current_action_label": get_action_display_name(processing_stats['current_action']),
        "is_processing": processing_stats['is_processing']
    }


if __name__ == '__main__':
    print("\n" + "="*60)
    print("  🏃 Pose Action MVP - 视频处理演示")
    print("="*60)
    print("\n  功能:")
    print("  ✅ 视频文件上传 (MP4, AVI, MOV, MKV, WEBM)")
    print("  ✅ 自动生成带骨架叠加的处理视频")
    print("  ✅ 实时显示姿势分析结果")
    print("  ✅ 动作分类统计")
    print("  ✅ 下载处理视频和报告")
    print("\n  打开浏览器访问: http://localhost:5000")
    print("="*60 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
