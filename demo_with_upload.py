"""
姿态识别演示脚本 - 支持视频文件上传和预览
"""

import os
import sys
from pathlib import Path
import tempfile
import time
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np
from flask import Flask, Response, render_template_string, request, redirect, url_for, flash, send_file
from werkzeug.utils import secure_filename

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

# 动作类别
ACTION_CLASSES = [
    "standing/walking", "running", "jumping", "squatting",
    "lunging", "push-ups", "sit-ups", "arm_swinging"
]

# 动作颜色
ACTION_COLORS = {
    "standing/walking": "#4CAF50",
    "running": "#F44336",
    "jumping": "#FF9800",
    "squatting": "#2196F3",
    "lunging": "#9C27B0",
    "push-ups": "#00BCD4",
    "sit-ups": "#FF5722",
    "arm_swinging": "#795548"
}

# 全局状态
current_video_path = None
processed_video_path = None
processing_stats = {
    'total_frames': 0,
    'processed_frames': 0,
    'action_counts': {action: 0 for action in ACTION_CLASSES},
    'action_durations': {action: 0.0 for action in ACTION_CLASSES},
    'is_processing': False,
    'current_action': 'none',
    'fps': 25.0,
    'duration': 0.0
}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_mock_keypoints(frame_shape, frame_idx=0):
    """生成模拟的关键点数据（带轻微动画）"""
    h, w = frame_shape[:2]
    center_x, center_y = w // 2, h // 2

    # 添加轻微的呼吸动画
    breath_offset = 3 * np.sin(frame_idx * 0.05)
    arm_offset = 5 * np.sin(frame_idx * 0.08)

    keypoints = []
    # 头部
    keypoints.append([center_x, int(h * 0.15) + breath_offset, 0.9])
    keypoints.append([center_x - 15, int(h * 0.12), 0.85])
    keypoints.append([center_x + 15, int(h * 0.12), 0.85])
    keypoints.append([center_x - 25, int(h * 0.15), 0.7])
    keypoints.append([center_x + 25, int(h * 0.15), 0.7])
    # 肩膀
    keypoints.append([center_x - 50, int(h * 0.3) + breath_offset, 0.9])
    keypoints.append([center_x + 50, int(h * 0.3) + breath_offset, 0.9])
    # 肘部
    keypoints.append([center_x - 70, int(h * 0.45) + arm_offset, 0.85])
    keypoints.append([center_x + 70, int(h * 0.45) - arm_offset, 0.85])
    # 手腕
    keypoints.append([center_x - 80, int(h * 0.55) + arm_offset * 1.5, 0.8])
    keypoints.append([center_x + 80, int(h * 0.55) - arm_offset * 1.5, 0.8])
    # 臀部
    keypoints.append([center_x - 30, int(h * 0.55) + breath_offset, 0.9])
    keypoints.append([center_x + 30, int(h * 0.55) + breath_offset, 0.9])
    # 膝盖
    keypoints.append([center_x - 35, int(h * 0.75), 0.85])
    keypoints.append([center_x + 35, int(h * 0.75), 0.85])
    # 脚踝
    keypoints.append([center_x - 35, int(h * 0.95), 0.8])
    keypoints.append([center_x + 35, int(h * 0.95), 0.8])

    return np.array(keypoints)


def draw_skeleton(frame, keypoints, color=(0, 255, 0)):
    """绘制骨架"""
    # 绘制连接线
    for idx, (i, j) in enumerate(SKELETON):
        if keypoints[i][2] > 0.3 and keypoints[j][2] > 0.3:
            line_color = SKELETON_COLORS[idx] if idx < len(SKELETON_COLORS) else color
            cv2.line(frame,
                    (int(keypoints[i][0]), int(keypoints[i][1])),
                    (int(keypoints[j][0]), int(keypoints[j][1])),
                    line_color, 3)

    # 绘制关键点
    for idx, kp in enumerate(keypoints):
        if kp[2] > 0.3:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 5, (0, 0, 255), -1)
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 7, (255, 255, 255), 1)

    return frame


def mock_action_classify(keypoints, frame_idx=0):
    """模拟动作分类"""
    # 根据帧索引模拟不同动作
    cycle = (frame_idx // 60) % len(ACTION_CLASSES)
    action = ACTION_CLASSES[cycle]
    confidence = 0.75 + 0.2 * np.random.random()
    return action, confidence


def process_video_to_file(input_path, output_path):
    """处理视频并保存到文件"""
    global processing_stats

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
    processing_stats['action_counts'] = {action: 0 for action in ACTION_CLASSES}
    processing_stats['action_durations'] = {action: 0.0 for action in ACTION_CLASSES}
    processing_stats['fps'] = fps
    processing_stats['duration'] = total_frames / fps if fps > 0 else 0
    processing_stats['is_processing'] = True

    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    action_counts = {action: 0 for action in ACTION_CLASSES}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 生成模拟关键点
        keypoints = generate_mock_keypoints(frame.shape, frame_idx)

        # 绘制骨架
        frame = draw_skeleton(frame, keypoints)

        # 模拟动作分类
        action, confidence = mock_action_classify(keypoints, frame_idx)

        # 更新统计
        action_counts[action] = action_counts.get(action, 0) + 1
        processing_stats['current_action'] = action

        # 绘制信息面板
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 文字信息
        cv2.putText(frame, f"Action: {action}", (20, 35),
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

        # 绘制边界框
        bbox = [keypoints[:, 0].min() - 20, keypoints[:, 1].min() - 20,
                keypoints[:, 0].max() + 20, keypoints[:, 1].max() + 20]
        cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])),
                      (0, 255, 0), 2)

        out.write(frame)

        processing_stats['processed_frames'] = frame_idx + 1
        frame_idx += 1

    cap.release()
    out.release()

    processing_stats['action_counts'] = action_counts
    processing_stats['is_processing'] = False

    return True, "Processing completed"


# HTML 模板
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>姿态识别演示 - Pose Action MVP</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #fff;
        }
        .container { max-width: 1400px; margin: 0 auto; padding: 20px; }
        header {
            text-align: center;
            padding: 20px 0;
            border-bottom: 1px solid #333;
            margin-bottom: 20px;
        }
        header h1 {
            font-size: 2em;
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        header p { color: #888; margin-top: 10px; }

        /* 上传区域 */
        .upload-section {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 20px;
            border: 2px dashed #333;
            text-align: center;
            transition: all 0.3s;
        }
        .upload-section:hover { border-color: #00d2ff; }
        .upload-section h3 { color: #00d2ff; margin-bottom: 15px; }
        .upload-section p { color: #888; margin-bottom: 20px; }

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
        }
        .btn-primary {
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            color: white;
        }
        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(0, 210, 255, 0.4);
        }
        .btn-secondary {
            background: rgba(255, 255, 255, 0.1);
            color: white;
            border: 1px solid #333;
        }
        .btn-secondary:hover { background: rgba(255, 255, 255, 0.2); }
        .btn-danger { background: #f44336; color: white; }
        .btn-success { background: #4CAF50; color: white; }

        /* 主内容 */
        .main-content {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
        }

        /* 视频区域 */
        .video-section {
            background: #0f0f1a;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
        .video-header {
            padding: 15px 20px;
            background: rgba(0, 0, 0, 0.3);
            border-bottom: 1px solid #333;
        }
        .video-header h3 { color: #00d2ff; font-size: 1.1em; }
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
            background: rgba(0, 0, 0, 0.2);
        }
        .progress-bar {
            width: 100%;
            height: 8px;
            background: #333;
            border-radius: 4px;
            overflow: hidden;
        }
        .progress-bar .fill {
            height: 100%;
            background: linear-gradient(90deg, #00d2ff, #3a7bd5);
            transition: width 0.3s;
        }
        .progress-text {
            display: flex;
            justify-content: space-between;
            margin-top: 8px;
            font-size: 12px;
            color: #888;
        }

        /* 姿势统计面板 */
        .stats-panel {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 15px;
            padding: 20px;
            backdrop-filter: blur(10px);
        }
        .stats-panel h3 {
            color: #00d2ff;
            margin-bottom: 15px;
            font-size: 1.1em;
            border-bottom: 1px solid #333;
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
            background: rgba(0, 0, 0, 0.2);
            border-radius: 10px;
            padding: 15px;
            text-align: center;
            border-left: 3px solid;
        }
        .action-card .count {
            font-size: 1.8em;
            font-weight: bold;
            color: #fff;
        }
        .action-card .label {
            font-size: 0.75em;
            color: #888;
            margin-top: 5px;
        }

        /* 当前动作 */
        .current-action {
            background: linear-gradient(135deg, rgba(0, 210, 255, 0.2), rgba(58, 123, 213, 0.2));
            border-radius: 10px;
            padding: 20px;
            text-align: center;
            margin-bottom: 20px;
        }
        .current-action .action-name {
            font-size: 1.5em;
            font-weight: bold;
            color: #00d2ff;
        }
        .current-action .confidence {
            font-size: 0.9em;
            color: #888;
            margin-top: 5px;
        }

        /* 视频信息 */
        .video-info {
            background: rgba(0, 0, 0, 0.2);
            border-radius: 10px;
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
        .info-label { color: #888; }
        .info-value { color: #00d2ff; font-weight: bold; }

        /* 按钮 */
        .action-buttons {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .action-buttons .btn { flex: 1; min-width: 120px; }

        .flash-message {
            padding: 10px 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            text-align: center;
        }
        .flash-success { background: rgba(76, 175, 80, 0.2); border: 1px solid #4CAF50; }
        .flash-error { background: rgba(244, 67, 54, 0.2); border: 1px solid #f44336; }
        .flash-info { background: rgba(33, 150, 243, 0.2); border: 1px solid #2196F3; }

        @media (max-width: 900px) {
            .main-content { grid-template-columns: 1fr; }
            .action-cards { grid-template-columns: repeat(4, 1fr); }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🏃 Pose Action MVP</h1>
            <p>Real-time Human Pose Estimation & Action Recognition</p>
        </header>

        {% with messages = get_flashed_messages() %}
            {% if messages %}
                {% for message in messages %}
                    <div class="flash-message flash-success">{{ message }}</div>
                {% endfor %}
            {% endif %}
        {% endwith %}

        <!-- 上传区域 -->
        <div class="upload-section">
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

        <div class="main-content">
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
                    <div class="action-name">{{ current_action }}</div>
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
                    {% for action, count in action_counts.items() %}
                    <div class="action-card" style="border-color: {{ action_colors[action] }}">
                        <div class="count">{{ count }}</div>
                        <div class="label">{{ action }}</div>
                    </div>
                    {% endfor %}
                </div>

                <!-- 操作按钮 -->
                <div class="action-buttons">
                    {% if processed_video %}
                    <a href="{{ url_for('download_video') }}" class="btn btn-success">📥 下载处理视频</a>
                    <a href="{{ url_for('export_results') }}" class="btn btn-primary">📊 导出报告</a>
                    <a href="{{ url_for('clear_video') }}" class="btn btn-danger">🗑️ 清除</a>
                    {% endif %}
                </div>
            </div>
        </div>
    </div>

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
    progress_percent = 0
    if processing_stats['total_frames'] > 0:
        progress_percent = (processing_stats['processed_frames'] / processing_stats['total_frames']) * 100

    # 格式化视频时长
    duration_str = "0:00"
    if processing_stats['duration'] > 0:
        mins = int(processing_stats['duration'] // 60)
        secs = int(processing_stats['duration'] % 60)
        duration_str = f"{mins}:{secs:02d}"

    return render_template_string(HTML_TEMPLATE,
        video_name=os.path.basename(current_video_path) if current_video_path else None,
        processed_video=processed_video_path is not None,
        processing=processing_stats['is_processing'],
        processed_frames=processing_stats['processed_frames'],
        total_frames=processing_stats['total_frames'],
        progress_percent=progress_percent,
        current_action=processing_stats['current_action'],
        video_fps=f"{processing_stats['fps']:.1f}",
        video_duration=duration_str,
        action_counts=processing_stats['action_counts'],
        action_colors=ACTION_COLORS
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
            flash(f'处理失败: {message}', 'error')

        return redirect(url_for('index'))
    else:
        flash('不支持的文件格式')
        return redirect(url_for('index'))


@app.route('/processed_video')
def serve_processed_video():
    """提供处理后的视频"""
    if processed_video_path and os.path.exists(processed_video_path):
        return send_file(processed_video_path, mimetype='video/mp4')
    return "No processed video", 404


@app.route('/download')
def download_video():
    """下载处理后的视频"""
    if processed_video_path and os.path.exists(processed_video_path):
        filename = os.path.basename(processed_video_path)
        return send_file(processed_video_path, as_attachment=True, download_name=filename)
    flash('没有可下载的视频')
    return redirect(url_for('index'))


@app.route('/export')
def export_results():
    """导出检测结果报告"""
    if not processing_stats['total_frames']:
        flash('没有可导出的数据')
        return redirect(url_for('index'))

    report = {
        "export_time": datetime.now().isoformat(),
        "video_info": {
            "filename": os.path.basename(current_video_path) if current_video_path else None,
            "total_frames": processing_stats['total_frames'],
            "fps": processing_stats['fps'],
            "duration_seconds": processing_stats['duration']
        },
        "action_counts": processing_stats['action_counts'],
        "action_durations": processing_stats['action_durations'],
        "keypoint_info": {
            "model": "COCO-17",
            "keypoints": KEYPOINT_NAMES
        }
    }

    report_path = os.path.join(app.config['PROCESSED_FOLDER'], 'detection_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return send_file(report_path, as_attachment=True, download_name='detection_report.json')


@app.route('/clear')
def clear_video():
    """清除当前视频"""
    global current_video_path, processed_video_path

    # 删除文件
    if current_video_path and os.path.exists(current_video_path):
        os.unlink(current_video_path)
    if processed_video_path and os.path.exists(processed_video_path):
        os.unlink(processed_video_path)

    current_video_path = None
    processed_video_path = None

    # 重置统计
    processing_stats['total_frames'] = 0
    processing_stats['processed_frames'] = 0
    processing_stats['action_counts'] = {action: 0 for action in ACTION_CLASSES}
    processing_stats['is_processing'] = False

    flash('已清除视频')
    return redirect(url_for('index'))


@app.route('/api/stats')
def api_stats():
    """API: 获取处理统计"""
    return {
        "total_frames": processing_stats['total_frames'],
        "processed_frames": processing_stats['processed_frames'],
        "action_counts": processing_stats['action_counts'],
        "current_action": processing_stats['current_action'],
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