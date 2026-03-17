"""
简化的姿态识别演示脚本
使用 OpenCV 和 PyTorch 进行基础测试

由于网络代理问题，此脚本使用模拟数据进行界面测试
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from flask import Flask, Response, render_template_string
import threading
import time

# 创建 Flask 应用
app = Flask(__name__)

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

# 动作类别
ACTION_CLASSES = [
    "standing/walking", "running", "jumping", "squatting",
    "lunging", "push-ups", "sit-ups", "arm_swinging"
]

# 全局状态
current_frame = None
current_stats = {action: 0 for action in ACTION_CLASSES}
current_detections = []


def generate_mock_keypoints(frame_shape):
    """生成模拟的关键点数据"""
    h, w = frame_shape[:2]
    center_x, center_y = w // 2, h // 2

    # 生成一个站立姿势的模拟关键点
    keypoints = []
    # 头部
    keypoints.append([center_x, int(h * 0.15), 0.9])  # nose
    keypoints.append([center_x - 15, int(h * 0.12), 0.85])  # left_eye
    keypoints.append([center_x + 15, int(h * 0.12), 0.85])  # right_eye
    keypoints.append([center_x - 25, int(h * 0.15), 0.7])  # left_ear
    keypoints.append([center_x + 25, int(h * 0.15), 0.7])  # right_ear
    # 肩膀
    keypoints.append([center_x - 50, int(h * 0.3), 0.9])  # left_shoulder
    keypoints.append([center_x + 50, int(h * 0.3), 0.9])  # right_shoulder
    # 肘部
    keypoints.append([center_x - 70, int(h * 0.45), 0.85])  # left_elbow
    keypoints.append([center_x + 70, int(h * 0.45), 0.85])  # right_elbow
    # 手腕
    keypoints.append([center_x - 80, int(h * 0.55), 0.8])  # left_wrist
    keypoints.append([center_x + 80, int(h * 0.55), 0.8])  # right_wrist
    # 臀部
    keypoints.append([center_x - 30, int(h * 0.55), 0.9])  # left_hip
    keypoints.append([center_x + 30, int(h * 0.55), 0.9])  # right_hip
    # 膝盖
    keypoints.append([center_x - 35, int(h * 0.75), 0.85])  # left_knee
    keypoints.append([center_x + 35, int(h * 0.75), 0.85])  # right_knee
    # 脚踝
    keypoints.append([center_x - 35, int(h * 0.95), 0.8])  # left_ankle
    keypoints.append([center_x + 35, int(h * 0.95), 0.8])  # right_ankle

    return np.array(keypoints)


def draw_skeleton(frame, keypoints, color=(0, 255, 0)):
    """绘制骨架"""
    # 绘制连接线
    for i, j in SKELETON:
        if keypoints[i][2] > 0.3 and keypoints[j][2] > 0.3:
            cv2.line(frame,
                    (int(keypoints[i][0]), int(keypoints[i][1])),
                    (int(keypoints[j][0]), int(keypoints[j][1])),
                    color, 2)

    # 绘制关键点
    for kp in keypoints:
        if kp[2] > 0.3:
            cv2.circle(frame, (int(kp[0]), int(kp[1])), 4, (0, 0, 255), -1)

    return frame


def mock_action_classify(keypoints):
    """模拟动作分类"""
    # 简单规则：根据姿态判断动作
    left_knee_angle = 160  # 模拟角度
    right_knee_angle = 160

    if left_knee_angle < 120 or right_knee_angle < 120:
        return "squatting", 0.85
    return "standing/walking", 0.92


def process_frame(frame):
    """处理单帧"""
    global current_stats, current_detections

    # 生成模拟关键点
    keypoints = generate_mock_keypoints(frame.shape)

    # 绘制骨架
    frame = draw_skeleton(frame, keypoints)

    # 模拟动作分类
    action, confidence = mock_action_classify(keypoints)

    # 更新统计
    current_stats[action] += 1

    # 绘制信息
    cv2.putText(frame, f"Action: {action} ({confidence:.2f})", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, "POSE DETECTION DEMO (Mock Mode)", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # 绘制边界框
    bbox = [keypoints[:, 0].min() - 20, keypoints[:, 1].min() - 20,
            keypoints[:, 0].max() + 20, keypoints[:, 1].max() + 20]
    cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])),
                  (0, 255, 0), 2)

    return frame, action, confidence


def generate_frames():
    """生成视频帧用于流式传输"""
    global current_frame

    # 尝试打开摄像头
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        # 如果摄像头不可用，使用黑色背景
        print("摄像头不可用，使用模拟画面")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        while True:
            # 添加一些动态元素
            display = frame.copy()
            cv2.putText(display, "Camera Not Available", (150, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(display, "Using Mock Pose Data", (160, 250),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # 生成并绘制模拟骨架
            keypoints = generate_mock_keypoints(display.shape)
            display = draw_skeleton(display, keypoints, (0, 255, 0))

            # 模拟动作
            action = "standing/walking"
            confidence = 0.92
            cv2.putText(display, f"Action: {action} ({confidence:.2f})", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            ret, buffer = cv2.imencode('.jpg', display)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.033)  # ~30 FPS
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 处理帧
        processed_frame, action, confidence = process_frame(frame)

        # 编码为 JPEG
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()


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
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }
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
        .main-content {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
        }
        .video-container {
            background: #0f0f1a;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
        .video-container img {
            width: 100%;
            height: auto;
            display: block;
        }
        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .card {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 10px;
            padding: 20px;
            backdrop-filter: blur(10px);
        }
        .card h3 {
            color: #00d2ff;
            margin-bottom: 15px;
            font-size: 1.1em;
        }
        .stat-item {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        }
        .stat-item:last-child { border-bottom: none; }
        .stat-label { color: #888; }
        .stat-value {
            font-weight: bold;
            color: #00d2ff;
        }
        .action-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .action-item {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 10px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 5px;
        }
        .action-color {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }
        .controls {
            display: flex;
            gap: 10px;
            margin-top: 20px;
        }
        .btn {
            padding: 10px 20px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.3s;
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
        }
        .badge {
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            background: #4CAF50;
            color: white;
        }
        .warning {
            background: #ff9800;
        }
        @media (max-width: 900px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🏃 Pose Action MVP</h1>
            <p>Real-time Human Pose Estimation & Action Recognition</p>
            <span class="badge warning">模拟模式 - Mock Mode</span>
        </header>

        <div class="main-content">
            <div class="video-container">
                <img src="/video_feed" alt="Video Stream">
            </div>

            <div class="sidebar">
                <div class="card">
                    <h3>📊 当前状态</h3>
                    <div class="stat-item">
                        <span class="stat-label">检测人数</span>
                        <span class="stat-value">1</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">当前动作</span>
                        <span class="stat-value" id="current-action">standing/walking</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">置信度</span>
                        <span class="stat-value">92%</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">FPS</span>
                        <span class="stat-value">15</span>
                    </div>
                </div>

                <div class="card">
                    <h3>🎯 动作类别</h3>
                    <div class="action-list">
                        <div class="action-item">
                            <div class="action-color" style="background: #4CAF50"></div>
                            <span>站立/行走</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #F44336"></div>
                            <span>跑步</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #FF9800"></div>
                            <span>跳跃</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #2196F3"></div>
                            <span>深蹲</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #9C27B0"></div>
                            <span>弓步</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #00BCD4"></div>
                            <span>俯卧撑</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #FF5722"></div>
                            <span>仰卧起坐</span>
                        </div>
                        <div class="action-item">
                            <div class="action-color" style="background: #795548"></div>
                            <span>挥臂</span>
                        </div>
                    </div>
                </div>

                <div class="card">
                    <h3>⚙️ 配置信息</h3>
                    <div class="stat-item">
                        <span class="stat-label">模型</span>
                        <span class="stat-value">Mock Mode</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">关键点</span>
                        <span class="stat-value">17 (COCO)</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">追踪器</span>
                        <span class="stat-value">ByteTrack</span>
                    </div>
                </div>

                <div class="controls">
                    <button class="btn btn-primary" onclick="location.reload()">🔄 刷新</button>
                    <button class="btn btn-secondary" onclick="window.open('/api/stats')">📊 统计</button>
                </div>
            </div>
        </div>
    </div>
    <script>
        // 模拟动态更新
        const actions = ['standing/walking', 'squatting', 'running', 'jumping'];
        let idx = 0;
        setInterval(() => {
            document.getElementById('current-action').textContent = actions[idx % actions.length];
            idx++;
        }, 3000);
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    """主页"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/video_feed')
def video_feed():
    """视频流"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/stats')
def api_stats():
    """统计 API"""
    import json
    return {
        "total_detections": 1,
        "current_action": "standing/walking",
        "action_stats": current_stats,
        "fps": 15,
        "keypoints_count": 17
    }


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  🏃 Pose Action MVP - 演示模式")
    print("="*50)
    print("\n  由于网络代理问题，正在使用模拟模式运行")
    print("  浏览器将显示模拟的骨架数据\n")
    print("  打开浏览器访问: http://localhost:5000")
    print("="*50 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)