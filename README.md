# 🏃 Pose Action MVP

基于 YOLO 深度学习的实时人体姿态估计与动作识别系统。

## ✨ 功能特性

| 功能 | 描述 |
|------|------|
| 🔍 **姿态检测** | 基于 YOLO Pose 模型的 17 个 COCO 关键点检测 |
| 👥 **多人追踪** | 使用 ByteTrack 算法同时追踪 2-5 人 |
| 🎯 **动作识别** | 识别 8+ 种动作类型（跑步、跳跃、深蹲等） |
| 📊 **统计分析** | 动作时长追踪、次数统计、分布分析 |
| 🎬 **可视化** | 实时骨架叠加、交互式仪表板 |
| 📤 **报告导出** | 支持 JSON、CSV、HTML、PDF 格式 |
| 📱 **多平台部署** | 支持桌面端（ONNX/TensorRT/OpenVINO）和移动端（TFLite） |

---

## 📖 目录

- [系统架构](#-系统架构)
- [环境要求](#-环境要求)
- [快速部署](#-快速部署)
- [使用指南](#-使用指南)
- [视频上传检测](#-视频上传检测)
- [项目结构](#-项目结构)
- [常见问题](#-常见问题)

---

## 🏗 系统架构

### 整体架构图

```mermaid
graph TB
    A1[摄像头] --> B1
    A2[视频文件] --> B1
    A3[RTSP流] --> B1

    B1[YOLO Pose 模型] --> B2[关键点提取]
    B2 --> B3[置信度过滤]

    B3 --> C1[ByteTrack 追踪器]
    C1 --> C2[关键点平滑]
    C2 --> C3[轨迹管理]

    C3 --> D1[滑窗缓冲]
    D1 --> D2[特征提取]
    D2 --> D3[动作分类器]

    D3 --> E1[统计聚合]
    E1 --> E2[次数统计]
    E2 --> E3[时长计算]

    E3 --> F1[骨架叠加]
    F1 --> F2[实时预览]
    F2 --> F3[报告导出]

    style A1 fill:#e1f5fe
    style A2 fill:#e1f5fe
    style A3 fill:#e1f5fe
    style B1 fill:#fff3e0
    style B2 fill:#fff3e0
    style B3 fill:#fff3e0
    style C1 fill:#f3e5f5
    style C2 fill:#f3e5f5
    style C3 fill:#f3e5f5
    style D1 fill:#e8f5e9
    style D2 fill:#e8f5e9
    style D3 fill:#e8f5e9
    style E1 fill:#fce4ec
    style E2 fill:#fce4ec
    style E3 fill:#fce4ec
    style F1 fill:#e0f2f1
    style F2 fill:#e0f2f1
    style F3 fill:#e0f2f1
```

### 视频处理流程

```mermaid
flowchart LR
    A[选择视频文件] --> B[格式验证]
    B --> C{验证通过?}
    C -->|是| D[读取视频帧]
    C -->|否| E[返回错误]
    D --> F[姿态检测]
    F --> G[动作分类]
    G --> H[绘制骨架]
    H --> I[生成处理视频]
    I --> J[显示统计]
    J --> K[下载/导出]

    style A fill:#e3f2fd
    style D fill:#fff8e1
    style F fill:#fff8e1
    style G fill:#fff8e1
    style H fill:#fff8e1
    style I fill:#e8f5e9
    style J fill:#e8f5e9
    style K fill:#e8f5e9
```

### 动作识别流程

```mermaid
sequenceDiagram
    participant V as 视频帧
    participant D as 姿态检测器
    participant T as 追踪器
    participant W as 滑窗缓冲
    participant C as 分类器
    participant S as 统计器

    V->>D: 输入图像
    D->>D: YOLO推理
    D->>T: 关键点数据
    T->>T: 关联匹配
    T->>W: 平滑关键点
    W->>W: 缓冲累积

    alt 窗口就绪
        W->>C: 关键点序列
        C->>C: 特征提取+分类
        C->>S: 动作结果
        S->>S: 更新统计
    end
```

---

## 💻 环境要求

### 硬件要求

| 配置类型 | CPU | 内存 | GPU | 适用场景 |
|---------|-----|------|-----|---------|
| 最低配置 | 4核 | 8GB | 无 | CPU 推理，约 5-10 FPS |
| 推荐配置 | 8核 | 16GB | NVIDIA GTX 1060+ | GPU 加速，约 30+ FPS |
| 高性能配置 | 16核 | 32GB | NVIDIA RTX 3080+ | 多路视频流处理 |

### 软件要求

| 软件 | 版本要求 | 说明 |
|------|---------|------|
| Python | 3.9 - 3.11 | 推荐 3.10 |
| CUDA | 11.8+ | GPU 加速（可选） |
| cuDNN | 8.6+ | GPU 加速（可选） |

---

## 🚀 快速部署

### 第一步：下载项目

```bash
# 方式一：Git 克隆（推荐）
git clone <项目地址>
cd hl

# 方式二：直接下载 ZIP 压缩包
# 下载后解压，进入项目目录
```

### 第二步：创建虚拟环境

```bash
# Windows 用户
python -m venv venv
venv\Scripts\activate

# Mac/Linux 用户
python3 -m venv venv
source venv/bin/activate
```

### 第三步：安装依赖

```bash
# 安装基础依赖
pip install opencv-python numpy flask pydantic pyyaml

# 安装 PyTorch（CPU 版本）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装 YOLO（如果网络正常）
pip install ultralytics

# 如果 ultralytics 安装失败，可以使用国内镜像
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 第四步：验证安装

```bash
# 测试基础模块
cd src
python -c "import cv2; import numpy; print('基础依赖安装成功!')"
```

---

## 📱 使用指南

### 方式一：Web 界面演示（推荐新手）

最简单的使用方式，上传视频即可看到检测结果：

```bash
# 在项目根目录运行
python demo_with_upload.py
```

然后在浏览器打开 **http://localhost:5000**

```mermaid
flowchart LR
    A[运行命令] --> B[打开浏览器]
    B --> C[上传视频]
    C --> D[自动处理]
    D --> E[查看结果]
    E --> F[下载视频/报告]
```

**界面功能：**
- 📁 上传视频文件（支持 MP4、AVI、MOV、MKV、WEBM）
- 🎬 自动生成带骨架叠加的处理视频
- 📊 实时显示姿势分析统计
- 📥 下载处理后的视频和 JSON 报告

---

### 方式二：Streamlit 应用

交互式 Web 界面，支持摄像头和视频文件：

```bash
# 安装 Streamlit
pip install streamlit plotly pandas

# 运行应用
cd src
streamlit run ui/streamlit_app.py
```

然后在浏览器打开 **http://localhost:8501**

---

### 方式三：FastAPI 后端服务

适合二次开发和 API 集成：

```bash
# 安装 FastAPI
pip install fastapi uvicorn python-multipart

# 启动服务
cd src
uvicorn app.main:app --reload --port 8000
```

访问 **http://localhost:8000/docs** 查看 API 文档。

---

## 🎬 视频上传检测

### API 端点

| 方法 | 端点 | 功能 |
|------|------|------|
| `POST` | `/videos/upload` | 上传视频文件 |
| `POST` | `/videos/{id}/process` | 开始处理 |
| `GET` | `/videos/{id}/status` | 查询处理进度 |
| `GET` | `/videos/{id}/results` | 获取检测结果 |
| `GET` | `/videos/{id}/export` | 导出 JSON/CSV |
| `DELETE` | `/videos/{id}` | 删除视频 |

### 使用示例

```python
import requests

# 上传视频
with open("test.mp4", "rb") as f:
    response = requests.post(
        "http://localhost:8000/videos/upload",
        files={"file": f}
    )
video_id = response.json()["video_id"]

# 开始处理
requests.post(f"http://localhost:8000/videos/{video_id}/process")

# 查询状态
status = requests.get(f"http://localhost:8000/videos/{video_id}/status")
print(status.json())
```

---

## 📁 项目结构

```
hl/
├── 📂 src/                          # 源代码目录
│   ├── 📂 vision/                   # 👁️ 视觉检测模块
│   │   ├── pose_infer.py            # YOLO 姿态推理
│   │   ├── tracker.py               # ByteTrack 追踪器
│   │   └── overlay.py               # 骨架可视化
│   │
│   ├── 📂 action/                   # 🎯 动作识别模块
│   │   ├── definitions.py           # 动作定义
│   │   ├── features.py              # 特征提取
│   │   ├── window.py                # 滑窗缓冲
│   │   └── classifier.py            # 动作分类器
│   │
│   ├── 📂 analytics/                # 📊 统计分析模块
│   │   ├── stats.py                 # 统计聚合
│   │   └── exporter.py              # 报告导出
│   │
│   ├── 📂 app/                      # 🌐 后端 API
│   │   ├── main.py                  # FastAPI 应用
│   │   ├── schemas.py               # 数据模型
│   │   └── video_processor.py       # 视频处理
│   │
│   ├── 📂 ui/                       # 🖥️ 用户界面
│   │   └── streamlit_app.py         # Streamlit 应用
│   │
│   ├── config.py                    # 配置管理
│   └── logging_config.py            # 日志配置
│
├── 📂 configs/                      # 配置文件
│   ├── pose_dataset.yaml            # 数据集配置
│   ├── pose_train.yaml              # 训练配置
│   └── action_labels.yaml           # 动作标签
│
├── 📂 tests/                        # 单元测试
├── 📂 openspec/                     # 规格文档
│
├── demo_with_upload.py              # 🎬 Web 演示（推荐）
├── demo_mock.py                     # 模拟演示
├── README.md                        # 说明文档
└── pyproject.toml                   # 项目配置
```

---

## 🎯 动作类别

系统支持识别以下 8 种动作：

| 动作 | 英文 | 特征描述 |
|------|------|---------|
| 站立/行走 | standing/walking | 低频运动，稳定性高 |
| 跑步 | running | 周期性运动，脚踝速度快 |
| 跳跃 | jumping | 腾空阶段，垂直速度高 |
| 深蹲 | squatting | 膝盖角度周期变化 |
| 弓步 | lunging | 腿部不对称 |
| 俯卧撑 | push-ups | 肘部角度周期变化 |
| 仰卧起坐 | sit-ups | 躯干卷曲 |
| 挥臂 | arm_swinging | 手腕-肩膀相对速度 |

---

## 🔧 常见问题

### Q1: pip 安装超时/失败怎么办？

```bash
# 使用国内镜像源
pip install <包名> -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或永久配置
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### Q2: 运行时提示模块找不到？

```bash
# 确保在 src 目录下运行
cd src
python -c "from vision.pose_infer import PoseDetector; print('OK')"

# 或者添加路径
import sys
sys.path.insert(0, 'src')
```

### Q3: 摄像头打不开？

- 检查摄像头是否被其他程序占用
- 尝试更改摄像头 ID：`camera_id = 1` 或 `camera_id = 2`

### Q4: GPU 加速如何启用？

```bash
# 安装 CUDA 版本的 PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 验证 CUDA 是否可用
python -c "import torch; print(torch.cuda.is_available())"
```

### Q5: 视频处理速度慢？

- 确保使用了 GPU 加速
- 降低处理分辨率
- 减少 `target_fps` 参数值

---

## 📚 进阶使用

### 代码示例：姿态检测

```python
from vision.pose_infer import PoseDetector
import cv2

# 初始化检测器
detector = PoseDetector(model_path="yolo11n-pose.pt")

# 读取图像
image = cv2.imread("person.jpg")

# 运行检测
results = detector.infer(image)

# 输出结果
for pose in results:
    print(f"检测到人员，边界框: {pose.bbox}")
    for kp in pose.keypoints:
        print(f"  关键点: ({kp.x:.1f}, {kp.y:.1f}), 置信度: {kp.confidence:.2f}")
```

### 代码示例：动作识别

```python
from action.classifier import create_classifier
from action.window import SlidingWindowBuffer

# 创建分类器
classifier = create_classifier("ensemble")

# 创建滑窗缓冲
window = SlidingWindowBuffer(default_window_size=32)

# 处理关键点序列
is_ready, sequence = window.update(track_id, keypoints, timestamp)
if is_ready:
    action, confidence = classifier.predict(sequence)
    print(f"动作: {action}, 置信度: {confidence:.2f}")
```

---

## 📄 许可证

MIT License

---

## 🙏 致谢

- [Ultralytics YOLO](https://docs.ultralytics.com/) - 目标检测框架
- [COCO Keypoints](https://cocodataset.org/#keypoints-2020) - 关键点数据集
- [ByteTrack](https://github.com/ifzhang/ByteTrack) - 多目标追踪算法
- [OpenVINO](https://docs.openvino.ai/) - Intel 推理优化