# Project Context

## Purpose
A real-time human pose estimation and action recognition MVP system that:
- Detects human poses using YOLO-based models with 17 keypoints (COCO format)
- Tracks multiple people (2-5) simultaneously
- Classifies ≥8 action types (running, jumping, squatting, lunging, push-ups, sit-ups, arm swinging, standing/walking)
- Provides statistics, visualization, and report export capabilities
- Runs at ≥15 FPS on laptops or small GPU servers

## Tech Stack
- **Language**: Python 3.x
- **Deep Learning**: PyTorch, Ultralytics YOLO (Pose models: YOLOv8/YOLO11/YOLO26)
- **Inference Acceleration**: ONNX Runtime, TensorRT (NVIDIA), OpenVINO (CPU/Intel)
- **Backend**: FastAPI + WebSocket
- **Computer Vision**: OpenCV
- **Tracking**: ByteTrack
- **Action Classification**: TCN/GRU/ST-GCN/PoseC3D
- **Visualization**: ECharts (Web), Plotly (Python reports)
- **UI Prototype**: Streamlit
- **Annotation**: CVAT (COCO Keypoints format)

## Project Conventions

### Code Style
- Use snake_case for functions and variables
- Use PascalCase for classes
- Type hints recommended for function signatures
- Docstrings for public APIs (Google style)

### Architecture Patterns
- **Layered Architecture**:
  - `vision/` - Pose detection, tracking, overlay
  - `action/` - Feature extraction, classification
  - `analytics/` - Statistics, export
  - `app/` - FastAPI backend, WebSocket
  - `ui/` - Streamlit prototype
- **Async Pipeline**: Capture → Inference → Postprocess → UI Push (thread/queue decoupled)
- **Model Export**: Support ONNX/TensorRT/OpenVINO for deployment flexibility

### Testing Strategy
- Unit tests for keypoint parsing, windowing, WebSocket communication
- Performance regression tests for FPS and latency
- Integration tests with fixed video files

### Git Workflow
- Main branch: `master`
- Feature branches: `feature/<name>`
- Commit messages: Conventional commits recommended

## Domain Context
- **Keypoint Protocol**: COCO-17 keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles)
- **Action Categories**: 8+ classes for common exercises and movements
- **Time Windows**: Variable by action type (16-64 frames at 15 FPS)
- **Normalization**: Keypoint coordinates normalized by torso length and pelvis center

## Important Constraints
- **Real-time Requirement**: ≥15 FPS end-to-end
- **Platform**: Laptop (CPU/optional GPU) or small GPU server
- **Input**: USB camera, laptop camera, or RTSP stream
- **Privacy**: Local processing preferred; keypoint-only storage option

## External Dependencies
- **Ultralytics**: YOLO Pose training, validation, and export
- **OpenCV**: Video capture and image processing
- **TensorRT**: NVIDIA GPU inference optimization
- **OpenVINO**: CPU/Intel platform acceleration
- **FastAPI**: Backend API and WebSocket server
