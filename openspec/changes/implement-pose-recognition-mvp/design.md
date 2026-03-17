## Context
This design covers the technical architecture for a real-time human pose recognition MVP system. The system must achieve ≥15 FPS on laptops (CPU/GPU) and support mobile deployment, processing video from cameras or RTSP streams to detect 17 COCO keypoints, track 2-5 people simultaneously, and classify ≥8 action types with statistics and visualization.

**Constraints:**
- Python 3.x with PyTorch ecosystem
- Real-time requirement: ≥15 FPS end-to-end
- Platforms: Laptop (CPU/NVIDIA GPU), small GPU server, mobile (via ONNX/TFLite)
- Input: USB camera, laptop camera, RTSP stream

**Stakeholders:** Fitness app users, rehabilitation monitoring, sports analytics

## Goals / Non-Goals

**Goals:**
- Achieve ≥15 FPS real-time inference on target hardware
- Detect 17 COCO keypoints with acceptable accuracy
- Track 2-5 people simultaneously with stable IDs
- Classify ≥8 action types (running, jumping, squatting, lunging, push-ups, sit-ups, arm swinging, standing/walking)
- Provide statistics (duration, count, percentage) and visualization
- Support deployment on desktop (ONNX/TensorRT/OpenVINO) and mobile (TFLite)

**Non-Goals:**
- 3D pose estimation (2D only for MVP)
- Cloud-based processing (local-first for privacy)
- Production-grade scalability (MVP focus)
- Custom keypoint definitions beyond COCO-17

## Decisions

### Decision 1: YOLO-based Single-Stage Pose Detection
**Choice:** Ultralytics YOLO Pose (YOLOv8/YOLO11/YOLO26 n/s models)
**Rationale:** Single-stage detection + keypoint regression is faster than two-stage heatmap methods (HRNet) for real-time requirements. Ultralytics provides mature training/export pipeline and ONNX/TensorRT/OpenVINO support.
**Alternatives Considered:**
- HRNet/MMPose: Higher accuracy but slower, complex deployment
- MediaPipe: Fast but limited customization
- OpenPose: Multi-stage, heavier compute

### Decision 2: Decoupled Pose + Action Architecture
**Choice:** Separate pose detection model + action classification model
**Rationale:** Allows independent optimization and iteration. Pose model outputs keypoints; action classifier processes keypoint sequences.
**Alternatives Considered:**
- End-to-end video model: Too complex for MVP, requires large video datasets

### Decision 3: Action Classification via Lightweight Temporal Model
**Choice:** TCN (Temporal Convolutional Network) or ST-GCN as primary; rule-based baseline as fallback
**Rationale:** TCN is lightweight and fast; ST-GCN handles skeleton graphs well. Rule-based baseline provides quick validation.
**Alternatives Considered:**
- PoseC3D: Higher accuracy but heavier compute
- LSTM/GRU: Simpler but may underperform on long sequences

### Decision 4: Multi-Person Tracking via ByteTrack
**Choice:** ByteTrack for tracking-by-detection
**Rationale:** ByteTrack handles low-confidence detections well, reducing ID switches during occlusion.
**Alternatives Considered:**
- DeepSORT: Requires ReID model, added complexity
- Simple IoU tracking: Prone to ID switches

### Decision 5: Deployment Strategy
**Choice:**
- Desktop GPU: TensorRT engine (FP16)
- Desktop CPU: OpenVINO or ONNX Runtime
- Mobile: TFLite via ONNX-TFLite conversion

**Rationale:** Leverages hardware-specific optimizations. TensorRT/OpenVINO provide significant speedup. TFLite is widely supported on mobile.
**Alternatives Considered:**
- PyTorch-only: Too slow for production
- Triton Server: Overkill for MVP

### Decision 6: Async Pipeline Architecture
**Choice:** Thread/queue-decoupled pipeline: Capture → Inference → Postprocess → UI Push
**Rationale:** Prevents blocking between stages, maintains smooth FPS.
**Components:**
- Capture thread: VideoCapture with timestamp
- Inference thread: GPU-accelerated model
- Postprocess thread: Tracking, windowing, classification
- UI thread: WebSocket broadcast

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| CPU-only may not reach 15 FPS with all features | Reduce resolution, skip frames, use lightweight models (n/s) |
| Occlusion causes keypoint errors | Use tracking + temporal smoothing, confidence masking |
| Action classification accuracy on custom data | Collect domain data, use transfer learning, rule-based fallback |
| Mobile deployment complexity | Start with ONNX, add TFLite export later |
| Privacy concerns with camera data | Local processing only, keypoint-only storage option |

## Migration Plan
This is a greenfield project, no migration needed.

**Rollout:**
1. Phase 1: Desktop prototype with basic pose detection
2. Phase 2: Add tracking and action classification
3. Phase 3: Optimize for target platforms
4. Phase 4: Mobile deployment support

## Open Questions
1. Should "standing" and "walking" be merged into one class or kept separate? (Currently merged as "standing/walking")
2. What is the acceptable accuracy threshold for action classification? (Suggested: ≥80% on validation set)
3. Mobile platform priority: Android, iOS, or both? (Need to decide for deployment strategy)