# Change: 当前网页摄像头检测与测试样本

## Why
当前 `demo_with_upload.py` 只提供视频上传检测演示，用户无法在当前浏览器页面直接使用摄像头做实时姿态检测。项目也缺少可复用的真实视频样本清单，导致上传检测回归依赖临时素材。

## What Changes
- 在当前 Flask 演示页增加“上传视频 / 摄像头实时检测”切换。
- 增加浏览器摄像头采集与后端单帧检测接口，按帧返回骨架叠加图、人数、关键点、动作状态和耗时。
- 后端复用已有 YOLO Pose 与骨架绘制能力，首次检测时懒加载模型，加载失败时返回明确错误。
- 新增本地测试样本目录与样本来源说明，支撑上传检测回归。
- 补齐正式上传视频后台处理链路的 8 类动作识别输出，窗口就绪后返回默认动作类别、置信度和统计。

## Impact
- Affected specs: `video-upload`
- Affected code: `demo_with_upload.py`, `src/app/schemas.py`, `src/app/video_processor.py`, `src/action/classifier.py`, `src/vision/pose_infer.py`, `src/vision/tracker.py`
- Affected assets/docs: `samples/`
