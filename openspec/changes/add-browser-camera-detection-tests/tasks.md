## 1. OpenSpec 与接口
- [x] 1.1 编写摄像头检测与样本测试的中文 spec delta
- [x] 1.2 校验 OpenSpec change

## 2. 当前 Flask 页面
- [x] 2.1 增加上传视频/摄像头检测模式切换与摄像头控制 UI
- [x] 2.2 增加浏览器摄像头采集、抽帧上传、停止释放摄像头逻辑
- [x] 2.3 增加 `POST /api/camera/frame` 单帧检测接口
- [x] 2.4 复用 YOLO Pose、PoseOverlay 和动作分类状态返回检测结果

## 3. 测试样本
- [x] 3.1 下载 3-5 个真实动作视频样本到本地样本目录
- [x] 3.2 记录样本来源、动作标签与许可说明

## 4. 验收
- [x] 4.1 执行相关 pytest 回归
- [x] 4.2 重启当前 5001 服务并完成 HTTP 探活
- [x] 4.3 更新任务状态并准备 git 提交

## 5. 修复备注
- [x] 5.1 修复上传视频与后台批处理仍使用模拟关键点/随机动作的问题，统一改为复用 YOLO Pose 真实人体关键点检测结果。
- [x] 5.2 修复 PyTorch 姿态结果解析错误，使用 Ultralytics `keypoints.xy` 和 `keypoints.conf` 保留真实关键点坐标与置信度。
- [x] 5.3 将 `samples/videos/squat_pixabay.mp4` 标记为推荐默认验收样本，避免低可见度样本影响测试判断。
