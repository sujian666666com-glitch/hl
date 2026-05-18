# 测试样本视频

本目录用于当前 Flask 上传检测页面的本机回归测试。视频文件体积较大，受 `.gitignore` 的 `*.mp4` 规则保护，不纳入 git 提交；如需重新拉取，可按下方来源 URL 使用 `yt-dlp` 下载并裁剪到约 8 秒。

## 样本清单

推荐默认验收样本：`samples/videos/squat_pixabay.mp4`。该样本在本机以 `yolo11n-pose.pt` 抽样 12 帧验证时，12 帧均检测到人体，平均 bbox 置信度约 0.85，平均有效关键点约 13.2 个，适合作为上传视频真实骨架叠加的主回归样本。

| 本地文件 | 动作标签 | 来源 | 许可说明 | 时长 |
| --- | --- | --- | --- | --- |
| `samples/videos/running_jumping_pexels.mp4` | running / jumping | https://www.pexels.com/video/a-person-jogging-and-jumping-7297883/ | Pexels License，免费视频可下载使用，署名非必需 | 8 秒 |
| `samples/videos/walking_pexels.mp4` | walking | https://www.pexels.com/video/person-walking-3002456/ | Pexels License，免费视频可下载使用，署名非必需 | 8 秒 |
| `samples/videos/squat_pixabay.mp4` | squatting | https://pixabay.com/videos/squat-gym-fitness-squats-296404/ | Pixabay Content License，页面标注 Free for use & download | 8 秒 |

## 8 类动作合成示例

`samples/generated_action_examples/` 下提供 8 个合成骨架示例视频，每个默认动作类别一个，便于前端展示、文档演示和本地快速核对动作名称。生成脚本为 `scripts/generate_action_example_videos.py`。

这些视频是程序生成的火柴人骨架动画，不是真人实拍素材。它们适合验证“每类动作都有示例视频”和页面展示逻辑；不建议直接作为 YOLO 人体检测或真实动作分类准确率验收样本。

| 本地文件 | 动作标签 | 中文名称 | 说明 |
| --- | --- | --- | --- |
| `samples/generated_action_examples/standing_walking.mp4` | standing/walking | 站立/行走 | 左右脚交替摆动 |
| `samples/generated_action_examples/running.mp4` | running | 跑步 | 更高频的手脚摆动和身体起伏 |
| `samples/generated_action_examples/jumping.mp4` | jumping | 跳跃 | 身体上移、手脚外展 |
| `samples/generated_action_examples/squatting.mp4` | squatting | 深蹲 | 髋膝下沉与还原 |
| `samples/generated_action_examples/lunging.mp4` | lunging | 弓步 | 前后腿分离、重心下降 |
| `samples/generated_action_examples/push_ups.mp4` | push-ups | 俯卧撑 | 横向支撑、肘部屈伸 |
| `samples/generated_action_examples/sit_ups.mp4` | sit-ups | 仰卧起坐 | 躯干卷腹起落 |
| `samples/generated_action_examples/arm_swinging.mp4` | arm_swinging | 挥臂 | 双臂大幅摆动 |

重新生成命令：

```bash
./venv/bin/python scripts/generate_action_example_videos.py
```

## 许可参考

- Pexels License: https://www.pexels.com/license/
- Pixabay FAQ / Content License 说明: https://pixabay.com/service/faq/

## 重新下载命令

```bash
mkdir -p samples/videos
yt-dlp -f 'mp4[height<=720]/best[height<=720]/best' --download-sections '*0-8' --force-keyframes-at-cuts --merge-output-format mp4 -o 'samples/videos/running_jumping_pexels.%(ext)s' 'https://www.pexels.com/video/a-person-jogging-and-jumping-7297883/'
yt-dlp -f 'mp4[height<=720]/best[height<=720]/best' --download-sections '*0-8' --force-keyframes-at-cuts --merge-output-format mp4 -o 'samples/videos/walking_pexels.%(ext)s' 'https://www.pexels.com/video/person-walking-3002456/'
yt-dlp -f 'mp4[height<=720]/best[height<=720]/best' --download-sections '*0-8' --force-keyframes-at-cuts --merge-output-format mp4 -o 'samples/videos/squat_pixabay.%(ext)s' 'https://pixabay.com/videos/squat-gym-fitness-squats-296404/'
```
