# 测试样本视频

本目录用于当前 Flask 上传检测页面的本机回归测试。视频文件体积较大，受 `.gitignore` 的 `*.mp4` 规则保护，不纳入 git 提交；如需重新拉取，可按下方来源 URL 使用 `yt-dlp` 下载并裁剪到约 8 秒。

## 样本清单

| 本地文件 | 动作标签 | 来源 | 许可说明 | 时长 |
| --- | --- | --- | --- | --- |
| `samples/videos/running_jumping_pexels.mp4` | running / jumping | https://www.pexels.com/video/a-person-jogging-and-jumping-7297883/ | Pexels License，免费视频可下载使用，署名非必需 | 8 秒 |
| `samples/videos/walking_pexels.mp4` | walking | https://www.pexels.com/video/person-walking-3002456/ | Pexels License，免费视频可下载使用，署名非必需 | 8 秒 |
| `samples/videos/squat_pixabay.mp4` | squatting | https://pixabay.com/videos/squat-gym-fitness-squats-296404/ | Pixabay Content License，页面标注 Free for use & download | 8 秒 |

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
