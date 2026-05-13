#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-5001}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "未找到可用 Python: $PYTHON_BIN"
  echo "请先创建虚拟环境并安装依赖：python3 -m venv venv && venv/bin/pip install flask opencv-python ultralytics torch"
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "未找到 ffmpeg，处理后视频需要 ffmpeg 转为浏览器兼容的 H.264 MP4"
  echo "macOS 可执行：brew install ffmpeg"
  exit 1
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  if curl -fsS "http://127.0.0.1:$PORT/" >/dev/null 2>&1; then
    echo "服务已在运行: http://localhost:$PORT"
    exit 0
  fi

  echo "端口 $PORT 已被其他进程占用，请设置其他端口：PORT=5002 ./start.sh"
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN || true
  exit 1
fi

echo "启动 Pose Action MVP: http://localhost:$PORT"
"$PYTHON_BIN" - <<PY
from demo_with_upload import app

app.run(host="0.0.0.0", port=${PORT}, debug=False, threaded=True)
PY
