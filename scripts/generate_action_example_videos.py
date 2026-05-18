"""Generate synthetic action example videos for the 8 default action classes."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


OUTPUT_DIR = Path("samples/generated_action_examples")
WIDTH = 640
HEIGHT = 360
FPS = 24
DURATION_SECONDS = 4
FRAMES = FPS * DURATION_SECONDS

ACTION_LABELS = [
    ("standing/walking", "standing_walking", "standing / walking"),
    ("running", "running", "running"),
    ("jumping", "jumping", "jumping"),
    ("squatting", "squatting", "squatting"),
    ("lunging", "lunging", "lunging"),
    ("push-ups", "push_ups", "push-ups"),
    ("sit-ups", "sit_ups", "sit-ups"),
    ("arm_swinging", "arm_swinging", "arm swinging"),
]

SKELETON = [
    ("head", "neck"),
    ("neck", "left_shoulder"),
    ("neck", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("neck", "hip"),
    ("hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


def write_text(frame: np.ndarray, action_name: str, frame_idx: int):
    cv2.rectangle(frame, (24, 22), (326, 88), (9, 17, 31), -1)
    cv2.putText(frame, f"Action: {action_name}", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (32, 211, 255), 2)
    cv2.putText(frame, f"Frame: {frame_idx + 1:03d}/{FRAMES}", (40, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 230, 242), 1)


def base_standing(t: float) -> dict[str, tuple[float, float]]:
    sway = math.sin(t * 2 * math.pi) * 5
    return {
        "head": (320 + sway, 82),
        "neck": (320 + sway, 122),
        "left_shoulder": (282 + sway, 132),
        "right_shoulder": (358 + sway, 132),
        "left_elbow": (268 + sway, 188),
        "right_elbow": (372 + sway, 188),
        "left_wrist": (260 + sway, 240),
        "right_wrist": (380 + sway, 240),
        "hip": (320 + sway, 214),
        "left_knee": (292 + sway, 282),
        "right_knee": (348 + sway, 282),
        "left_ankle": (286 + sway, 334),
        "right_ankle": (354 + sway, 334),
    }


def pose_for(action: str, i: int) -> dict[str, tuple[float, float]]:
    t = i / FRAMES
    phase = math.sin(t * 2 * math.pi)
    phase2 = math.sin(t * 4 * math.pi)
    p = base_standing(t)

    if action == "standing/walking":
        step = phase * 24
        p["left_knee"] = (292 + step * 0.45, 282)
        p["right_knee"] = (348 - step * 0.45, 282)
        p["left_ankle"] = (286 + step, 334)
        p["right_ankle"] = (354 - step, 334)
        p["left_elbow"] = (268 - step * 0.35, 188)
        p["right_elbow"] = (372 + step * 0.35, 188)
        p["left_wrist"] = (260 - step * 0.5, 240)
        p["right_wrist"] = (380 + step * 0.5, 240)

    elif action == "running":
        step = phase2 * 44
        body_y = -abs(phase2) * 12
        for k, (x, y) in p.items():
            p[k] = (x, y + body_y)
        p["left_knee"] = (292 + step * 0.5, 274 + body_y)
        p["right_knee"] = (348 - step * 0.5, 274 + body_y)
        p["left_ankle"] = (286 + step, 330 + body_y)
        p["right_ankle"] = (354 - step, 330 + body_y)
        p["left_elbow"] = (268 - step * 0.45, 176 + body_y)
        p["right_elbow"] = (372 + step * 0.45, 176 + body_y)
        p["left_wrist"] = (260 - step * 0.75, 216 + body_y)
        p["right_wrist"] = (380 + step * 0.75, 216 + body_y)

    elif action == "jumping":
        jump = max(0, math.sin(t * 4 * math.pi)) * 70
        spread = max(0, math.sin(t * 4 * math.pi)) * 34
        for k, (x, y) in p.items():
            p[k] = (x, y - jump)
        p["left_wrist"] = (260 - spread, 190 - jump)
        p["right_wrist"] = (380 + spread, 190 - jump)
        p["left_ankle"] = (286 - spread, 334 - jump)
        p["right_ankle"] = (354 + spread, 334 - jump)

    elif action == "squatting":
        down = (1 - math.cos(t * 4 * math.pi)) / 2
        p["head"] = (320, 82 + down * 76)
        p["neck"] = (320, 122 + down * 76)
        p["left_shoulder"] = (282, 132 + down * 76)
        p["right_shoulder"] = (358, 132 + down * 76)
        p["hip"] = (320, 214 + down * 86)
        p["left_knee"] = (276, 282 + down * 16)
        p["right_knee"] = (364, 282 + down * 16)
        p["left_ankle"] = (286, 334)
        p["right_ankle"] = (354, 334)
        p["left_elbow"] = (270, 188 + down * 70)
        p["right_elbow"] = (370, 188 + down * 70)
        p["left_wrist"] = (254, 238 + down * 42)
        p["right_wrist"] = (386, 238 + down * 42)

    elif action == "lunging":
        lunge = (1 - math.cos(t * 4 * math.pi)) / 2
        p["hip"] = (320, 226 + lunge * 34)
        p["left_knee"] = (250, 286 + lunge * 38)
        p["left_ankle"] = (212, 334)
        p["right_knee"] = (384, 292 + lunge * 12)
        p["right_ankle"] = (420, 334)
        p["head"] = (320, 90 + lunge * 28)
        p["neck"] = (320, 130 + lunge * 28)
        p["left_shoulder"] = (282, 140 + lunge * 28)
        p["right_shoulder"] = (358, 140 + lunge * 28)

    elif action == "arm_swinging":
        swing = phase2 * 78
        p["left_elbow"] = (276 - swing * 0.35, 174)
        p["right_elbow"] = (364 + swing * 0.35, 174)
        p["left_wrist"] = (260 - swing, 150 + abs(swing) * 0.35)
        p["right_wrist"] = (380 + swing, 150 + abs(swing) * 0.35)

    elif action == "push-ups":
        bend = (1 - math.cos(t * 4 * math.pi)) / 2
        y = 224 + bend * 42
        p = {
            "head": (430, y - 42),
            "neck": (390, y - 28),
            "left_shoulder": (370, y - 22),
            "right_shoulder": (370, y - 22),
            "left_elbow": (338, y + 12 + bend * 24),
            "right_elbow": (338, y + 12 + bend * 24),
            "left_wrist": (320, 318),
            "right_wrist": (320, 318),
            "hip": (270, y - 8),
            "left_knee": (215, y + 30),
            "right_knee": (215, y + 30),
            "left_ankle": (166, 318),
            "right_ankle": (166, 318),
        }

    elif action == "sit-ups":
        curl = (1 - math.cos(t * 4 * math.pi)) / 2
        p = {
            "head": (390 - curl * 74, 250 - curl * 98),
            "neck": (360 - curl * 54, 265 - curl * 82),
            "left_shoulder": (344 - curl * 48, 270 - curl * 72),
            "right_shoulder": (344 - curl * 48, 270 - curl * 72),
            "left_elbow": (332 - curl * 42, 292 - curl * 60),
            "right_elbow": (332 - curl * 42, 292 - curl * 60),
            "left_wrist": (320 - curl * 34, 310 - curl * 48),
            "right_wrist": (320 - curl * 34, 310 - curl * 48),
            "hip": (285, 306),
            "left_knee": (230, 266),
            "right_knee": (230, 266),
            "left_ankle": (172, 306),
            "right_ankle": (172, 306),
        }

    return p


def draw_pose(frame: np.ndarray, points: dict[str, tuple[float, float]]):
    for a, b in SKELETON:
        p1 = tuple(int(v) for v in points[a])
        p2 = tuple(int(v) for v in points[b])
        cv2.line(frame, p1, p2, (32, 211, 255), 4, cv2.LINE_AA)
    for x, y in points.values():
        cv2.circle(frame, (int(x), int(y)), 7, (34, 197, 94), -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(int(v) for v in points["head"]), 15, (248, 250, 252), 2, cv2.LINE_AA)


def make_frame(action: str, display_name: str, frame_idx: int) -> np.ndarray:
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:] = (16, 24, 39)
    cv2.rectangle(frame, (0, 302), (WIDTH, HEIGHT), (21, 32, 52), -1)
    cv2.line(frame, (0, 302), (WIDTH, 302), (47, 65, 91), 2)
    points = pose_for(action, frame_idx)
    draw_pose(frame, points)
    write_text(frame, display_name, frame_idx)
    return frame


def generate_video(action: str, slug: str, display_name: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUTPUT_DIR / f"{slug}.avi"
    mp4_path = OUTPUT_DIR / f"{slug}.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer for {raw_path}")
    for i in range(FRAMES):
        writer.write(make_frame(action, display_name, i))
    writer.release()

    cap = cv2.VideoCapture(str(raw_path))
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer for {mp4_path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    cap.release()
    writer.release()
    raw_path.unlink(missing_ok=True)
    return mp4_path


def main():
    generated = []
    for action, slug, display_name in ACTION_LABELS:
        generated.append(generate_video(action, slug, display_name))
    print("\n".join(str(path) for path in generated))


if __name__ == "__main__":
    main()
