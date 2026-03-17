"""Visualization overlay for pose detection results."""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from vision.pose_infer import PoseResult, SKELETON_CONNECTIONS, SKELETON_COLORS


class PoseOverlay:
    """
    Draw pose detection results on images.

    Features:
    - Skeleton connections with joints
    - Bounding boxes with person IDs
    - Action labels with confidence
    """

    def __init__(
        self,
        keypoint_radius: int = 4,
        line_thickness: int = 2,
        font_scale: float = 0.6,
        show_confidence: bool = True,
    ):
        """
        Initialize overlay drawer.

        Args:
            keypoint_radius: Radius of keypoint circles
            line_thickness: Thickness of skeleton lines
            font_scale: Font scale for labels
            show_confidence: Whether to show confidence scores
        """
        self.keypoint_radius = keypoint_radius
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self.show_confidence = show_confidence

        # Color scheme (BGR)
        self.bbox_color = (0, 255, 0)  # Green
        self.text_color = (255, 255, 255)  # White
        self.keypoint_color = (0, 0, 255)  # Red

    def draw(
        self,
        image: np.ndarray,
        pose_results: List[PoseResult],
        action_labels: Optional[List[Tuple[str, float]]] = None,
    ) -> np.ndarray:
        """
        Draw pose results on image.

        Args:
            image: Input image (BGR format)
            pose_results: List of PoseResult objects
            action_labels: Optional list of (action_name, confidence) tuples

        Returns:
            Image with overlay drawn
        """
        output = image.copy()

        for i, pose in enumerate(pose_results):
            # Get action label if provided
            action_name = None
            action_conf = None
            if action_labels and i < len(action_labels):
                action_name, action_conf = action_labels[i]

            # Draw skeleton
            output = self._draw_skeleton(output, pose.keypoints)

            # Draw bounding box
            output = self._draw_bbox(output, pose, action_name, action_conf)

        return output

    def _draw_skeleton(self, image: np.ndarray, keypoints: List) -> np.ndarray:
        """Draw skeleton connections and keypoints."""
        # Draw connections first
        for idx, (i, j) in enumerate(SKELETON_CONNECTIONS):
            if i < len(keypoints) and j < len(keypoints):
                kp1 = keypoints[i]
                kp2 = keypoints[j]

                if kp1.confidence > 0.3 and kp2.confidence > 0.3:
                    color = SKELETON_COLORS[idx] if idx < len(SKELETON_COLORS) else (200, 200, 200)
                    cv2.line(
                        image,
                        (int(kp1.x), int(kp1.y)),
                        (int(kp2.x), int(kp2.y)),
                        color,
                        self.line_thickness,
                    )

        # Draw keypoints on top
        for kp in keypoints:
            if kp.confidence > 0.3:
                cv2.circle(
                    image,
                    (int(kp.x), int(kp.y)),
                    self.keypoint_radius,
                    self.keypoint_color,
                    -1,
                )

        return image

    def _draw_bbox(
        self,
        image: np.ndarray,
        pose: PoseResult,
        action_name: Optional[str] = None,
        action_conf: Optional[float] = None,
    ) -> np.ndarray:
        """Draw bounding box with ID and action label."""
        x1, y1, x2, y2 = [int(v) for v in pose.bbox]

        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), self.bbox_color, self.line_thickness)

        # Prepare label
        label_parts = []
        if pose.person_id is not None:
            label_parts.append(f"ID:{pose.person_id}")
        if action_name:
            if self.show_confidence and action_conf is not None:
                label_parts.append(f"{action_name} ({action_conf:.2f})")
            else:
                label_parts.append(action_name)

        if label_parts:
            label = " | ".join(label_parts)

            # Calculate text position
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
            )

            # Draw text background
            cv2.rectangle(
                image,
                (x1, y1 - text_height - 10),
                (x1 + text_width + 10, y1),
                self.bbox_color,
                -1,
            )

            # Draw text
            cv2.putText(
                image,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                self.text_color,
                1,
            )

        return image

    def draw_fps(self, image: np.ndarray, fps: float) -> np.ndarray:
        """Draw FPS counter on image."""
        label = f"FPS: {fps:.1f}"
        cv2.putText(
            image,
            label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        return image

    def draw_action_summary(
        self,
        image: np.ndarray,
        action_counts: dict,
        position: Tuple[int, int] = (10, 60),
    ) -> np.ndarray:
        """Draw action summary on image."""
        y_offset = position[1]

        for action, count in action_counts.items():
            label = f"{action}: {count}"
            cv2.putText(
                image,
                label,
                (position[0], y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            y_offset += 20

        return image