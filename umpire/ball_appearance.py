"""Appearance checks for ball detections, independent of pitch geometry."""
from __future__ import annotations

import math
import cv2
import numpy as np

from .detector import Detection


def rejection_reason(frame: np.ndarray, detection: Detection, color_mode: str,
                     motion_supported: bool = False) -> str | None:
    """Reject weak/implausible boxes and, optionally, non-lime foreground.

    Colour alone cannot distinguish a tennis ball from turf. In lime mode a
    matching region must also stand out from its immediate surroundings.
    """
    if detection.conf < 0.10:
        return "confidence"
    height, width = frame.shape[:2]
    if detection.width < 2 or detection.height < 2:
        return "size"
    if not 0.22 <= detection.width / detection.height <= 4.5:
        return "shape"
    if detection.area > width * height * 0.03:
        return "size"
    if color_mode == "any":
        return None
    if color_mode != "lime":
        raise ValueError("Unknown ball colour mode")

    x1, y1 = max(0, math.floor(detection.x1)), max(0, math.floor(detection.y1))
    x2, y2 = min(width, math.ceil(detection.x2)), min(height, math.ceil(detection.y2))
    if x2 <= x1 or y2 <= y1:
        return "bounds"
    pad = max(4, round(max(x2 - x1, y2 - y1) * 0.75))
    left, top = max(0, x1-pad), max(0, y1-pad)
    right, bottom = min(width, x2+pad), min(height, y2+pad)
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    # OpenCV hue runs from 0 to 179. Include yellow-green tennis balls in
    # sunlight and greener versions in shade; do not require an exact hue.
    lime = ((hsv[..., 0] >= 22) & (hsv[..., 0] <= 70)
            & (hsv[..., 1] >= 65) & (hsv[..., 2] >= 95))
    inside = np.zeros(lime.shape, dtype=bool)
    inside[y1-top:y2-top, x1-left:x2-left] = True
    ring = ~inside
    fraction=float(np.mean(lime[inside]))
    if fraction < 0.20:
        # Fast blur occupies only part of a YOLO box. Allow a smaller bright
        # lime core only along an established moving track, never for births.
        supported=(motion_supported and detection.conf>=.30 and fraction>=.06 and np.any(ring)
                   and np.percentile(hsv[...,2][inside & lime],75)-np.median(hsv[...,2][ring])>=12)
        if not supported:
            return "colour"
    if np.any(ring) and np.mean(lime[ring]) > 0.35:
        foreground = np.percentile(hsv[..., 2][inside & lime], 75)
        background = np.median(hsv[..., 2][ring])
        if foreground - background < 10 and not (motion_supported and detection.conf >= .20):
            return "turf_contrast"
    return None
