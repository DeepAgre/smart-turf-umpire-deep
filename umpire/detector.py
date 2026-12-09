"""Ball and person detection wrappers around the existing YOLO checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ultralytics import YOLO


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0], dtype=float)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def bottom_center(self) -> np.ndarray:
        return np.array([(self.x1 + self.x2) / 2.0, self.y2], dtype=float)

    def to_dict(self) -> dict:
        return {
            "box": [round(v, 1) for v in self.box],
            "conf": round(float(self.conf), 3),
        }


class YoloDetector:
    """Thin wrapper: one checkpoint, one frame, a list of boxes."""

    def __init__(
        self,
        weights: str,
        imgsz: int = 960,
        conf: float = 0.25,
        device: str = "0",
        classes: Optional[Sequence[int]] = None,
    ) -> None:
        self.weights = weights
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        if str(device).isdigit():
            import torch
            device = device if torch.cuda.is_available() else "cpu"
        self.device = device
        self._model = YOLO(weights)
        if classes is not None:
            self.classes = list(classes)
        else:
            names = self._model.names
            class_names = names if isinstance(names, dict) else dict(enumerate(names))
            normalized = {int(index): str(name).strip().lower() for index, name in class_names.items()}
            ball_ids = [index for index, name in normalized.items() if name in {"ball", "sports ball"}]
            self.classes = ball_ids or None
        self.calls = 0
        self.boxes_returned = 0

    def detect(self, frame: np.ndarray, imgsz: Optional[int] = None) -> list[Detection]:
        self.calls += 1
        results = self._model.predict(
            frame,
            imgsz=imgsz or self.imgsz,
            conf=self.conf,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )
        out: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                out.append(Detection(float(x1), float(y1), float(x2), float(y2), float(box.conf[0])))
        out.sort(key=lambda d: d.conf, reverse=True)
        self.boxes_returned += len(out)
        return out


class Detectors:
    """The two models the umpire needs: the ball model and a COCO person model."""

    def __init__(
        self,
        ball_weights: str,
        person_weights: str,
        ball_imgsz: int = 960,
        ball_conf: float = 0.2,
        person_imgsz: int = 640,
        person_conf: float = 0.35,
        device: str = "0",
        with_person: bool = True,
    ) -> None:
        self.ball = YoloDetector(ball_weights, ball_imgsz, ball_conf, device)
        self.person: Optional[YoloDetector] = (
            YoloDetector(person_weights, person_imgsz, person_conf, device, classes=[0])
            if with_person
            else None
        )

    def ball_detections(self, frame: np.ndarray) -> list[Detection]:
        return self.ball.detect(frame)

    def nearby_ball(self, frame, center, radius):
        """Recheck a predicted neighborhood at a larger scale with the same weights."""
        h, w = frame.shape[:2]
        x, y = map(int, center)
        l, r = max(0, x-radius), min(w, x+radius)
        t, b = max(0, y-radius), min(h, y+radius)
        if r-l < radius or b-t < radius:
            return []
        return [Detection(d.x1+l, d.y1+t, d.x2+l, d.y2+t, d.conf)
                for d in self.ball.detect(frame[t:b, l:r], imgsz=640)]

    def pitch_ball(self, frame, calibration):
        """Search native-scale tiles around the middle line when the full view misses."""
        p1, p2 = np.asarray(calibration.p1), np.asarray(calibration.p2)
        midpoint = (p1 + p2) / 2
        radius = int(np.clip(calibration.length_px * 0.65, 144, 300))
        # Cover both ends of the line, including the bowler-side approach.
        direction = calibration.normal * (1 if calibration.bowler_is_positive else -1)
        centers = (midpoint, midpoint + direction * radius)
        return sorted((d for center in centers for d in self.nearby_ball(frame, center, radius)),
                      key=lambda d: d.conf, reverse=True)

    def person_detections(self, frame: np.ndarray) -> list[Detection]:
        if self.person is None:
            return []
        return self.person.detect(frame)
