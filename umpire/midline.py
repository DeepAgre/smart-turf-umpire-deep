"""Single-line calibration for the underarm turf no-ball rule.

Our turf has exactly one transverse line in the middle of the pitch.  The
rule is decided by *which side of that line the ball first touches the
ground*: a first bounce on the batsman's side is legal, a first bounce on the
bowler's side is a no-ball.

Calibration is therefore deliberately small:

* two clicked points on the line itself (the line is straight in the image,
  so two points are enough - perspective only changes its slope), and
* one clicked reference point clearly on the bowler's side, which fixes which
  half of the image the ball came from.  Without that reference a line has no
  orientation at all, and "bowler side" would be a coin flip.

Confirmed ground contacts can also be mapped into normalized pitch
coordinates. Ball tracking and decision distances stay in source pixels.

The exact-line convention (ball landing on the line) is configurable because
the turf's own convention is not confirmed yet; the default is REVIEW.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import geometry as geo

SIDES = ("bowler", "batsman", "on_line")
CONVENTIONS = ("review", "legal", "no_ball")


@dataclass
class MiddleLineCalibration:
    """The single transverse middle line plus which side is the bowler's."""

    p1: list[float]
    p2: list[float]
    bowler_reference: Optional[list[float]] = None
    bowler_is_positive: bool = True
    line_convention: str = "review"
    band_px: float = 6.0
    verified: bool = False
    source: str = ""
    notes: str = ""
    video: str = ""
    image_size: Optional[list[int]] = None
    reference_frame: int = 0
    created_at: Optional[str] = None

    batsman_point: Optional[list[float]] = None
    release_point: Optional[list[float]] = None
    pitch: Optional[list[list[float]]] = None
    pitch_complete: bool = False

    line: np.ndarray = field(init=False, repr=False)
    normal: np.ndarray = field(init=False, repr=False)
    length_px: float = field(init=False)

    def __post_init__(self) -> None:
        self.p1 = [float(self.p1[0]), float(self.p1[1])]
        self.p2 = [float(self.p2[0]), float(self.p2[1])]
        self.line = geo.line_from_points(self.p1, self.p2)
        self.normal = geo.unit_normal(self.line)
        self.length_px = geo.segment_length(self.p1, self.p2)
        if self.line_convention not in CONVENTIONS:
            self.line_convention = "review"
        self.band_px = max(0.0, float(self.band_px))
        if self.pitch is not None:
            polygon = np.asarray(self.pitch, dtype=np.float32)
            if (polygon.shape != (4, 2) or not np.isfinite(polygon).all()
                    or not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 1):
                raise ValueError("Mark four pitch corners in order around the perimeter")
        if self.bowler_reference is not None:
            self.bowler_reference = [float(self.bowler_reference[0]), float(self.bowler_reference[1])]
            # The reference point settles the orientation: the side it lies on
            # is the bowler's side, whatever the click order was.
            sign = geo.signed_distance(self.line, self.bowler_reference)
            if abs(sign) > 1e-6:
                self.bowler_is_positive = sign > 0

    # ------------------------------------------------------------------ maths
    def signed_bowler_px(self, p: Sequence[float]) -> float:
        """Signed pixel distance to the line, positive on the bowler's side."""
        d = geo.signed_distance(self.line, p)
        return float(d if self.bowler_is_positive else -d)

    def normalized_ground_contact(self, point: Sequence[float]) -> Optional[list[float]]:
        """Return width and length fractions, with length zero at the bowler."""
        if not self.verified or self.pitch is None:
            return None
        corners = np.asarray(self.pitch, dtype=np.float32)
        sides = [self.side_of(corner) for corner in corners]
        for start in range(4):
            order = [(start + i) % 4 for i in range(4)]
            if [sides[i] for i in order] == ["bowler", "bowler", "batsman", "batsman"]:
                target = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
                matrix = cv2.getPerspectiveTransform(corners[order], target)
                projected = matrix @ np.array([*point, 1.0])
                if np.isfinite(projected).all() and abs(projected[2]) > 1e-9:
                    return (projected[:2] / projected[2]).round(5).tolist()
        return None

    def side_of(self, p: Sequence[float]) -> str:
        d = self.signed_bowler_px(p)
        if abs(d) <= self.band_px:
            return "on_line"
        return "bowler" if d > 0 else "batsman"

    def param(self, p: Sequence[float]) -> float:
        """Position along the line: 0 at p1, 1 at p2 (extrapolated allowed)."""
        return geo.param_along(self.p1, self.p2, p)

    def extent_ok(self, p: Sequence[float], margin: float = 0.5) -> bool:
        """Is ``p`` laterally within the calibrated line (plus a margin)?"""
        t = self.param(p)
        return -margin <= t <= 1.0 + margin

    @property
    def provisional(self) -> bool:
        return not self.verified

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "version": 2,
            "release_point": self.release_point,
            "batsman_point": self.batsman_point,
            "rule": "underarm_turf_first_bounce",
            "p1": list(self.p1),
            "p2": list(self.p2),
            "bowler_reference": list(self.bowler_reference) if self.bowler_reference else None,
            "bowler_is_positive": bool(self.bowler_is_positive),
            "line_convention": self.line_convention,
            "band_px": self.band_px,
            "verified": bool(self.verified),
            "source": self.source,
            "notes": self.notes,
            "video": self.video,
            "image_size": self.image_size,
            "created_at": self.created_at,
            "reference_frame": self.reference_frame,
            "pitch": self.pitch,
            "pitch_complete": self.pitch_complete,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MiddleLineCalibration":
        return cls(
            batsman_point=data.get("batsman_point"),
            release_point=data.get("release_point"),
            p1=data["p1"],
            p2=data["p2"],
            bowler_reference=data.get("bowler_reference"),
            bowler_is_positive=bool(data.get("bowler_is_positive", True)),
            line_convention=str(data.get("line_convention", "review")),
            band_px=float(data.get("band_px", 6.0)),
            verified=bool(data.get("verified", False)),
            source=str(data.get("source", "")),
            notes=str(data.get("notes", "")),
            video=str(data.get("video", "")),
            image_size=data.get("image_size"),
            created_at=data.get("created_at"),
            reference_frame=int(data.get("reference_frame", 0)),
            pitch=data.get("pitch"),
            pitch_complete=bool(data.get("pitch_complete", False)),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        data["created_at"] = data["created_at"] or datetime.now().isoformat(timespec="seconds")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MiddleLineCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ----------------------------------------------------------------- drawing
    def draw(self, frame: np.ndarray, labels: bool = True) -> None:
        """Draw the line, its tolerance band and the two sides."""
        h, w = frame.shape[:2]
        self._shade_sides(frame)
        if self.pitch is not None:
            cv2.polylines(frame, [np.rint(self.pitch).astype(np.int32)], True, (80, 225, 255), 2, cv2.LINE_AA)
        a = self._extended(0)
        b = self._extended(1)
        cv2.line(frame, a, b, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(frame, a, b, (60, 200, 255), 1, cv2.LINE_AA)

        # The "on the line" band: two offsets of the line.
        if self.band_px >= 1.0:
            n = self.normal * (self.band_px if self.bowler_is_positive else -self.band_px)
            for sign in (1.0, -1.0):
                off = (n * sign).astype(int)
                cv2.line(frame, (a[0] + off[0], a[1] + off[1]), (b[0] + off[0], b[1] + off[1]),
                         (120, 220, 255), 1, cv2.LINE_4)

        if labels:
            f = max(0.45, w / 2400.0)
            for side, text, color in (
                (1.0, "BOWLER SIDE  (first bounce here = NO-BALL)", (90, 120, 255)),
                (-1.0, "BATSMAN SIDE  (first bounce here = LEGAL)", (120, 235, 140)),
            ):
                s = side * (1.0 if self.bowler_is_positive else -1.0)
                anchor = np.array(self._extended(0.5), dtype=float) + self.normal * s * 46.0
                xy = (int(anchor[0]), int(anchor[1]))
                cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, f * 0.62, (10, 12, 16), 3, cv2.LINE_AA)
                cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, f * 0.62, color, 1, cv2.LINE_AA)

        for p, color in ((self.p1, (255, 255, 255)), (self.p2, (255, 255, 255))):
            cv2.circle(frame, (int(round(p[0])), int(round(p[1]))), 5, color, -1, cv2.LINE_AA)
        if self.bowler_reference is not None:
            xy = (int(round(self.bowler_reference[0])), int(round(self.bowler_reference[1])))
            cv2.drawMarker(frame, xy, (90, 120, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)

    def _shade_sides(self, frame: np.ndarray) -> None:
        """Very light tint on each half so the two sides read at a glance."""
        h, w = frame.shape[:2]
        strip = np.zeros((h, w, 3), np.uint8)
        # Build the half-plane polygons from the line extended past the frame.
        a = self._extended_at(0.0, 4.0)
        b = self._extended_at(1.0, 4.0)
        for color, sign in (((50, 40, 110), 1.0), ((40, 70, 45), -1.0)):
            s = sign * (1.0 if self.bowler_is_positive else -1.0)
            pts = np.array([a, b, b + self.normal * 4000 * s, a + self.normal * 4000 * s], dtype=np.int32)
            cv2.fillPoly(strip, [pts], color)
        frame[:] = cv2.addWeighted(frame, 1.0, strip, 0.16, 0)

    # --------------------------------------------------------------- geometry
    def _extended(self, t: float) -> tuple[int, int]:
        p = self._extended_at(t, 0.0)
        return int(round(p[0])), int(round(p[1]))

    def _extended_at(self, t: float, extra: float) -> np.ndarray:
        lo, hi = (-extra, 1.0 + extra) if extra else (0.0, 1.0)
        p = np.array(self.p1, float) + (np.array(self.p2, float) - np.array(self.p1, float)) * (lo + t * (hi - lo))
        return p


def calibration_from_click(payload: dict, video: str = "") -> MiddleLineCalibration:
    """Build a calibration from dashboard input.

    ``line`` holds two clicked points, ``bowler_reference`` one point on the
    bowler's side.  ``bowler_is_positive`` is only a fallback when the
    reference point is missing (the UI should always send it).
    """
    line = payload["line"]
    if len(line) < 2:
        raise ValueError("the middle line needs two points")
    return MiddleLineCalibration(
        batsman_point=payload.get("batsman_point"),
        release_point=payload.get("release_point"),
        p1=line[0],
        p2=line[1],
        bowler_reference=payload.get("bowler_reference"),
        bowler_is_positive=bool(payload.get("bowler_is_positive", True)),
        line_convention=str(payload.get("line_convention", "review")),
        band_px=float(payload.get("band_px", 6.0)),
        verified=bool(payload.get("verified", False)),
        source=str(payload.get("source", "dashboard")),
        notes=str(payload.get("notes", "")),
        video=video or str(payload.get("video", "")),
        image_size=payload.get("image_size"),
        reference_frame=int(payload.get("reference_frame", 0)),
        created_at=datetime.now().isoformat(timespec="seconds"),
        pitch=payload.get("pitch"),
        pitch_complete=bool(payload.get("pitch_complete", False)),
    )
