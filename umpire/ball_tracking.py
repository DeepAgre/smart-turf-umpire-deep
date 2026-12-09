"""Track ball detector candidates through a selected video interval.

This module intentionally has no pitch calibration, delivery segmentation, or
umpire decision logic. It detects candidates on every source frame, associates
nearby detections over time, and writes an annotated copy of the clip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from pathlib import Path
import math
import time
import json

import cv2
import numpy as np

from .detector import Detection, YoloDetector
from .ball_appearance import rejection_reason
from .ball_search import AdaptiveBallSearch, recover_track_onsets, recover_track_ends
from .trajectory import build_trajectories
from .bounce_review import bounce_events_for_trace, draw_bounce_marker
from .tracklet_linking import link_trace, path_id, primary_path


@dataclass
class CandidateTrack:
    track_id: int
    detection: Detection
    center: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    hits: int = 1
    missed: int = 0
    confirmed: bool = False
    trail: list[tuple[int, float, float]] = field(default_factory=list)
    peak_confidence: float = 0.0


class BallCandidateTracker:
    """Greedy constant-velocity association for per-frame YOLO candidates."""

    def __init__(self, max_gap: int = 4, frame_width: int = 1920) -> None:
        self.max_gap = max_gap
        self.frame_width = frame_width
        self.frame_index = -1
        self.next_id = 1
        self.tracks: list[CandidateTrack] = []
        self.primary_id: int | None = None
        self.displayed_ids: set[int] = set()
        self.confirmed_ids: set[int] = set()

    @property
    def visible_tracks(self) -> list[CandidateTrack]:
        return [t for t in self.tracks if t.track_id == self.primary_id and not t.missed and t.confirmed]

    def motion_supported(self, detection: Detection) -> bool:
        """Narrow appearance exception along the confirmed primary's motion."""
        for track in self.tracks:
            if (track.track_id!=self.primary_id or not track.confirmed or track.missed>2
                    or detection.conf<.20 or np.linalg.norm(track.velocity)<2):
                continue
            if max(detection.area,track.detection.area)/max(1,min(detection.area,track.detection.area))>3:
                continue
            predicted = track.center + track.velocity*(track.missed+1)
            gate = max(12, min(self.frame_width*.025,
                              np.linalg.norm(track.velocity)*.8 + min(detection.width, detection.height)))
            if np.linalg.norm(detection.center-predicted) <= gate:
                return True
        return False

    @staticmethod
    def _moving(track: CandidateTrack) -> bool:
        recent = np.array([[x, y] for _, x, y in track.trail[-6:]], dtype=float)
        if len(recent) < 3:
            return False
        displacement = float(np.linalg.norm(recent[-1] - recent[0]))
        distance = float(np.linalg.norm(np.diff(recent, axis=0), axis=1).sum())
        diameter = min(track.detection.width, track.detection.height)
        return displacement >= max(4, diameter * 0.7) and displacement >= distance * 0.5

    def update(self, detections: list[Detection]) -> dict[int, CandidateTrack]:
        self.frame_index += 1
        pairs = []
        for track_index, track in enumerate(self.tracks):
            predicted = track.center + track.velocity * (track.missed + 1)
            for detection_index, detection in enumerate(detections):
                point = detection.center
                size_ratio = max(detection.area, track.detection.area) / max(1, min(detection.area, track.detection.area))
                if size_ratio > 5:
                    continue
                distance = float(np.linalg.norm(point - predicted))
                box_scale = max(12.0, math.hypot(detection.width, detection.height) * 2.5)
                gate = min(self.frame_width * .12,
                           max(self.frame_width * .03, box_scale, float(np.linalg.norm(track.velocity)) * 1.5)
                           * math.sqrt(track.missed + 1))
                if distance <= gate:
                    pairs.append((distance / gate - 0.03 * detection.conf, track_index, detection_index))
                elif track.confirmed and track.missed <= 1 and detection.conf >= .30:
                    # A bounce or bat contact invalidates the old velocity.
                    # A strong nearby measurement can reset it, within a bound.
                    turn_gate = min(self.frame_width*.10, max(self.frame_width*.025,
                                    float(np.linalg.norm(track.velocity))*1.8,
                                    math.hypot(detection.width, detection.height)*3))
                    nearby = float(np.linalg.norm(point-track.center))
                    if nearby <= turn_gate:
                        pairs.append((1.1 + nearby/turn_gate, track_index, detection_index))

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        assignments: dict[int, CandidateTrack] = {}
        for _, track_index, detection_index in sorted(pairs):
            if track_index in used_tracks or detection_index in used_detections:
                continue
            track = self.tracks[track_index]
            detection = detections[detection_index]
            point = detection.center
            measured = (point - track.center) / (track.missed + 1)
            turned = float(np.dot(measured, track.velocity)) < 0
            track.velocity = measured if track.hits == 1 or turned else 0.25 * track.velocity + 0.75 * measured
            track.center = point
            track.detection = detection
            track.hits += 1
            track.peak_confidence = max(track.peak_confidence, detection.conf)
            track.missed = 0
            track.trail.append((self.frame_index, float(point[0]), float(point[1])))
            track.trail = track.trail[-32:]
            track.confirmed = track.confirmed or (track.peak_confidence >= .30 and self._moving(track))
            assignments[detection_index] = track
            used_tracks.add(track_index)
            used_detections.add(detection_index)

        for index, track in enumerate(self.tracks):
            if index not in used_tracks:
                track.missed += 1
        self.tracks = [track for track in self.tracks if track.missed <= (self.max_gap if track.confirmed else 2)]

        for detection_index, detection in enumerate(detections):
            if detection_index in used_detections:
                continue
            # Weak release measurements may start tentative paths. They stay
            # invisible until movement and at least one strong hit confirm them.
            if detection.conf < .10 or len(self.tracks) >= 12:
                continue
            center = detection.center
            track = CandidateTrack(self.next_id, detection, center,
                                   trail=[(self.frame_index, float(center[0]), float(center[1]))],
                                   peak_confidence=detection.conf)
            self.next_id += 1
            self.tracks.append(track)
            assignments[detection_index] = track
        if not any(t.track_id == self.primary_id for t in self.tracks):
            candidates = [t for t in self.tracks if t.confirmed and not t.missed]
            self.primary_id = max(candidates, key=lambda t: (min(t.hits, 8), t.detection.conf)).track_id if candidates else None
        self.displayed_ids.update(t.track_id for t in self.visible_tracks)
        self.confirmed_ids.update(t.track_id for t in self.tracks if t.confirmed)
        return assignments


def _draw_trail(output, tail, current_frame, fps):
    # Straight measured segments preserve real bounces; no spline invents a
    # smooth arc through bat contact. Dashed sections indicate missing frames.
    scale = max(.65, output.shape[1]/1920)
    lifetime = max(1, round(fps*1.2))
    tail = [point for point in tail if current_frame-point[0] <= lifetime]
    strokes = []
    for a, b in zip(tail, tail[1:]):
        gap = b[0]-a[0]
        fitted = len(a) > 3 and len(b) > 3
        if fitted and a[4] != b[4] and gap != 1:
            continue
        if gap > max(2, round(fps*.15)):
            continue
        pa, pb = np.array(a[1:3]), np.array(b[1:3])
        age = max(0., 1-(current_frame-b[0])/lifetime)
        color = tuple(int(v*(.4+.6*age)) for v in (255, 220, 65))
        if fitted and (a[3] == "interpolated" or b[3] == "interpolated"):
            color = (60, 180, 240)
        pieces = [(pa, pb)]
        if gap > 1 and not fitted:
            length = np.linalg.norm(pb-pa)
            steps = max(1, math.ceil(length/max(6, 10*scale)))
            pieces = [(pa+(pb-pa)*i/steps, pa+(pb-pa)*min(1,(i+.5)/steps)) for i in range(steps)]
        for left, right in pieces:
            p1, p2 = tuple(np.round(left).astype(int)), tuple(np.round(right).astype(int))
            strokes.append((p1,p2,color,max(1,round((2+age)*scale))))
    # Paint all outlines first so successive segments do not put black seams
    # over the already painted centre of the trajectory.
    for p1,p2,_,_ in strokes:
        cv2.line(output,p1,p2,(22,38,48),max(3,round(6*scale)),cv2.LINE_AA)
    for p1,p2,color,thickness in strokes:
        cv2.line(output,p1,p2,color,thickness,cv2.LINE_AA)
    if tail and len(tail[0]) == 3:
        for _, x, y in tail[::3]:
            cv2.circle(output, (round(x), round(y)), max(1, round(2*scale)), (235, 245, 255), -1, cv2.LINE_AA)


def _paint(frame: np.ndarray, tracker: BallCandidateTracker, current_frame=0, fps=30,
           history=None, estimate=None, smoothed=False) -> np.ndarray:
    output = frame.copy()
    scale = max(.65, output.shape[1]/1920)
    tracks = tracker.visible_tracks
    if history:
        _draw_trail(output, history, current_frame, fps)
    for track in tracks:
        if not history:
            _draw_trail(output, track.trail, current_frame, fps)
        detection = track.detection
        x1, y1, x2, y2 = (int(round(v)) for v in detection.box)
        # Readable corner brackets leave the actual ball unobscured.
        pad = max(4, round(6*scale)); arm = max(5, round(9*scale))
        x1, y1, x2, y2 = x1-pad, y1-pad, x2+pad, y2+pad
        color = (80, 250, 170)
        for x, y, dx, dy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
            cv2.line(output, (x,y), (x+dx*arm,y), (15,35,28), max(3,round(5*scale)), cv2.LINE_AA)
            cv2.line(output, (x,y), (x,y+dy*arm), (15,35,28), max(3,round(5*scale)), cv2.LINE_AA)
            cv2.line(output, (x,y), (x+dx*arm,y), color, max(1,round(2*scale)), cv2.LINE_AA)
            cv2.line(output, (x,y), (x,y+dy*arm), color, max(1,round(2*scale)), cv2.LINE_AA)
        label = f"BALL  {detection.conf:.0%}"
        font_scale = .55*scale
        (tw,th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1,round(scale)))
        lx = max(0, min(output.shape[1]-tw-16, x1))
        ly = max(th+12, min(output.shape[0]-baseline-8, y1-10))
        cv2.rectangle(output, (lx,ly-th-8), (lx+tw+12,ly+baseline+4), (20,35,28), -1)
        cv2.putText(output, label, (lx+6,ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color, max(1,round(scale)), cv2.LINE_AA)
    if estimate is not None:
        point = tuple(np.round(estimate).astype(int))
        cv2.circle(output, point, max(5,round(9*scale)), (60,180,240), max(1,round(2*scale)), cv2.LINE_AA)
    state = "BALL LOCATED" if tracks else "ESTIMATED - SHORT GAP" if estimate is not None else "SEARCHING - BALL NOT CONFIRMED"
    cv2.rectangle(output, (12,12), (round(385*scale),round(78*scale)+12), (22,32,42), -1)
    cv2.putText(output, state, (round(24*scale),round(38*scale)+6), cv2.FONT_HERSHEY_SIMPLEX,
                .57*scale, (80,250,170) if tracks else (180,200,215), max(1,round(scale)), cv2.LINE_AA)
    legend = "Cyan: smoothed   Amber: estimated" if smoothed else "Solid: observed   Dashed: gap"
    cv2.putText(output, legend, (round(24*scale),round(62*scale)+6),
                cv2.FONT_HERSHEY_SIMPLEX, .45*scale, (205,220,230), 1, cv2.LINE_AA)
    return output


def render_tracking_clip(source, start_frame, trace_path, output, fps, width, height, confirmed_ids, cancelled,
                 trajectory_mode="smooth"):
    """Render confirmed paths using recorded detections, including their onset.

    Offline confirmation can label the first two measured points of a path
    after the third point corroborates it. No synthetic boxes fill missed frames.
    """
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    fitted, statistics = build_trajectories(rows, confirmed_ids, fps, width) if trajectory_mode == "smooth" else ({}, {})
    bounce_events = bounce_events_for_trace(trace_path,rows,fps,width,height)
    statistics.update(bounce_events=bounce_events,bounce_candidates=len(bounce_events),bounce_review_version="source-frames-v2")
    output.with_suffix(".bounces.json").write_text(json.dumps(bounce_events,indent=2),encoding="utf-8")
    # Retain provenance separately; raw detector traces are untouched.
    output.with_suffix(".trajectory.jsonl").write_text("".join(json.dumps(item)+"\n" for _,item in sorted(fitted.items())), encoding="utf-8")
    capture = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not capture.isOpened() or not writer.isOpened():
            raise RuntimeError("Could not open the video for tracking playback export")
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        painter = BallCandidateTracker(frame_width=width)
        history = {}
        last_id = None
        tracked_frames = 0
        if rows:
            for row in rows:
                if cancelled.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Video decoding ended while exporting tracking playback")
                candidates = [{**item,"id":path_id(item)} for item in row["observations"] if path_id(item) in confirmed_ids]
                primary = next((item for item in candidates if item["id"] == primary_path(row)), None)
                if primary is None and primary_path(row) is None and candidates:
                    primary = max(candidates, key=lambda item: item["confidence"])
                painter.tracks = []
                estimate = None
                fitted_point = None
                if fitted:
                    identity = primary["id"] if primary else primary_path(row) or last_id
                    fitted_point = fitted.get((row["frame"], identity))
                    if fitted_point is not None and fitted_point["kind"] == "rejected":
                        primary = None
                    elif fitted_point is not None:
                        last_id = identity
                        point = fitted_point["point"]
                        tail = history.setdefault(identity, [])
                        tail.append((row["frame"], *point, fitted_point["kind"], fitted_point["segment"]))
                        del tail[:-max(32, round(fps*1.2))]
                        if fitted_point["kind"] == "interpolated":
                            estimate = point
                            primary = None
                if primary:
                    detection = Detection(*primary["box"], primary["confidence"])
                    point = detection.center
                    tail = history.setdefault(primary["id"], [])
                    if not fitted:
                        tail.append((row["frame"], float(point[0]), float(point[1])))
                        del tail[:-max(32, round(fps*1.2))]
                    painter.tracks = [CandidateTrack(primary["id"], detection, point, confirmed=True, trail=tail)]
                    painter.primary_id = primary["id"]
                    last_id = primary["id"]
                    tracked_frames += 1
                painted = _paint(frame, painter, row["frame"], fps, history.get(last_id),
                                 estimate, smoothed=trajectory_mode == "smooth")
                for event in bounce_events:
                    if 0 <= row["frame"]-event["frame"] <= round(fps*3):
                        draw_bounce_marker(painted,event)
                writer.write(painted)
        return tracked_frames, statistics
    finally:
        capture.release()
        writer.release()


def track_clip(source: Path, start_frame: int, end_frame: int, checkpoint: Path,
               output: Path, fps: float, imgsz: int, confidence: float,
               device: str, cancelled, progress, color_mode: str = "lime",
               small_ball_search: bool = True, trajectory_mode: str = "smooth",
               release_point=None) -> dict:
    """Run detector-only tracking and write a playable annotated clip."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0 or fps <= 0:
        capture.release()
        raise ValueError("The selected video has invalid size or frame rate")

    output.parent.mkdir(parents=True, exist_ok=True)
    trace_path = output.with_suffix(".tracks.jsonl")
    tracker = BallCandidateTracker(max_gap=max(2, round(fps * .15)), frame_width=width)
    processed = detections_count = raw_count = 0
    rejections = Counter()
    started = time.perf_counter()
    try:
        detector = YoloDetector(str(checkpoint), imgsz=imgsz, conf=min(confidence, .10), device=device)
        search = AdaptiveBallSearch(detector, color_mode, enabled=small_ball_search,
                                    release_point=release_point if small_ball_search else None)
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        with trace_path.open("w", encoding="utf-8") as trace:
            for source_index in range(start_frame, end_frame):
                if cancelled.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Video decoding ended early at source frame {source_index}")
                raw = search.detect(frame, tracker)
                detections, audited = [], []
                for detection in raw:
                    reason = rejection_reason(frame, detection, color_mode,
                                              motion_supported=tracker.motion_supported(detection))
                    audited.append({**detection.to_dict(), "rejected": reason})
                    if reason:
                        rejections[reason] += 1
                    else:
                        detections.append(detection)
                assignments = tracker.update(detections)
                observations = [{"id": track.track_id, "box": list(track.detection.box),
                                 "confidence": track.detection.conf} for track in assignments.values()]
                trace.write(json.dumps({"frame": source_index, "detections": audited,
                                        "observations": observations, "primary_id": tracker.primary_id}) + "\n")
                processed += 1
                raw_count += len(raw)
                detections_count += len(detections)
                progress(processed, end_frame - start_frame, detections_count)
        if processed == 0 and not cancelled.is_set():
            raise ValueError("No frames could be decoded in the selected clip range")
    finally:
        capture.release()

    tracked_frames = 0
    trajectory_statistics = {}
    recovered_frames = 0
    path_ids = tracker.displayed_ids
    tracklet_links = []
    recovered_shot_frames=0
    if small_ball_search and not cancelled.is_set():
        progress(processed, end_frame - start_frame, detections_count, "recovering")
        recovered_frames = recover_track_onsets(source, trace_path, search, tracker.displayed_ids, fps, cancelled)
        detections_count += recovered_frames
        raw_count += recovered_frames
    if not cancelled.is_set():
        path_ids,tracklet_links=link_trace(trace_path,tracker.confirmed_ids,tracker.displayed_ids,fps,width)
    if small_ball_search and not cancelled.is_set():
        progress(processed,end_frame-start_frame,detections_count,"recovering_shots")
        recovered_shot_frames=recover_track_ends(source,trace_path,search,path_ids,fps,cancelled)
        detections_count+=recovered_shot_frames;raw_count+=recovered_shot_frames
    if not cancelled.is_set():
        progress(processed, end_frame - start_frame, detections_count, "rendering")
        tracked_frames, trajectory_statistics = render_tracking_clip(source, start_frame, trace_path, output, fps, width, height,
                                     path_ids, cancelled, trajectory_mode=trajectory_mode)

    return {
        "processed_frames": processed,
        "candidate_detections": detections_count,
        "track_candidates": len(path_ids),
        "raw_tracklets":len(tracker.confirmed_ids),
        "tracklet_links":tracklet_links,
        "tracked_frames": tracked_frames,
        "recovered_release_frames": recovered_frames,
        "recovered_shot_frames":recovered_shot_frames,
        "raw_detections": raw_count,
        "rejected_detections": dict(rejections),
        "color_mode": color_mode,
        "tracker_version": "full-flight-v5",
        "trajectory_mode": trajectory_mode,
        **trajectory_statistics,
        "search": dict(search.stats),
        "detector_calls": detector.calls,
        "small_ball_search": small_ball_search,
        "effective_device": str(detector.device),
        "seconds": round(time.perf_counter() - started, 2),
    }
