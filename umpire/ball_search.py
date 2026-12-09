"""Bounded small-ball search: full view, predicted crop, motion-proposed crops.

Motion/colour only select where YOLO looks. They never create ball detections.
All returned boxes are YOLO measurements in source-image coordinates.
"""
from __future__ import annotations

from collections import Counter
import math
import json

import cv2
import numpy as np

from .detector import Detection
from .ball_appearance import rejection_reason


def merge_detections(detections: list[Detection]) -> list[Detection]:
    """Suppress repeated measurements of the same ball at different scales."""
    kept = []
    for d in sorted(detections, key=lambda item: item.conf, reverse=True):
        duplicate = False
        for k in kept:
            intersection = max(0, min(d.x2, k.x2)-max(d.x1, k.x1)) * max(0, min(d.y2, k.y2)-max(d.y1, k.y1))
            overlap = intersection / max(1, d.area + k.area - intersection)
            if overlap > .25 or np.linalg.norm(d.center-k.center) < min(d.width, d.height, k.width, k.height)*.6:
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept


def crop_bounds(center, side, width, height):
    side = min(int(side), max(width, height))
    left = max(0, min(width-side, round(float(center[0])-side/2)))
    top = max(0, min(height-side, round(float(center[1])-side/2)))
    return left, top, min(width, left+side), min(height, top+side)


class AdaptiveBallSearch:
    def __init__(self, detector, color_mode="lime", enabled=True, release_point=None):
        self.detector = detector
        self.color_mode = color_mode
        self.enabled = enabled
        self.previous_gray = None
        self.stats = Counter()
        self.release_point = np.asarray(release_point,dtype=float) if release_point is not None else None

    def _motion_proposals(self, frame):
        height, width = frame.shape[:2]
        scale = min(1., 960/width)
        small = cv2.resize(frame, (round(width*scale), round(height*scale))) if scale < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, self.previous_gray = self.previous_gray, gray
        if previous is None or previous.shape != gray.shape or self.color_mode != "lime":
            return []
        delta = cv2.absdiff(gray, previous)
        # A camera cut or large pan is not evidence of a moving ball.
        if np.mean(delta > 18) > .25:
            return []
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = (((hsv[..., 0] >= 22) & (hsv[..., 0] <= 70) & (hsv[..., 1] >= 65)
                 & (hsv[..., 2] >= 110) & (delta > 12)).astype(np.uint8)*255)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
        proposals = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if not (2 <= area <= 160 and max(w, h) <= 28 and .2 <= w/max(1, h) <= 5):
                continue
            # Rank compact, bright moving blobs. Jerseys can propose a crop,
            # but must still pass the ball detector and temporal confirmation.
            brightness = float(hsv[y:y+h, x:x+w, 2][labels[y:y+h, x:x+w] == index].mean())
            score = brightness * math.sqrt(area) * min(1., area/max(1, w*h))
            proposals.append((score, centers[index]/scale))
        result = []
        for _, center in sorted(proposals, key=lambda item: item[0], reverse=True):
            if all(np.linalg.norm(center-other) > 100 for other in result):
                result.append(center)
            if len(result) == 2:
                break
        return result

    def _crop(self, frame, center, side, target=None):
        height, width = frame.shape[:2]
        left, top, right, bottom = crop_bounds(center, side, width, height)
        self.stats["crop_calls"] += 1
        out = []
        for d in self.detector.detect(frame[top:bottom, left:right], imgsz=416):
            # Ignore clipped fragments at crop boundaries.
            cx, cy = d.center
            if not (2 < cx < right-left-2 and 2 < cy < bottom-top-2):
                continue
            translated = Detection(d.x1+left, d.y1+top, d.x2+left, d.y2+top, d.conf)
            if target is not None and np.linalg.norm(translated.center-target) > side*.3:
                continue
            out.append(translated)
        return out

    def detect(self, frame, tracker):
        if not self.enabled:
            self.stats["full_frame_calls"] += 1
            return self.detector.detect(frame)
        index = tracker.frame_index + 1
        proposals = self._motion_proposals(frame)
        primary = next((t for t in tracker.tracks if t.track_id == tracker.primary_id), None)
        # Search every source frame. Once acquired, most frames use a smaller
        # crop; periodic full scans still see shots outside the predicted crop.
        full_scan = primary is None or primary.missed > 0 or index % 3 == 0
        raw = []
        if full_scan:
            self.stats["full_frame_calls"] += 1
            raw = self.detector.detect(frame)
        # A calibrated release area gives the detector a larger view of a
        # distant ball without accepting colour-only blobs as measurements.
        if (self.release_point is not None and primary is None and index % 3 == 0
                and np.isfinite(self.release_point).all()
                and not any(np.linalg.norm(d.center-self.release_point) < 32 for d in raw)):
            self.stats["release_crop_calls"] += 1
            raw.extend(self._crop(frame,self.release_point,416))
        target_track = primary or next((t for t in sorted(tracker.tracks, key=lambda t: t.hits, reverse=True)
                                       if t.hits >= 2 and t.missed <= 1), None)
        if target_track is not None:
            target = target_track.center + target_track.velocity*(target_track.missed+1)
            nearby = any(np.linalg.norm(d.center-target) < max(20, np.linalg.norm(target_track.velocity))
                         and d.conf >= .25 for d in raw)
            if not nearby:
                side = np.clip(max(target_track.detection.width, target_track.detection.height)*12
                               + np.linalg.norm(target_track.velocity)*4, 192, 768)
                raw.extend(self._crop(frame, target, side))
            # At contact the outgoing ball may be on the opposite side of
            # the last measurement from the old velocity prediction.
            if primary is not None and (primary.missed or not raw):
                side=np.clip(max(primary.detection.width,primary.detection.height)*12+
                             np.linalg.norm(primary.velocity)*3,224,640)
                if np.linalg.norm(target-primary.center)>side*.15:
                    self.stats["turn_recovery_calls"]+=1
                    raw.extend(self._crop(frame,primary.center,side))
        # Bound discovery overhead: at most two 416px searches every other
        # frame, only while no confirmed primary ball is visible.
        if (primary is None or primary.missed) and index % 2 == 0:
            for center in proposals:
                if any(np.linalg.norm(d.center-center) < 50 and d.conf >= .15 for d in raw):
                    continue
                self.stats["motion_proposals"] += 1
                raw.extend(self._crop(frame, center, 224, target=center))
        return merge_detections(raw)


def recover_track_onsets(source, trace_path, search, confirmed_ids, fps, cancelled):
    """Look backwards briefly from confirmed paths, using new YOLO measurements.

    This is an offline crop pass, not interpolated or guessed ball positions.
    Stop after two consecutive misses or a quarter second, whichever comes first.
    """
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    if not rows or not confirmed_ids:
        return 0
    by_frame = {row["frame"]: row for row in rows}
    starts = {}
    for row in rows:
        for observation in row["observations"]:
            if observation["id"] in confirmed_ids:
                starts.setdefault(observation["id"], []).append((row["frame"], observation))
    capture = cv2.VideoCapture(str(source))
    recovered = 0
    try:
        if not capture.isOpened():
            raise ValueError("Cannot reopen clip for release recovery")
        for identity, points in starts.items():
            if cancelled.is_set() or len(points) < 3:
                continue
            (first, item), (second, other) = points[:2]
            box = item["box"]
            center = np.array([(box[0]+box[2])/2, (box[1]+box[3])/2])
            other_box = other["box"]
            next_center = np.array([(other_box[0]+other_box[2])/2, (other_box[1]+other_box[3])/2])
            velocity = (next_center-center)/max(1, second-first)
            last_frame, misses = first, 0
            for index in range(first-1, max(rows[0]["frame"]-1, first-round(fps*.25)-1), -1):
                if cancelled.is_set() or misses >= 2:
                    break
                row = by_frame[index]
                if row["primary_id"] not in (None, identity):
                    break
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    break
                predicted = center-velocity*(last_frame-index)
                candidates = search._crop(frame, predicted, 224)
                gate = max(16, min(48, np.linalg.norm(velocity)*2+12))
                accepted = [d for d in candidates if np.linalg.norm(d.center-predicted) <= gate
                            and rejection_reason(frame, d, search.color_mode) is None]
                if not accepted:
                    misses += 1
                    continue
                detection = min(accepted, key=lambda d: np.linalg.norm(d.center-predicted))
                velocity = .35*velocity + .65*(center-detection.center)/(last_frame-index)
                center, last_frame, misses = detection.center, index, 0
                row["observations"].append({"id": identity, "box": list(detection.box),
                                            "confidence": detection.conf, "search": "backward_crop"})
                row["detections"].append({**detection.to_dict(), "rejected": None, "search": "backward_crop"})
                recovered += 1
    finally:
        capture.release()
    temporary = trace_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    temporary.replace(trace_path)
    return recovered


def recover_track_ends(source,trace_path,search,visible_ids,fps,cancelled):
    """Bounded forward YOLO search for outgoing flight; confirm new runs first."""
    from .tracklet_linking import path_id,primary_path
    rows=[json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    if not rows or not visible_ids: return 0
    by_frame={r["frame"]:r for r in rows};paths={}
    for row in rows:
        for item in row["observations"]:
            if path_id(item) in visible_ids: paths.setdefault(path_id(item),[]).append((row["frame"],item))
    capture=cv2.VideoCapture(str(source));recovered=0
    try:
        if not capture.isOpened(): raise ValueError("Cannot reopen clip for shot recovery")
        for identity,points in paths.items():
            if len(points)<3 or cancelled.is_set(): continue
            last,item=points[-1];previous,prior=points[-2]
            box=item["box"];center=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])
            prior_box=prior["box"];prior_center=np.array([(prior_box[0]+prior_box[2])/2,(prior_box[1]+prior_box[3])/2])
            velocity=(center-prior_center)/max(1,last-previous)
            diameter=max(box[2]-box[0],box[3]-box[1]);last_frame=last;misses=0;pending=[]
            capture.set(cv2.CAP_PROP_POS_FRAMES,last+1)
            for index in range(last+1,min(rows[-1]["frame"],last+max(3,round(fps*.3)))+1):
                if cancelled.is_set() or misses>=2: break
                row=by_frame[index]
                if primary_path(row) not in (None,identity): break
                ok,frame=capture.read()
                if not ok: break
                predicted=center+velocity*(index-last_frame)
                side=float(np.clip(diameter*12+np.linalg.norm(velocity)*3,224,640))
                candidates=search._crop(frame,predicted,side)
                if not candidates or misses:
                    candidates.extend(search._crop(frame,center,side))
                gate=min(frame.shape[1]*.18,max(24,np.linalg.norm(velocity)*(index-last_frame)*2.5+diameter*2))
                accepted=[d for d in merge_detections(candidates) if rejection_reason(frame,d,search.color_mode) is None
                          and np.linalg.norm(d.center-center)<=gate
                          and max(d.area,(box[2]-box[0])*(box[3]-box[1]))/max(1,min(d.area,(box[2]-box[0])*(box[3]-box[1])))<=5]
                if not accepted:
                    misses+=1;continue
                detection=min(accepted,key=lambda d:np.linalg.norm(d.center-predicted)/max(1,gate)-.1*d.conf)
                measured=(detection.center-center)/(index-last_frame)
                turned=np.dot(measured,velocity)<0
                velocity=measured if turned else .25*velocity+.75*measured
                center,last_frame,misses=detection.center,index,0
                pending.append((index,detection))
            # A single false positive cannot extend an established flight.
            if len(pending)<3 or max(d.conf for _,d in pending)<.30:
                continue
            movement=np.array([d.center for _,d in pending])
            if np.linalg.norm(movement[-1]-movement[0])<max(4,diameter*.5): continue
            for index,d in pending:
                row=by_frame[index]
                row["observations"].append({"id":item["id"],"path_id":identity,"box":list(d.box),
                                            "confidence":d.conf,"search":"forward_crop"})
                row["detections"].append({**d.to_dict(),"rejected":None,"search":"forward_crop"})
                row["primary_path_id"]=identity;recovered+=1
    finally: capture.release()
    temporary=trace_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    temporary.replace(trace_path)
    return recovered
