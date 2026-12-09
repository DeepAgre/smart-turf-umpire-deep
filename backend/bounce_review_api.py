"""Exact source-frame inspection and persisted bounce corrections."""
from __future__ import annotations

import atexit
from collections import OrderedDict
from functools import lru_cache
import json
from pathlib import Path
import re
from threading import RLock
from uuid import uuid4

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from umpire.annotation_store import FrameReader
from umpire.bounce_review import decorate_events, draw_bounce_marker, find_bounces, review_bounds
from umpire.clip_decision import decide_clip_bounce
from umpire.live import resolve_video, video_meta
from umpire.midline import MiddleLineCalibration


class BounceCorrection(BaseModel):
    event_id: str | None = Field(default=None,max_length=80)
    frame: int = Field(ge=0,strict=True)
    point: list[float] = Field(min_length=2,max_length=2)


class ReviewImages:
    """Cache a small JPEG window so backward stepping does not decode again."""
    def __init__(self):
        self.reader = FrameReader()
        self.cache = OrderedDict()
        self.lock = RLock()

    def read(self,path,frame,start,end):
        stat = path.stat()
        identity = (str(path),stat.st_size,stat.st_mtime_ns)
        key = (identity,frame)
        with self.lock:
            if key not in self.cache:
                for ordinal in range(max(start,frame-6),min(end,frame+6)+1):
                    k = (identity,ordinal)
                    if k in self.cache:
                        continue
                    image = self.reader.read(path,ordinal)
                    ok,encoded = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,97])
                    if not ok:
                        raise ValueError("Could not encode source frame")
                    self.cache[k] = encoded.tobytes()
                    while len(self.cache)>40:
                        self.cache.popitem(last=False)
            encoded = self.cache[key]
            self.cache.move_to_end(key)
            return cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)


def make_bounce_review_router(settings,job_loader,root=Path("sessions/tracking_runs")):
    router = APIRouter(prefix="/api/umpire/tracking")
    images = ReviewImages()
    lock = RLock()
    atexit.register(images.reader.close)

    @lru_cache(maxsize=12)
    def indexed(path,modified,fps,width):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows,find_bounces(rows,fps,width)

    def context(identity):
        if not re.fullmatch(r"[0-9a-f]{32}",identity):
            raise HTTPException(404,"Tracking result not found")
        job = job_loader(identity)
        if job["status"]!="finished":
            raise ValueError("Wait for tracking to finish before reviewing a bounce")
        trace = root / f"ball_track_{identity}.tracks.jsonl"
        if not trace.is_file() or trace.stat().st_size==0:
            raise ValueError("This result has no saved ball positions. Run tracking once to enable bounce review.")
        source = resolve_video(settings,job["video_id"])
        meta = video_meta(source)
        rows,automatic = indexed(str(trace),trace.stat().st_mtime_ns,meta["fps"],meta["width"])
        override_path = root / f"ball_track_{identity}.bounce_overrides.json"
        with lock:
            overrides = json.loads(override_path.read_text(encoding="utf-8")) if override_path.exists() else {}
        events = decorate_events(automatic,rows,meta["fps"],meta["width"],meta["height"],overrides)
        return source,meta,rows,events,override_path,overrides

    def calibration(identity):
        job = job_loader(identity)
        saved = job.get("calibration")
        if saved is not None:
            return saved
        # Older runs have no calibration snapshot. They remain undecided;
        # rerunning tracking after calibration binds the geometry to the clip.
        return None

    def result(identity,meta,rows,events):
        return {"events":events,"fps":meta["fps"],"width":meta["width"],"height":meta["height"],
                "start_frame":rows[0]["frame"],"end_frame":rows[-1]["frame"],
                "decision":decide_clip_bounce(calibration(identity),events,rows,meta["fps"],meta["width"],meta["height"]),
                "note":"Source frames are exact. Automatic contact timing is an estimate; review adjacent frames."}

    @router.get("/{identity}/bounces")
    def bounces(identity:str):
        _,meta,rows,events,_,_ = context(identity)
        return result(identity,meta,rows,events)

    @router.get("/{identity}/bounce-frame")
    def frame_image(identity:str,frame:int=Query(ge=0),event_id:str|None=None,
                    zoom:int=Query(default=2,ge=1,le=8),full:bool=False):
        source,meta,rows,events,_,_ = context(identity)
        if not rows[0]["frame"] <= frame <= rows[-1]["frame"]:
            raise ValueError("Frame must stay inside the analyzed clip")
        event = next((e for e in events if e["id"]==event_id),None)
        if event_id and event is None:
            raise HTTPException(404,"Bounce not found")
        image = images.read(source,frame,rows[0]["frame"],rows[-1]["frame"])
        saved_calibration = calibration(identity)
        if saved_calibration and saved_calibration.get("verified") and saved_calibration.get("image_size") == [meta["width"],meta["height"]]:
            cal = MiddleLineCalibration.from_dict(saved_calibration)
            polygon = np.rint(cal.pitch).astype(np.int32)
            cv2.polylines(image,[polygon],True,(75,220,245),2,cv2.LINE_AA)
            cv2.line(image,tuple(map(round,cal.p1)),tuple(map(round,cal.p2)),(255,255,255),2,cv2.LINE_AA)
        bounds = [0,0,meta["width"],meta["height"]] if full or event is None else review_bounds(event["point"],zoom,meta["width"],meta["height"])
        left,top,right,bottom = bounds
        crop = image[top:bottom,left:right].copy()
        if event is not None:
            draw_bounce_marker(crop,event,origin=(left,top),label=False)
        ok,encoded = cv2.imencode(".jpg",crop,[cv2.IMWRITE_JPEG_QUALITY,97])
        if not ok:
            raise ValueError("Could not encode bounce review frame")
        return Response(encoded.tobytes(),media_type="image/jpeg",headers={"Cache-Control":"no-store",
            "X-Source-Frame":str(frame),"X-Crop-Bounds":json.dumps(bounds)})

    @router.post("/{identity}/bounces")
    def save(identity:str,payload:BounceCorrection):
        _,meta,rows,events,path,overrides = context(identity)
        x,y = payload.point
        if not np.isfinite([x,y]).all() or not (0<=x<meta["width"] and 0<=y<meta["height"]):
            raise ValueError("Mark a contact point inside the frame")
        if not rows[0]["frame"] <= payload.frame <= rows[-1]["frame"]:
            raise ValueError("Bounce frame must stay inside the analyzed clip")
        if payload.event_id and not any(e["id"]==payload.event_id for e in events):
            raise HTTPException(404,"Bounce not found")
        key = payload.event_id or "manual-"+uuid4().hex[:12]
        overrides[key] = {"frame":payload.frame,"point":[x,y],"frame_interval":[payload.frame,payload.frame],
                          "note":"Frame and contact point selected by the reviewer."}
        with lock:
            # Merge at write time so concurrent edits do not discard each other.
            current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            current[key] = overrides[key]
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(current,indent=2),encoding="utf-8")
            temporary.replace(path)
        _,meta,rows,events,_,_ = context(identity)
        return {**result(identity,meta,rows,events),"saved_id":key}

    router.add_event_handler("shutdown",images.reader.close)
    return router
