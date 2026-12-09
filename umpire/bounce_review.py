"""Bounce candidates and contact markers for recorded ball tracks.

Uses measured detector boxes, never the interpolated display trajectory.
A downward-to-upward image-plane impulse suggests a bounce for an upright
camera. It is a review candidate, not proof of ground contact or an umpire call.
"""
from __future__ import annotations

import json
import cv2
import numpy as np
from .tracklet_linking import path_id, primary_path


def _fit(points, anchor):
    times = np.array([p[0]-anchor for p in points], dtype=float)
    positions = np.array([[(p[1]["box"][0]+p[1]["box"][2])/2, p[1]["box"][3]] for p in points])
    design = np.column_stack([times,np.ones(len(times))])
    weights = np.sqrt(np.clip([p[1]["confidence"] for p in points],.1,1))
    coefficients = np.linalg.lstsq(design*weights[:,None],positions*weights[:,None],rcond=None)[0]
    error = float(np.sqrt(np.mean((design@coefficients-positions)**2)))
    return coefficients[0], coefficients[1], error


def find_bounces(rows, fps, width):
    confirmed = {primary_path(r) for r in rows if primary_path(r) is not None}
    tracks = {}
    for row in rows:
        for item in row.get("observations",[]):
            if path_id(item) in confirmed and item["confidence"] >= .10:
                tracks.setdefault(path_id(item),{})[row["frame"]] = item
    candidates = []
    for identity, observations in tracks.items():
        points = sorted(observations.items())
        for i in range(3,len(points)-3):
            anchor,item = points[i]
            # The pivot can lie on either side of contact. Sharing it between
            # both fits pulls their intersection toward a noisy detector box.
            before, after = points[i-3:i],points[i+1:i+4]
            span = points[i+3][0]-points[i-3][0]
            steps = np.diff([p[0] for p in points[i-3:i+4]])
            if span/fps > .65 or max(steps) > max(3,round(fps*.12)):
                continue
            incoming,pre,pre_error = _fit(before,anchor)
            outgoing,post,post_error = _fit(after,anchor)
            diameter = max(2,item["box"][3]-item["box"][1])
            minimum = max(.6,width/1920*.8,diameter*.035)
            if incoming[1] <= minimum or outgoing[1] >= -minimum:
                continue
            # Select an observed bottommost point, not every point near a turn.
            bottom = item["box"][3]
            if bottom < max(points[i-1][1]["box"][3],points[i+1][1]["box"][3])-diameter*.12:
                continue
            change = incoming-outgoing
            if change[1] < max(2*minimum,.5*abs(change[0])):
                continue
            # The piecewise fit must explain a sharp turn better than a
            # single line. Noise alone should not generate bounce candidates.
            _,_,single_error = _fit(points[i-3:i+4],anchor)
            if single_error < max(1,width/1920*1.5) or single_error < 1.4*max(1,(pre_error+post_error)/2):
                continue
            dt = float(np.dot(change,post-pre)/max(1e-6,np.dot(change,change)))
            previous,following = points[i-1][0],points[i+1][0]
            # Estimate the spatial contact at fractional time. Rounding time
            # first biases the marker along a fast ball's flight direction.
            contact_frame = float(np.clip(anchor+dt,previous,following))
            if abs(contact_frame-round(contact_frame)) < 1e-6:
                contact_frame = float(round(contact_frame))
            frame = int(round(contact_frame))
            low = min(previous+1,int(np.floor(contact_frame)))
            high = max(following-1,int(np.ceil(contact_frame)))
            dt = contact_frame-anchor
            contact = (pre+incoming*dt+post+outgoing*dt)/2
            contact[0] = np.clip(contact[0],0,width-1)
            confidence = float(np.mean([p[1]["confidence"] for p in points[i-2:i+3]]))
            score = float(np.clip(.45*min(1,change[1]/max(1,abs(incoming[1])*1.5))+
                .35*min(1,confidence/.6)+.2*max(0,1-(pre_error+post_error)/max(5,diameter)),0,1))
            spread = float(max(1,(pre_error+post_error)/2,np.linalg.norm(pre+incoming*dt-post-outgoing*dt)/2))
            # A sharp contact can move many pixels between source frames.
            # Keep the fit residual separate from this timing uncertainty.
            frame_width = max(.5, (high-low+1)/2)
            timing_spread = float(max(np.linalg.norm(incoming),np.linalg.norm(outgoing))*frame_width)
            candidates.append({"track_id":identity,"frame":frame,"contact_frame_float":contact_frame,
                "point":contact.tolist(),"fit_uncertainty_px":round(spread,2),
                "contact_uncertainty_px":round(max(spread,timing_spread,diameter*.5),2),
                "frame_interval":[int(low),int(high)],"status":"candidate","method":"measured-descent-rebound",
                "score":round(score,3),"observed_at_frame":frame in observations,
                "note":"Trajectory suggests ground contact. Check the source frames; a deflection can look similar.",
                "_rank":score})
    kept = []
    for event in sorted(candidates,key=lambda e:e["_rank"],reverse=True):
        if any(e["track_id"]==event["track_id"] and abs(e["frame"]-event["frame"])/fps < .18 for e in kept):
            continue
        kept.append(event)
    events = sorted(kept,key=lambda e:e["frame"])
    for i,event in enumerate(events):
        event.pop("_rank")
        event["id"] = f"bounce-{i+1}"
    return events


def review_bounds(point, zoom, width, height):
    side = max(48,round(512/zoom))
    w,h = min(width,side),min(height,side)
    left = max(0,min(width-w,round(point[0]-w/2)))
    top = max(0,min(height-h,round(point[1]-h/2)))
    return [left,top,left+w,top+h]


def draw_bounce_marker(image, event, origin=(0,0), label=True):
    x,y = (round(event["point"][i]-origin[i]) for i in (0,1))
    scale = max(.7,image.shape[1]/1920)
    gap = max(3,round(4*scale))
    arm = max(3,round(5*scale))
    color = (225,95,250) if event["status"]=="candidate" else (85,235,120)
    # Anti-aliased line caps can bleed into the center even with split arms.
    inner=max(2,gap-2)
    left,right=max(0,x-inner+1),min(image.shape[1],x+inner)
    top,bottom=max(0,y-inner+1),min(image.shape[0],y+inner)
    core=image[top:bottom,left:right].copy()
    # Tiny split ticks leave the contact pixel and the ball unobscured.
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        a,b = (x+dx*gap,y+dy*gap),(x+dx*(gap+arm),y+dy*(gap+arm))
        cv2.line(image,a,b,(22,20,30),3,cv2.LINE_AA)
        cv2.line(image,a,b,color,1,cv2.LINE_AA)
    image[top:bottom,left:right]=core
    if label:
        text = "BOUNCE?" if event["status"]=="candidate" else "BOUNCE"
        if "frame" in event:
            text += f"  F{event['frame']}"
        tx = max(4,min(image.shape[1]-180,x+gap+arm+8));ty=max(24,min(image.shape[0]-12,y+25))
        cv2.putText(image,text,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.6*scale,(15,15,20),4,cv2.LINE_AA)
        cv2.putText(image,text,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.6*scale,color,1,cv2.LINE_AA)
    return image


def decorate_events(events, rows, fps, width, height, overrides=None):
    result = {e["id"]:dict(e) for e in events}
    for identity,override in (overrides or {}).items():
        result[identity] = {**result.get(identity,{}),**override,"id":identity,"status":"reviewed", "method":"manual-review"}
    if not rows:
        return []
    start,end = rows[0]["frame"],rows[-1]["frame"]
    decorated = []
    for event in result.values():
        if not start <= event["frame"] <= end:
            continue
        event["point"] = [float(np.clip(event["point"][0],0,width-1)),float(np.clip(event["point"][1],0,height-1))]
        event.update(source_time_s=event["frame"]/fps,clip_time_s=(event["frame"]-start)/fps,
                     clip_frame=event["frame"]-start)
        decorated.append(event)
    return sorted(decorated,key=lambda e:e["frame"])


def overrides_path(trace_path):
    return trace_path.with_name(trace_path.name.replace(".tracks.jsonl",".bounce_overrides.json"))


def bounce_events_for_trace(trace_path,rows,fps,width,height):
    path = overrides_path(trace_path)
    overrides = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return decorate_events(find_bounces(rows,fps,width),rows,fps,width,height,overrides)
