"""First-bounce decisions for a user-selected, calibrated tracking clip.

Detector turns are candidates. Only a saved human correction is a reviewed
contact; automatic outcomes remain provisional even when geometry is clear.
"""
from __future__ import annotations

import math

import numpy as np

from .bounce import BounceEvent, classify_contact
from .midline import MiddleLineCalibration


def _review(reason: str, event=None) -> dict:
    return {"outcome": "REVIEW", "outcome_label": "REVIEW NEEDED", "status": "unresolved",
            "reason": reason, "bounce": event, "rule": "underarm_turf_first_bounce"}


def _observed_ball(rows, event):
    """Find the measured box nearest contact on this candidate's path."""
    identity = event.get("track_id")
    nearby = []
    for row in rows:
        if abs(row["frame"] - event["frame"]) > 2:
            continue
        for item in row.get("observations", []):
            if identity is not None and item.get("path_id", item.get("id")) != identity:
                continue
            if identity is None and item.get("id") != row.get("primary_id"):
                continue
            nearby.append((abs(row["frame"] - event["frame"]), item))
    return min(nearby, key=lambda pair: pair[0])[1] if nearby else None


def decide_clip_bounce(calibration: dict | None, events: list[dict], rows: list[dict],
                       fps: float, width: int, height: int) -> dict:
    """Classify one selected delivery while retaining timing and location limits."""
    if not calibration or not calibration.get("verified") or not calibration.get("pitch"):
        return _review("This run has no verified pitch calibration. Save the middle line and sidelines, then analyze the clip again.")
    if calibration.get("image_size") != [width, height]:
        return _review("The calibration image size does not match this recording.")
    if not events:
        return _review("No first bounce candidate was found. Inspect the video frame by frame.")
    selected = [event for event in events if event.get("status") == "reviewed"]
    if len(selected) > 1 or (not selected and len(events) != 1):
        return _review("Several contact candidates were found. Select the first real bounce in Bounce review.")
    event = selected[0] if selected else events[0]
    reviewed = event.get("status") == "reviewed"
    interval = event.get("frame_interval") or [event["frame"], event["frame"]]
    if not reviewed and (interval[1] - interval[0] > 2 or event.get("score", 0) < .55):
        return _review("Bounce timing or trajectory is too uncertain. Review the exact source frames.", event)
    point = event.get("point")
    if not isinstance(point, list) or len(point) != 2 or not np.isfinite(point).all():
        return _review("The contact point could not be located in the source frame.", event)
    measured = _observed_ball(rows, event)
    diameter = max(measured["box"][2]-measured["box"][0],
                   measured["box"][3]-measured["box"][1]) if measured else 6.0
    fit_spread = float(event.get("fit_uncertainty_px") or 0)
    if not math.isfinite(fit_spread) or fit_spread < 0:
        return _review("The bounce fit has invalid uncertainty.", event)
    # The ball's visible extent and a manual-click floor prevent pixel-perfect
    # claims. An automatic turn also carries half a frame of timing ambiguity.
    uncertainty = max(3.0, diameter * .5, fit_spread)
    if not reviewed:
        uncertainty = max(uncertainty, float(event.get("contact_uncertainty_px") or 0))
    contact = BounceEvent(frame=event["frame"], time_s=event["frame"]/fps,
                          point=np.asarray(point, dtype=float), radius_px=diameter*.5,
                          uncertainty_px=uncertainty, score=float(event.get("score") or 0),
                          method=event.get("method", "manual-review"),
                          evidence_type="reviewed_contact" if reviewed else "candidate_contact")
    decision = classify_contact(MiddleLineCalibration.from_dict(calibration), contact).to_dict()
    decision.update(status="reviewed" if reviewed else "provisional",
                    event_id=event["id"], source_frame=event["frame"],
                    contact_uncertainty_px=round(uncertainty, 1),
                    rule="underarm_turf_first_bounce")
    if decision["outcome"] == "REVIEW":
        decision["status"] = "unresolved"
    return decision
