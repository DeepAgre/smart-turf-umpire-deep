import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from umpire.ball_appearance import rejection_reason
from umpire.ball_tracking import BallCandidateTracker, track_clip
from umpire.ball_search import AdaptiveBallSearch, merge_detections
from umpire.detector import Detection


def ball(x, confidence=.9):
    return Detection(x-5, 45, x+5, 55, confidence)


class BallTrackingTests(unittest.TestCase):
    def test_colour_requires_lime_foreground_and_turf_contrast(self):
        frame = np.full((100, 100, 3), (30, 90, 30), dtype=np.uint8)
        self.assertEqual(rejection_reason(frame, ball(50), "lime"), "colour")
        frame[:] = (20, 150, 80)
        self.assertEqual(rejection_reason(frame, ball(50), "lime"), "turf_contrast")
        self.assertIsNone(rejection_reason(frame, ball(50), "lime", motion_supported=True))
        frame[45:55, 45:55] = (20, 245, 180)
        self.assertIsNone(rejection_reason(frame, ball(50), "lime"))
        frame[45:55, 45:55] = (240, 240, 240)
        self.assertEqual(rejection_reason(frame, ball(50), "lime"), "colour")
        self.assertIsNone(rejection_reason(frame, ball(50), "any"))

    def test_stationary_and_singleton_boxes_never_become_visible(self):
        tracker = BallCandidateTracker()
        for _ in range(20):
            tracker.update([ball(30)])
            self.assertEqual(tracker.visible_tracks, [])
        weak = BallCandidateTracker()
        for x in (20, 30, 40):
            weak.update([ball(x, .25)])
        self.assertEqual(weak.visible_tracks, [])

    def test_blurred_lime_core_needs_motion_confidence_and_contrast(self):
        frame=np.full((100,100,3),(70,90,130),dtype=np.uint8)
        frame[47:50,48:52]=(20,245,180)  # 12% lime, rest is background blur.
        self.assertEqual(rejection_reason(frame,ball(50),"lime"),"colour")
        self.assertIsNone(rejection_reason(frame,ball(50),"lime",motion_supported=True))
        self.assertEqual(rejection_reason(frame,ball(50,.25),"lime",motion_supported=True),"colour")
        frame[45:55,45:55]=(240,240,240)
        self.assertEqual(rejection_reason(frame,ball(50),"lime",motion_supported=True),"colour")

    def test_weak_release_is_retained_until_strong_moving_confirmation(self):
        tracker = BallCandidateTracker()
        tracker.update([ball(20, .13)])
        tracker.update([ball(30, .19)])
        self.assertEqual(tracker.visible_tracks, [])
        tracker.update([ball(40, .65)])
        self.assertEqual(len(tracker.visible_tracks), 1)
        self.assertEqual([p[1] for p in tracker.visible_tracks[0].trail], [20, 30, 40])

    def test_bat_direction_change_keeps_id_and_resets_velocity(self):
        tracker = BallCandidateTracker(frame_width=1000)
        for x in (100, 130, 160):
            tracker.update([ball(x)])
        identity = tracker.primary_id
        tracker.update([ball(110)])
        self.assertEqual(tracker.primary_id, identity)
        self.assertEqual(len(tracker.visible_tracks), 1)
        np.testing.assert_allclose(tracker.visible_tracks[0].velocity, [-50, 0])

    def test_crop_search_translates_boxes_and_deduplicates(self):
        from unittest.mock import Mock
        detector = Mock()
        detector.detect.return_value = [Detection(100, 95, 110, 105, .8)]
        search = AdaptiveBallSearch(detector)
        frame = np.zeros((400, 600, 3), np.uint8)
        detected = search._crop(frame, [300, 200], 200)
        self.assertEqual(detected[0].box, (300, 195, 310, 205))
        merged = merge_detections(detected+[Detection(301, 195, 311, 205, .5)])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].conf, .8)

    def test_motion_can_propose_search_but_never_a_ball_measurement(self):
        from unittest.mock import Mock
        detector = Mock()
        detector.detect.return_value = []
        search = AdaptiveBallSearch(detector)
        tracker = BallCandidateTracker(frame_width=320)
        for x in (30, 50, 70, 90):
            frame = np.zeros((240, 320, 3), np.uint8)
            cv2.circle(frame, (x, 50), 4, (20, 245, 180), -1)
            self.assertEqual(search.detect(frame, tracker), [])
            tracker.update([])
        self.assertGreater(search.stats["motion_proposals"], 0)

    def test_release_crop_uses_yolo_measurement_without_colour_filter(self):
        from unittest.mock import Mock
        detector = Mock()
        detector.detect.side_effect = lambda image, **kwargs: (
            [Detection(206, 206, 214, 214, .7)] if image.shape[1] == 416 else [])
        search = AdaptiveBallSearch(detector, color_mode="any", release_point=[210, 210])
        tracker = BallCandidateTracker(frame_width=640)
        frame = np.zeros((480, 640, 3), np.uint8)
        for _ in range(3):
            search.detect(frame, tracker)
            tracker.update([])
        measured = search.detect(frame, tracker)
        self.assertGreaterEqual(search.stats["release_crop_calls"], 1)
        self.assertEqual(len(measured), 1)
        self.assertGreater(measured[0].conf, .5)

    def test_gap_velocity_uses_elapsed_frames_and_no_missing_box(self):
        tracker = BallCandidateTracker()
        for x in (20, 30, 40):
            tracker.update([ball(x)])
        track_id = tracker.primary_id
        tracker.update([])
        tracker.update([])
        self.assertEqual(tracker.visible_tracks, [])
        tracker.update([ball(70)])
        self.assertEqual(tracker.primary_id, track_id)
        np.testing.assert_allclose(tracker.visible_tracks[0].velocity, [10, 0])

    def test_primary_does_not_switch_during_brief_occlusion(self):
        tracker = BallCandidateTracker()
        for x in (20, 30, 40):
            tracker.update([ball(x), ball(x+400, .7)])
        primary = tracker.primary_id
        tracker.update([ball(450, .7)])
        self.assertEqual(tracker.primary_id, primary)
        self.assertEqual(tracker.visible_tracks, [])

    def test_export_backfills_measured_onset_but_leaves_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "source.avi", root / "result.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
            self.assertTrue(writer.isOpened())
            detections = []
            for x in (30, 40, 50, None, 70, 80, 90):
                image = np.zeros((240, 320, 3), dtype=np.uint8)
                detections.append([] if x is None else [ball(x)])
                if x is not None:
                    image[45:55, x-5:x+5] = (20, 245, 180)
                writer.write(image)
            writer.release()
            with patch("umpire.ball_tracking.YoloDetector") as model:
                model.return_value.detect.side_effect = detections
                result = track_clip(source, 0, 7, root / "unused.pt", output,
                                    30, 640, .1, "cpu", Event(), lambda *args: None,
                                    small_ball_search=False)
            self.assertEqual(result["tracked_frames"], 6)
            self.assertEqual(result["track_candidates"], 1)
            trace = [json.loads(line) for line in output.with_suffix(".tracks.jsonl").read_text().splitlines()]
            self.assertEqual(trace[3]["observations"], [])
            cap = cv2.VideoCapture(str(output))
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 7)
            cap.release()


if __name__ == "__main__":
    unittest.main()
