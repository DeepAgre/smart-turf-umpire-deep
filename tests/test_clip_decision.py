import unittest

from umpire.clip_decision import decide_clip_bounce
from umpire.midline import MiddleLineCalibration


def calibration():
    return MiddleLineCalibration(p1=[40, 50], p2=[160, 50], bowler_reference=[100, 20],
                                 pitch=[[40, 10], [160, 10], [160, 100], [40, 100]],
                                 image_size=[200, 120], verified=True, band_px=6).to_dict()


def candidate(point, *, score=.9, interval=(10, 10), status="candidate"):
    return {"id": "bounce-1", "frame": 10, "point": point, "score": score,
            "frame_interval": list(interval), "fit_uncertainty_px": 2,
            "contact_uncertainty_px": 4, "status": status}


class ClipDecisionTests(unittest.TestCase):
    def decide(self, events, cal=None):
        return decide_clip_bounce(calibration() if cal is None else cal, events, [], 30, 200, 120)

    def test_clear_first_bounce_and_sideline(self):
        fair = self.decide([candidate([100, 80])])
        self.assertEqual((fair["outcome"], fair["status"]), ("LEGAL", "provisional"))
        self.assertGreater(fair["contact_uncertainty_px"], 0)
        self.assertEqual(self.decide([candidate([100, 20])])["outcome"], "NO_BALL")
        self.assertEqual(self.decide([candidate([180, 80])])["outcome"], "NO_BALL")

    def test_boundary_and_missing_evidence_remain_unresolved(self):
        self.assertEqual(self.decide([candidate([100, 53])])["outcome"], "REVIEW")
        self.assertEqual(self.decide([candidate([100, 80], interval=(7, 11))])["outcome"], "REVIEW")
        self.assertEqual(self.decide([candidate([100, 80], score=.2)])["outcome"], "REVIEW")
        self.assertEqual(self.decide([])["outcome"], "REVIEW")
        self.assertEqual(self.decide([candidate([100, 80]), candidate([100, 20])])["outcome"], "REVIEW")
        self.assertEqual(decide_clip_bounce(None, [candidate([100, 80])], [], 30, 200, 120)["outcome"], "REVIEW")
        wrong_size = calibration();wrong_size["image_size"] = [1920, 1080]
        self.assertEqual(self.decide([candidate([100, 80])], wrong_size)["outcome"], "REVIEW")

    def test_reviewer_selected_contact_takes_precedence_over_other_candidates(self):
        events = [candidate([100, 20]), {**candidate([100, 80], status="reviewed"), "id":"manual-2"}]
        decision = self.decide(events)
        self.assertEqual((decision["outcome"], decision["status"], decision["event_id"]),
                         ("LEGAL", "reviewed", "manual-2"))


if __name__ == "__main__":
    unittest.main()
