from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_roi import ranked, filtered, choose


class RegionPipelineTests(unittest.TestCase):
    def record(self, name="a"):
        return {"image": name, "objects": [{"box": [0, 0, 20, 20], "label": 1}]}

    def test_missing_proposals_count_as_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores"
            p.write_text("")
            pred, coverage = ranked([self.record()], p)
        self.assertEqual(pred, {"a": []})
        self.assertEqual(coverage["gt"], 1)
        self.assertEqual(coverage["recall_iou50"], 0)

    def test_nms_before_cap_and_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores"
            p.write_text("0 0 0 20 20 2 1 1\n0 1 1 20 20 1.9 1 1\n0 40 40 20 20 1 -1 -1\n")
            pred, coverage = ranked([self.record()], p)
        self.assertEqual(len(pred["a"]), 2)
        self.assertEqual(len(filtered(pred, 1.5)["a"]), 1)
        self.assertEqual(len(filtered(pred, 3)["a"]), 0)
        self.assertEqual(coverage["recall_iou50"], 1)

    def test_roi_cannot_silently_scan_grayscale(self):
        from pipeline import detections

        with self.assertRaisesRegex(ValueError, "RGB"):
            detections(Path("dummy"), "gray", "head", "helmet", "plain", geometry={"roi": True})

    def test_float32_boundary_matches_cpp(self):
        import numpy as np

        score = float(np.float32(1.2345678))
        rounded = float(format(score, ".9g"))
        row = {"a": [{"head_score": rounded}]}
        self.assertEqual(len(filtered(row, score)["a"]), 1)

    def test_threshold_can_reject_all(self):
        rows = {
            "a": [{"box": [40, 40, 20, 20], "head_score": 1.0, "helmet_score": 1.0, "label": 1}]
        }
        curve, best = choose([self.record()], rows)
        self.assertTrue(any(not filtered(rows, r["threshold"])["a"] for r in curve))


if __name__ == "__main__":
    unittest.main()
