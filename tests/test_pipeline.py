from pathlib import Path
import sys
import tempfile
import unittest
import subprocess
from PIL import Image, ImageDraw
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import ap_metrics, evaluate
from download_data import extract_archive
from preprocess import overlap, prepare, parse_yolo
from audit_data import source_group
from improve import background, limited, threshold_curve


class PipelineTests(unittest.TestCase):
    def test_top3_policy_and_partial_head_negatives(self):
        rows = [{"head_score": v} for v in [0.2, 3.0, 1.0, 2.0, -1.0]]
        self.assertEqual([d["head_score"] for d in limited(rows, 0.5)], [3.0, 2.0, 1.0])
        self.assertEqual(limited(rows, 4), [])
        self.assertFalse(background([10, 10, 10, 10], [{"box": [0, 0, 100, 100]}]))
        self.assertTrue(background([110, 110, 10, 10], [{"box": [0, 0, 100, 100]}]))

    def test_validation_threshold_can_exceed_previous_range(self):
        records = [{"image": "a", "objects": [{"box": [0, 0, 10, 10], "label": 1}]}]
        pred = {
            "a": [
                {"box": [0, 0, 10, 10], "head_score": 3.0, "label": 1},
                {"box": [20, 20, 10, 10], "head_score": 2.0, "label": 1},
            ]
        }
        _, best = threshold_curve(records, pred)
        self.assertGreater(best["threshold"], 0.5)
        self.assertEqual(best["f1"], 1.0)

    def test_metrics_duplicate_and_wrong_class(self):
        records = [
            {
                "image": "a",
                "objects": [
                    {"box": [0, 0, 10, 10], "label": 1},
                    {"box": [20, 0, 10, 10], "label": -1},
                ],
            }
        ]
        pred = {
            "a": [
                {"box": [0, 0, 10, 10], "label": 1, "head_score": 3},
                {"box": [0, 0, 10, 10], "label": 1, "head_score": 2},
                {"box": [20, 0, 10, 10], "label": 1, "head_score": 1},
            ]
        }
        metrics = evaluate(records, pred)
        self.assertEqual(metrics["head"]["tp"], 2)
        self.assertEqual(metrics["head"]["fp"], 1)
        self.assertEqual(metrics["helmet"]["fp"], 2)
        self.assertEqual(metrics["no_helmet"]["recall"], 0)
        self.assertEqual(metrics["head"]["mean_matched_iou"], 1)
        self.assertEqual(ap_metrics(records, {"a": []})["ap"], 0)

    def test_perfect_ap(self):
        records = [{"image": "a", "objects": [{"box": [0, 0, 10, 10], "label": 1}]}]
        self.assertEqual(
            ap_metrics(records, {"a": [{"box": [0, 0, 10, 10], "label": 1, "head_score": 2}]})[
                "ap"
            ],
            1,
        )
        self.assertEqual(overlap([0, 0, 10, 10], [10, 0, 10, 10]), 0)

    def test_zip_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "bad.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../bad.txt", "bad")
            with self.assertRaises(ValueError):
                extract_archive(archive, Path(tmp) / "out")
            self.assertFalse((Path(tmp) / "bad.txt").exists())

    def test_cpp_feature_cache_equivalence(self):
        root = Path(__file__).resolve().parents[1]
        binary = next((root / p for p in ["build/release/helmet_cli"] if (root / p).exists()), None)
        if binary is None:
            self.skipTest("Build C++ first")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = []
            for index in range(4):
                im = Image.new("L", (64, 64), 20)
                draw = ImageDraw.Draw(im)
                if index < 2:
                    draw.rectangle((20 + index, 0, 35 + index, 63), fill=240)
                else:
                    draw.rectangle((0, 20 + index, 63, 35 + index), fill=240)
                path = root / f"{index}.pgm"
                im.save(path)
                lines.append(f'{1 if index < 2 else -1} "{path}"\n')
            manifest = root / "samples.txt"
            manifest.write_text("".join(lines))
            run = lambda *args: subprocess.check_output([str(binary), *map(str, args)], text=True)
            run("extract", manifest, root / "cache.bin", "plain", "unused")
            run("fit", root / "cache.bin", root / "cached.svm", 0.1)
            run("train", manifest, root / "direct.svm", 0.1)
            self.assertEqual((root / "cached.svm").read_bytes(), (root / "direct.svm").read_bytes())
            self.assertEqual(
                run("score", root / "cache.bin", root / "cached.svm"),
                run("classify", manifest, root / "direct.svm", "plain", "unused"),
            )

    def test_mixed_polygon_labels(self):
        box = parse_yolo("1 0.1 0.2 0.4 0.2 0.4 0.6 0.1 0.6")
        self.assertEqual(box[0], 1)
        self.assertAlmostEqual(box[3], 0.3)
        self.assertEqual(len(box[5]), 4)
        with self.assertRaises(ValueError):
            parse_yolo("1 0.1 0.2 0.3 0.4 2 0.6")

    def test_inferred_source_groups(self):
        self.assertEqual(
            source_group("frame_1_10_jpg.rf.a.jpg"), source_group("frame_16_99_jpg.rf.b.jpg")
        )
        self.assertEqual(
            source_group("test14_mp4-10_jpg.rf.a.jpg"), source_group("test14_mp4-99_jpg.rf.b.jpg")
        )
        self.assertNotEqual(
            source_group("test14_mp4-10_jpg.rf.a.jpg"), source_group("test15_mp4-10_jpg.rf.b.jpg")
        )

    def test_scene_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.yaml").write_text("names: [helmet, no-helmet]\n")
            groups = root / "groups.csv"
            groups.write_text("image,group,split\na,scene1,train\nb,scene1,test\n")
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                prepare(root, root / "processed", groups)
            self.assertFalse((root / "processed").exists())


if __name__ == "__main__":
    unittest.main()
