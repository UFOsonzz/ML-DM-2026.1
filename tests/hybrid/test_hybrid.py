import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
AVAILABLE = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("torchvision") is not None
)


@unittest.skipUnless(AVAILABLE, "Optional PyTorch CPU dependency is not installed")
class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(2)

    def test_letterbox_and_decode_coordinates_without_box_cap(self):
        import torch
        from head_network import letterbox, decode, nms

        image = Image.new("RGB", (641, 319))
        _, transform = letterbox(image, 384)
        heat = torch.full((1, 1, 96, 96), -20.0)
        box = torch.zeros((1, 4, 96, 96))
        for x, y in [(10, 30), (25, 30), (40, 30), (55, 30), (70, 30)]:
            heat[0, 0, y, x] = 5.0
            box[0, :2, y, x] = math.log(2.0)
        rows = decode((heat, box), [transform], [image.size], 0.5)[0]
        self.assertEqual(len(nms(rows, 0.3)), 5)
        self.assertEqual(decode((heat - 100, box), [transform], [image.size], 0.5), [[]])
        sx, sy, left, top = transform
        x, y, w, h = rows[0]["box"]
        np.testing.assert_allclose(
            [x, y, w, h], [(42 - 4 - left) / sx, (122 - 4 - top) / sy, 8 / sx, 8 / sy], atol=1e-4
        )

    def test_targets_loss_empty_images_and_gradients(self):
        import torch
        from head_network import targets, loss

        heat, box, mask = targets([[20, 30, 24, 32], [120, 100, 80, 90]], (1.0, 1.0, 0, 0), 384)
        self.assertEqual(int((heat == 1).sum()), 2)
        self.assertEqual(int(mask.sum()), 2)
        for truth in [(heat, box, mask), targets([], (1.0, 1.0, 0, 0), 384)]:
            output = (
                torch.zeros(1, 1, 96, 96, requires_grad=True),
                torch.zeros(1, 4, 96, 96, requires_grad=True),
            )
            value, _ = loss(output, tuple(torch.from_numpy(t[None]) for t in truth))
            self.assertTrue(torch.isfinite(value))
            value.backward()
            self.assertTrue(torch.isfinite(output[0].grad).all())

    def test_frozen_backbone_cache_and_live_features_agree(self):
        import torch
        from head_network import HeadLocalizer

        torch.manual_seed(42)
        model = HeadLocalizer()
        model.train()
        self.assertFalse(model.backbone.training)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        model.eval()
        with torch.inference_mode():
            image = torch.randn(1, 3, 128, 128)
            features = model.features(image)
            cached = [
                torch.from_numpy(f.numpy().astype(np.float16).astype(np.float32)) for f in features
            ]
            for a, b in zip(model(image), model.neck(cached)):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_cpp_roi_scoring_retains_more_than_three_boxes(self):
        binary = Path(
            os.environ.get("HELMET_HYBRID_BINARY", ROOT / "build/release/hybrid_features_cli")
        )
        if not binary.exists():
            self.skipTest("Build hybrid_features_cli first")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            image = Image.fromarray(
                np.random.default_rng(42).integers(0, 256, (64, 64, 3), np.uint8)
            )
            image.convert("L").save(p / "image.pgm")
            hog = [0.01] * 1764
            (p / "hog.svm").write_text(
                "HELMET_SVM_V1 1764\n-0.25\n" + " ".join(map(str, hog)) + "\n"
            )
            prefix = json.dumps(str(p / "image.pgm"))
            (p / "input.txt").write_text(
                prefix + " 5 " + " ".join(["0 0 32 32"] * 5) + "\n" + prefix + " 0\n"
            )
            command = [
                str(binary),
                "score",
                str(p / "input.txt"),
                str(p / "hog.svm"),
                str(p / "scores.txt"),
            ]
            subprocess.run(command, check=True, capture_output=True)
            rows = np.loadtxt(p / "scores.txt")
            self.assertEqual(rows.shape, (5, 3))
            self.assertTrue(np.isfinite(rows[:, 2]).all())
            (p / "input.txt").write_text(prefix + " 1 -1 0 5 5\n")
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)

    def test_threshold_semantics_and_frozen_classifier_decisions(self):
        from train_hybrid import filter_heads, classify

        rows = [
            {"box": [20 * i, 0, 10, 10], "head_score": 0.7, "hog_score": i - 2} for i in range(5)
        ]
        filtered = filter_heads({"a": rows}, 0.5, 0.3)
        self.assertEqual(len(filtered["a"]), 5)
        self.assertEqual(filter_heads({"a": rows}, 0.9, 0.3), {"a": []})
        self.assertEqual([r["label"] for r in classify(filtered, "hog", 0)["a"]], [-1, -1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
