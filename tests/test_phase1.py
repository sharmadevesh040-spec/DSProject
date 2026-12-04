"""Unit tests for Phase 1 components (schema, config, CLIPImageDetector)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eval.metrics import compute_binary_metrics
from modules.config import load_config, resolve_device
from modules.image_detector import CLIPImageDetector
from modules.schema import make_module_result


class Phase1Tests(unittest.TestCase):
    """Verify Phase 1 module contract and CLIP probe fitting/scoring."""

    def test_module_result_clamps_and_structure(self) -> None:
        res = make_module_result(score=1.42, flags=["TEST_FLAG"], evidence={"k": "v"})
        self.assertEqual(set(res.keys()), {"score", "flags", "evidence"})
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["flags"], ["TEST_FLAG"])
        self.assertEqual(res["evidence"], {"k": "v"})

        res_low = make_module_result(score=-0.3)
        self.assertEqual(res_low["score"], 0.0)
        self.assertEqual(res_low["flags"], [])

    def test_config_and_device(self) -> None:
        cfg = load_config()
        self.assertIn("image_detector", cfg)
        self.assertEqual(cfg["image_detector"]["model_name"], "ViT-B-32")
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_detector_untrained_and_fitted_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            clf_path = Path(tmpdir) / "probe.joblib"
            cfg = load_config()
            cfg["image_detector"]["classifier_path"] = str(clf_path)

            detector = CLIPImageDetector(cfg)
            dummy_img = Image.new("RGB", (64, 64), color=(120, 180, 90))

            # Before training, detector should return a valid {score, flags, evidence}
            untrained = detector.analyze(dummy_img)
            self.assertEqual(set(untrained.keys()), {"score", "flags", "evidence"})
            self.assertIn("CLASSIFIER_NOT_TRAINED", untrained["flags"])
            self.assertFalse(untrained["evidence"]["classifier_loaded"])

            # Fit logistic probe on synthetic separable 512-d vectors and test save/load
            rng = np.random.default_rng(42)
            x_real = rng.normal(-1.0, 0.2, size=(20, 512)).astype(np.float32)
            x_fake = rng.normal(1.0, 0.2, size=(20, 512)).astype(np.float32)
            x = np.vstack([x_real, x_fake])
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            y = np.array([0] * 20 + [1] * 20)

            detector.fit(x, y, dataset_name="UNITTEST")
            saved = detector.save_classifier(clf_path)
            self.assertTrue(saved.exists())

            reloaded = CLIPImageDetector(cfg)
            probs, margins = reloaded.predict_from_features(x)
            self.assertEqual(probs.shape, (40,))
            self.assertEqual(margins.shape, (40,))
            self.assertGreater(float(probs[25]), float(probs[5]))

    def test_metrics_computation(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.85, 0.95])
        metrics = compute_binary_metrics(y_true, y_prob)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 2)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 2)


if __name__ == "__main__":
    unittest.main()
