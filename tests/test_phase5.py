"""Unit and calibration tests for Phase 5 (FusionEngine & Calibration)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from eval.metrics import compute_ece
from modules.config import load_config
from modules.fusion import FUSION_FEATURE_NAMES, FusionEngine, TemperatureScaler, fuse_signals
from modules.schema import make_module_result


class Phase5Tests(unittest.TestCase):
    """Verify 4-way verdicts, conflict/weakness UNVERIFIABLE logic, and calibration."""

    @staticmethod
    def _clean_engine() -> FusionEngine:
        cfg = load_config()
        cfg["fusion"]["model_path"] = "data/artifacts/__nonexistent_fusion__.joblib"
        return FusionEngine(cfg)

    def test_verdict_authentic(self) -> None:
        engine = self._clean_engine()
        img = make_module_result(0.08, ["LOW_SYNTHETIC_PROBABILITY"])
        ela = make_module_result(0.10, ["LOW_ELA_ANOMALY"])
        meta = make_module_result(0.12, ["NO_C2PA_MANIFEST"], {"exif_present": True, "camera_make": "Canon"})
        txt = make_module_result(0.06, ["LOW_AI_TEXT_PROBABILITY"], {"sensationalism_score": 0.05})
        cv = make_module_result(0.08, ["IMAGE_CAPTION_ALIGNED", "RAG_CLAIM_SUPPORTED"], {"clip_mismatch_risk": 0.05})

        res = engine.fuse(img, ela, meta, txt, cv)
        self.assertEqual(set(res.keys()), {"score", "flags", "evidence"})
        self.assertEqual(res["evidence"]["verdict"], "AUTHENTIC")
        self.assertGreaterEqual(res["evidence"]["confidence"], 0.70)
        self.assertIn("signal_weights", res["evidence"])
        self.assertIn("signal_contributions", res["evidence"])

    def test_verdict_synthetic(self) -> None:
        engine = self._clean_engine()
        img = make_module_result(0.92, ["HIGH_SYNTHETIC_PROBABILITY"])
        ela = make_module_result(0.14, ["LOW_ELA_ANOMALY"])
        meta = make_module_result(0.38, ["MISSING_EXIF", "NO_C2PA_MANIFEST"], {"exif_present": False})

        res = engine.fuse(img, ela, meta, text_result=None, crossverify_result=None)
        self.assertEqual(res["evidence"]["verdict"], "SYNTHETIC")
        self.assertGreater(res["score"], 0.65)
        self.assertGreaterEqual(res["evidence"]["confidence"], 0.65)

    def test_verdict_manipulated_via_ela_and_rag(self) -> None:
        engine = self._clean_engine()
        # Case A: Spliced photo (low CLIP synthetic, high ELA + editing metadata)
        img_a = make_module_result(0.12, ["LOW_SYNTHETIC_PROBABILITY"])
        ela_a = make_module_result(0.84, ["HIGH_ELA_TAMPER_SIGNAL"])
        meta_a = make_module_result(0.72, ["EDITING_SOFTWARE_DETECTED", "SUSPICIOUS_METADATA"])
        res_a = engine.fuse(img_a, ela_a, meta_a)
        self.assertEqual(res_a["evidence"]["verdict"], "MANIPULATED")

        # Case B: Out-of-context photo contradicted by RAG
        ela_b = make_module_result(0.12, ["LOW_ELA_ANOMALY"])
        meta_b = make_module_result(0.38, ["MISSING_EXIF"])
        txt_b = make_module_result(0.10, ["LOW_AI_TEXT_PROBABILITY"], {"sensationalism_score": 0.3})
        cv_b = make_module_result(
            0.86,
            ["OUT_OF_CONTEXT_REUSED_IMAGE", "RAG_CLAIM_CONTRADICTED"],
            {"clip_mismatch_risk": 0.60},
        )
        res_b = engine.fuse(img_a, ela_b, meta_b, txt_b, cv_b)
        self.assertEqual(res_b["evidence"]["verdict"], "MANIPULATED")

    def test_unverifiable_on_weak_and_conflicting_signals(self) -> None:
        engine = self._clean_engine()

        # 1) Weak / ambiguous borderline scores
        weak_res = engine.fuse(
            make_module_result(0.50, ["BORDERLINE_IMAGE_SIGNAL"]),
            make_module_result(0.20, ["LOW_ELA_ANOMALY"]),
            make_module_result(0.38, ["MISSING_EXIF"]),
        )
        self.assertEqual(weak_res["evidence"]["verdict"], "UNVERIFIABLE")
        self.assertIn("WEAK_OR_INSUFFICIENT_SIGNALS", weak_res["flags"])

        # 2) Conflict: Verified authentic C2PA vs high CLIP synthetic score
        conflict_c2pa = engine.fuse(
            make_module_result(0.82, ["HIGH_SYNTHETIC_PROBABILITY"]),
            make_module_result(0.10, ["LOW_ELA_ANOMALY"]),
            make_module_result(0.0, ["C2PA_VALID_AUTHENTIC_PROVENANCE"]),
        )
        self.assertEqual(conflict_c2pa["evidence"]["verdict"], "UNVERIFIABLE")
        self.assertIn("CONFLICTING_SIGNALS", conflict_c2pa["flags"])

        # 3) Conflict: Authentic camera photo vs high AI text only (no RAG contradiction)
        conflict_text = engine.fuse(
            make_module_result(0.12, ["LOW_SYNTHETIC_PROBABILITY"]),
            make_module_result(0.10, ["LOW_ELA_ANOMALY"]),
            make_module_result(0.10, ["NO_C2PA_MANIFEST"], {"exif_present": True, "camera_make": "Sony"}),
            make_module_result(0.91, ["HIGH_AI_TEXT_PROBABILITY"], {"sensationalism_score": 0.0}),
            make_module_result(0.35, ["INSUFFICIENT_EXTERNAL_EVIDENCE"], {"clip_mismatch_risk": 0.25}),
        )
        self.assertEqual(conflict_text["evidence"]["verdict"], "UNVERIFIABLE")
        self.assertIn("CONFLICTING_SIGNALS", conflict_text["flags"])

    def test_supervised_fusion_fit_isotonic_and_temperature(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        X = np.zeros((n, len(FUSION_FEATURE_NAMES)), dtype=np.float32)
        y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=int)

        # Class 0 (authentic): low image/ela/meta/cv risk
        X[:100, 0] = rng.uniform(0.05, 0.35, size=100)
        X[:100, 1] = rng.uniform(0.05, 0.30, size=100)
        X[:100, 2] = rng.uniform(0.05, 0.35, size=100)
        X[:100, 5] = rng.uniform(0.05, 0.30, size=100)
        # Class 1 (synthetic/manipulated): high image or high ela/cv
        X[100:, 0] = rng.uniform(0.60, 0.98, size=100)
        X[100:, 1] = rng.uniform(0.25, 0.90, size=100)
        X[100:, 2] = rng.uniform(0.35, 0.85, size=100)
        X[100:, 5] = rng.uniform(0.40, 0.90, size=100)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = load_config()
            model_path = Path(tmpdir) / "fusion.joblib"
            cfg["fusion"]["model_path"] = str(model_path)

            engine = FusionEngine(cfg)
            meta = engine.fit(X, y, calibration_method="isotonic")
            self.assertEqual(meta["calibration_method"], "isotonic")
            engine.save_model(model_path)

            reloaded = FusionEngine(cfg)
            res = reloaded.fuse(
                make_module_result(0.90, ["HIGH_SYNTHETIC_PROBABILITY"]),
                make_module_result(0.20, ["LOW_ELA_ANOMALY"]),
                make_module_result(0.45, ["MISSING_EXIF"]),
            )
            self.assertTrue(res["evidence"]["used_trained_fusion_model"])
            self.assertIn(res["evidence"]["verdict"], {"SYNTHETIC", "MANIPULATED"})

        # Verify TemperatureScaler reduces ECE on overconfident probabilities
        overconf_probs = np.concatenate([np.full(50, 0.95), np.full(50, 0.05)])
        noisy_y = np.concatenate([np.array([1]*35 + [0]*15), np.array([0]*35 + [1]*15)])
        ece_before = compute_ece(noisy_y, overconf_probs)
        scaler = TemperatureScaler().fit(overconf_probs, noisy_y)
        ece_after = compute_ece(noisy_y, scaler.transform(overconf_probs))
        self.assertLess(ece_after, ece_before)

    def test_functional_fuse_wrapper(self) -> None:
        cfg = load_config()
        cfg["fusion"]["model_path"] = "data/artifacts/__nonexistent_fusion__.joblib"
        res = fuse_signals(
            make_module_result(0.90),
            make_module_result(0.10),
            make_module_result(0.38),
            config=cfg,
        )
        self.assertEqual(set(res.keys()), {"score", "flags", "evidence"})


if __name__ == "__main__":
    unittest.main()
