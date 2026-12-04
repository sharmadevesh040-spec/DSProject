"""Unit and integration tests for Phase 6 (Grad-CAM, Explain, SQLite DB, Pipeline)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image, ImageDraw

from db.database import VerificationDB, compute_input_hash
from modules.config import load_config
from modules.explain import ExplanationGenerator
from modules.gradcam import GradCAMAnalyzer
from modules.image_detector import get_image_detector
from modules.llm_client import LLMClient
from modules.pipeline import ContentVerificationPipeline
from modules.schema import make_module_result


class Phase6Tests(unittest.TestCase):
    """Verify Grad-CAM overlay, explanation report, SQLite logging, and pipeline."""

    def test_gradcam_vit_overlay_and_grad_restore(self) -> None:
        cfg = load_config()
        detector = get_image_detector(cfg)
        analyzer = GradCAMAnalyzer(cfg, image_detector=detector)

        img = Image.new("RGB", (160, 120), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.rectangle((40, 25, 120, 95), fill=(210, 40, 40))

        with tempfile.TemporaryDirectory() as tmpdir:
            overlay_path = Path(tmpdir) / "gradcam.png"
            overlay_pil, cam_2d, res = analyzer.compute_heatmap_and_overlay(
                img, target_class=1, save_overlay_path=overlay_path
            )
            self.assertEqual(set(res.keys()), {"score", "flags", "evidence"})
            self.assertEqual(overlay_pil.size, (160, 120))
            self.assertEqual(cam_2d.shape, (120, 160))
            self.assertTrue(overlay_path.exists())
            self.assertGreaterEqual(res["evidence"]["peak_activation"], 0.0)

        # Ensure frozen CLIP parameters remain frozen after Grad-CAM
        for p in detector._model.parameters():
            self.assertFalse(p.requires_grad)

    def test_explanation_generator_fallback_and_mocked_llm(self) -> None:
        img_res = make_module_result(0.88, ["HIGH_SYNTHETIC_PROBABILITY"], {"backbone": "ViT-B-32", "predicted_class": "synthetic"})
        ela_res = make_module_result(0.15, ["LOW_ELA_ANOMALY"], {"anomalous_block_count": 0, "max_block_zscore": 1.1})
        meta_res = make_module_result(0.38, ["MISSING_EXIF", "NO_C2PA_MANIFEST"], {"exif_present": False, "c2pa": {"status": "no_manifest"}})
        txt_res = make_module_result(0.20, ["LOW_AI_TEXT_PROBABILITY"], {"predicted_author": "human", "sensationalism_score": 0.1})
        cv_res = make_module_result(0.85, ["RAG_CLAIM_CONTRADICTED"], {"clip_similarity": 0.27, "near_duplicate_status": "no_match", "rag_judgments": [{"claim": "Pope wore puffer jacket", "stance": "CONTRADICTS", "rationale": "AI generated", "top_hit": {"source": "AP", "similarity": 0.72}}]})
        fusion_res = make_module_result(
            0.89,
            ["VERDICT_SYNTHETIC"],
            {
                "verdict": "SYNTHETIC",
                "confidence": 0.89,
                "calibrated_inauthentic_probability": 0.89,
                "signal_weights": {"image_detector": 0.36, "ela": 0.22, "metadata": 0.14, "text_detector": 0.10, "crossverify": 0.18},
                "signal_contributions": {"image_detector": 0.317, "ela": 0.033, "metadata": 0.053, "text_detector": 0.02, "crossverify": 0.153},
            },
        )

        # Offline structured report
        offline_llm = MagicMock(spec=LLMClient)
        offline_llm.is_available.return_value = False
        offline_llm.provider = "gemini"
        explainer_off = ExplanationGenerator(llm_client=offline_llm)
        rep_off = explainer_off.analyze(img_res, ela_res, meta_res, txt_res, cv_res, fusion_res)
        self.assertEqual(set(rep_off.keys()), {"score", "flags", "evidence"})
        self.assertIn("STRUCTURED_FALLBACK_EXPLANATION", rep_off["flags"])
        md = rep_off["evidence"]["report_markdown"]
        self.assertIn("SYNTHETIC", md)
        self.assertIn("36.0%", md)
        self.assertIn("0.88", md)

        # Mocked Gemini LLM explanation
        online_llm = MagicMock(spec=LLMClient)
        online_llm.is_available.return_value = True
        online_llm.provider = "gemini"
        online_llm.model_name = "gemini-2.5-flash"
        online_llm.generate_text.return_value = "## Verdict: SYNTHETIC (89.0%)\nDetailed signal report..."
        explainer_on = ExplanationGenerator(llm_client=online_llm)
        rep_on = explainer_on.analyze(img_res, ela_res, meta_res, txt_res, cv_res, fusion_res)
        self.assertIn("LLM_EXPLANATION_GENERATED", rep_on["flags"])
        self.assertTrue(rep_on["evidence"]["llm_used"])

    def test_sqlite_verification_db_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.sqlite"
            db = VerificationDB(db_path=db_path)
            self.assertEqual(db.count(), 0)

            img = Image.new("RGB", (64, 64), color=(10, 20, 30))
            h1 = compute_input_hash(img, "Sample caption")
            h2 = compute_input_hash(img, "Sample caption")
            self.assertEqual(h1, h2)

            row_id = db.log_verification(
                input_hash=h1,
                filename="sample.jpg",
                caption="Sample caption",
                signal_scores={
                    "image_detector": 0.91,
                    "ela": 0.14,
                    "metadata": 0.38,
                    "text_detector": 0.12,
                    "sensationalism": 0.05,
                    "crossverify": 0.25,
                    "gradcam": 0.62,
                    "fusion": 0.87,
                },
                verdict="SYNTHETIC",
                confidence=0.87,
                explanation="Report text",
                details={"fusion_flags": ["VERDICT_SYNTHETIC"]},
            )
            self.assertEqual(db.count(), 1)

            rec = db.get_by_id(row_id)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["verdict"], "SYNTHETIC")
            self.assertAlmostEqual(rec["confidence"], 0.87)
            self.assertEqual(len(db.find_by_hash(h1)), 1)
            self.assertEqual(len(db.get_recent(limit=5)), 1)

    def test_end_to_end_pipeline_with_db_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = load_config()
            cfg["paths"]["db_path"] = str(tmp / "pipeline.sqlite")
            cfg["crossverify"]["faiss_kb_index_path"] = str(tmp / "kb.index")
            cfg["crossverify"]["faiss_kb_meta_path"] = str(tmp / "kb_meta.json")
            cfg["crossverify"]["faiss_image_index_path"] = str(tmp / "img.index")
            cfg["crossverify"]["faiss_image_meta_path"] = str(tmp / "img_meta.json")

            pipeline = ContentVerificationPipeline(config=cfg)
            sample_path = tmp / "sample.jpg"
            Image.new("RGB", (128, 128), color=(80, 130, 190)).save(sample_path, format="JPEG")

            out = pipeline.verify(
                image=sample_path,
                caption="NASA and NOAA confirmed 2023 was the warmest calendar year on record globally.",
                include_gradcam=True,
                log_to_db=True,
            )
            self.assertIn(out["verdict"], {"AUTHENTIC", "MANIPULATED", "SYNTHETIC", "UNVERIFIABLE"})
            self.assertIsNotNone(out["record_id"])
            self.assertEqual(pipeline.db.count(), 1)
            self.assertIsNotNone(out["visuals"]["ela_image"])
            self.assertIsNotNone(out["visuals"]["gradcam_overlay"])
            self.assertGreater(len(out["explanation"]), 50)


if __name__ == "__main__":
    unittest.main()
