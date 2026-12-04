"""Unit and live integration tests for Phase 4 (CrossVerifier: CLIP, FAISS, RAG)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image, ImageDraw

from modules.config import load_config
from modules.crossverify import CrossVerifier, ImageReferenceIndex, KnowledgeBaseRAG
from modules.llm_client import LLMClient


class Phase4Tests(unittest.TestCase):
    """Verify CLIP consistency, FAISS near-duplicate lookup, and MiniLM+FAISS RAG."""

    @staticmethod
    def _build_temp_config(tmpdir: str) -> dict:
        cfg = load_config()
        tmp = Path(tmpdir)
        cfg["crossverify"]["faiss_kb_index_path"] = str(tmp / "kb.index")
        cfg["crossverify"]["faiss_kb_meta_path"] = str(tmp / "kb_meta.json")
        cfg["crossverify"]["faiss_image_index_path"] = str(tmp / "img.index")
        cfg["crossverify"]["faiss_image_meta_path"] = str(tmp / "img_meta.json")
        return cfg

    @staticmethod
    def _offline_llm(cfg: dict) -> LLMClient:
        llm = MagicMock(spec=LLMClient)
        llm.is_available.return_value = False
        llm.provider = "gemini"
        llm.model_name = "gemini-2.5-flash"
        return llm

    def test_rag_contradiction_support_and_insufficient(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._build_temp_config(tmpdir)
            rag = KnowledgeBaseRAG(cfg)
            verifier = CrossVerifier(cfg, rag=rag, llm_client=self._offline_llm(cfg))

            # Draw a simple blue/white image
            img = Image.new("RGB", (128, 128), color=(30, 80, 200))

            # 1) Known debunked claim in KB
            debunked_res = verifier.analyze(
                img,
                "Pope Francis wore a white Balenciaga puffer jacket in Rome in March 2023.",
            )
            self.assertEqual(set(debunked_res.keys()), {"score", "flags", "evidence"})
            self.assertIn("RAG_CLAIM_CONTRADICTED", debunked_res["flags"])
            self.assertGreater(debunked_res["score"], 0.60)

            # 2) Verified factual claim in KB
            verified_res = verifier.analyze(
                img,
                "NASA and NOAA confirmed 2023 was the warmest calendar year on record globally since 1880.",
            )
            self.assertIn("RAG_CLAIM_SUPPORTED", verified_res["flags"])
            self.assertLess(verified_res["score"], debunked_res["score"])

            # 3) Unrelated claim not in KB -> INSUFFICIENT
            unseen_res = verifier.analyze(
                img,
                "A small bakery in Lisbon launched a new croissant flavor on Tuesday.",
            )
            self.assertIn("INSUFFICIENT_EXTERNAL_EVIDENCE", unseen_res["flags"])

    def test_clip_image_caption_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._build_temp_config(tmpdir)
            verifier = CrossVerifier(cfg, llm_client=self._offline_llm(cfg))

            # Construct a clean geometric red circle on white background
            img = Image.new("RGB", (224, 224), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.ellipse((42, 42, 182, 182), fill=(220, 20, 20))

            match_res = verifier.analyze(img, "A bright red circle on a plain white background")
            mismatch_res = verifier.analyze(
                img, "Polar bears walking across Arctic sea ice under northern lights"
            )

            sim_match = match_res["evidence"]["clip_similarity"]
            sim_mismatch = mismatch_res["evidence"]["clip_similarity"]
            self.assertIsNotNone(sim_match)
            self.assertIsNotNone(sim_mismatch)
            self.assertGreater(sim_match, sim_mismatch)

    def test_faiss_near_duplicate_out_of_context_and_no_caption(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = self._build_temp_config(tmpdir)
            img_index = ImageReferenceIndex(cfg)
            verifier = CrossVerifier(
                cfg, image_index=img_index, llm_client=self._offline_llm(cfg)
            )

            ref_img = Image.new("RGB", (128, 128), color=(40, 160, 90))
            draw = ImageDraw.Draw(ref_img)
            draw.rectangle((20, 20, 100, 100), fill=(240, 200, 30))

            added = img_index.add_references(
                [
                    {
                        "id": "archive_001",
                        "image": ref_img,
                        "caption": "Historic yellow pavilion photographed in a public garden in 2018",
                        "label": "authentic",
                        "source": "Archive",
                    }
                ]
            )
            self.assertEqual(added, 1)

            # Query with the exact/near-identical image under a fabricated breaking caption
            reused_res = verifier.analyze(
                ref_img, "Explosion destroyed the downtown power plant yesterday evening!"
            )
            self.assertIn("NEAR_DUPLICATE_IMAGE_FOUND", reused_res["flags"])
            self.assertIn("OUT_OF_CONTEXT_REUSED_IMAGE", reused_res["flags"])
            self.assertGreater(reused_res["score"], 0.55)

            # No-caption check
            no_cap_res = verifier.analyze(Image.new("RGB", (64, 64), color=(10, 10, 10)), None)
            self.assertIn("NO_CAPTION_FOR_CROSSVERIFY", no_cap_res["flags"])
            self.assertIsNone(no_cap_res["evidence"]["clip_similarity"])


if __name__ == "__main__":
    unittest.main()
