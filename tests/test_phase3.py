"""Unit and integration tests for Phase 3 (TextDetector + ClaimExtractor)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from modules.claim_extractor import ClaimExtractor, extract_claims
from modules.llm_client import _extract_json_block
from modules.text_detector import TextDetector, detect_text


class Phase3Tests(unittest.TestCase):
    """Verify AI-text detection, sensationalism flags, and claim extraction."""

    def test_empty_text_handling(self) -> None:
        text_res = TextDetector().analyze("")
        self.assertEqual(set(text_res.keys()), {"score", "flags", "evidence"})
        self.assertEqual(text_res["score"], 0.0)
        self.assertIn("NO_TEXT_PROVIDED", text_res["flags"])

        claim_res = extract_claims("   ")
        self.assertEqual(set(claim_res.keys()), {"score", "flags", "evidence"})
        self.assertEqual(claim_res["score"], 0.0)
        self.assertIn("NO_TEXT_PROVIDED", claim_res["flags"])

    def test_sensationalism_heuristics(self) -> None:
        td = TextDetector()
        hype = "BREAKING!! SHOCKING COVERUP EXPOSED! SHARE NOW BEFORE DELETED!!"
        score_hype, flags_hype, details_hype = td.analyze_sensationalism(hype)
        self.assertGreaterEqual(score_hype, 0.60)
        self.assertIn("SENSATIONAL_ALL_CAPS", flags_hype)
        self.assertIn("EXCESSIVE_PUNCTUATION", flags_hype)
        self.assertIn("SENSATIONAL_CLICKBAIT_PHRASES", flags_hype)
        self.assertIn("HIGH_SENSATIONALISM", flags_hype)
        self.assertGreaterEqual(len(details_hype["matched_phrases"]), 3)

        calm = "Local officials opened the repaired downtown bridge on Tuesday morning."
        score_calm, flags_calm, _ = td.analyze_sensationalism(calm)
        self.assertLess(score_calm, 0.15)
        self.assertEqual(flags_calm, [])

    def test_roberta_ai_vs_human_live_inference(self) -> None:
        human_text = (
            "honestly walked past the stadium earlier and saw traffic backed up like crazy, "
            "pretty sure they finished paving the side street yesterday though."
        )
        ai_text = (
            "Photosynthesis is a vital biological process in which green plants, algae, and certain "
            "bacteria convert light energy into chemical energy. Through this mechanism, carbon dioxide "
            "and water are transformed into glucose and oxygen, thereby sustaining ecosystems worldwide."
        )

        human_res = detect_text(human_text)
        ai_res = detect_text(ai_text)

        self.assertEqual(set(human_res.keys()), {"score", "flags", "evidence"})
        self.assertEqual(set(ai_res.keys()), {"score", "flags", "evidence"})
        self.assertGreater(ai_res["score"], human_res["score"])
        self.assertGreater(ai_res["score"], 0.50)

    def test_claim_extractor_fallback_and_mocked_llm(self) -> None:
        # 1) Deterministic fallback on factual news post
        mock_llm_off = MagicMock()
        mock_llm_off.is_available.return_value = False
        mock_llm_off.provider = "gemini"

        extractor_off = ClaimExtractor(llm_client=mock_llm_off)
        factual = "The European Central Bank raised interest rates by 0.25% in March 2024. Nice weather today!"
        res_off = extractor_off.analyze(factual)
        self.assertEqual(set(res_off.keys()), {"score", "flags", "evidence"})
        self.assertIn("FALLBACK_RULE_BASED_EXTRACTION", res_off["flags"])
        self.assertIn("CHECKWORTHY_CLAIMS_FOUND", res_off["flags"])
        self.assertGreaterEqual(res_off["evidence"]["checkworthy_count"], 1)

        # 2) Mocked Gemini JSON extraction path
        mock_llm_on = MagicMock()
        mock_llm_on.is_available.return_value = True
        mock_llm_on.provider = "gemini"
        mock_llm_on.model_name = "gemini-2.5-flash"
        mock_llm_on.generate_json.return_value = {
            "claims": [
                {
                    "claim": "Floodwaters submerged Main Street in Springfield on April 4, 2025.",
                    "claim_type": "factual_event",
                    "checkworthy": True,
                }
            ],
            "entities": ["Main Street", "Springfield"],
            "summary": "Flooding claim in Springfield.",
        }
        extractor_on = ClaimExtractor(llm_client=mock_llm_on)
        res_on = extractor_on.analyze("Floodwaters submerged Main Street in Springfield on April 4, 2025.")
        self.assertIn("LLM_CLAIM_EXTRACTION", res_on["flags"])
        self.assertTrue(res_on["evidence"]["llm_used"])
        self.assertEqual(res_on["evidence"]["entities"], ["Main Street", "Springfield"])
        self.assertGreater(res_on["score"], 0.5)

    def test_json_block_parser(self) -> None:
        wrapped = 'Here is the result:\n```json\n{"claims": [], "entities": ["Paris"]}\n```'
        parsed = _extract_json_block(wrapped)
        self.assertEqual(parsed["entities"], ["Paris"])


if __name__ == "__main__":
    unittest.main()
