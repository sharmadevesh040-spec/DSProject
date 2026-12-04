"""Unified end-to-end multimodal content verification pipeline.

Orchestrates Phases 1-6:
1. CLIP image real-vs-AI detection (``image_detector.py``)
2. Error Level Analysis (``ela.py``)
3. EXIF + PNG + C2PA metadata forensics (``metadata.py``)
4. AI-text + sensationalism detection (``text_detector.py``)
5. Cross-verification: CLIP consistency + FAISS lookup + MiniLM RAG (``crossverify.py``)
6. Multimodal fusion + calibration (``fusion.py``)
7. Grad-CAM visual saliency overlay (``gradcam.py``)
8. Plain-English explanation report (``explain.py``)
9. SQLite verification history logging (``db/database.py``)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from db.database import VerificationDB, compute_input_hash
from modules.config import load_config
from modules.crossverify import CrossVerifier, get_cross_verifier
from modules.ela import ELAAnalyzer
from modules.explain import ExplanationGenerator
from modules.fusion import FusionEngine, get_fusion_engine
from modules.gradcam import GradCAMAnalyzer
from modules.image_detector import CLIPImageDetector, get_image_detector
from modules.metadata import MetadataAnalyzer
from modules.text_detector import TextDetector, get_text_detector

ImageInput = str | Path | Image.Image


class ContentVerificationPipeline:
    """Reusable end-to-end multimodal authenticity verification orchestrator."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        db: VerificationDB | None = None,
    ) -> None:
        self.config = config or load_config()
        self.image_detector: CLIPImageDetector = get_image_detector(self.config)
        self.ela = ELAAnalyzer(self.config)
        self.metadata = MetadataAnalyzer(self.config)
        self.text_detector: TextDetector = get_text_detector(self.config)
        self.crossverify: CrossVerifier = get_cross_verifier(self.config)
        self.fusion: FusionEngine = get_fusion_engine(self.config)
        self.gradcam = GradCAMAnalyzer(self.config, image_detector=self.image_detector)
        self.explainer = ExplanationGenerator(self.config)
        self.db = db or VerificationDB(config=self.config)

    def verify(
        self,
        image: ImageInput,
        caption: str | None = None,
        filename: str | None = None,
        include_gradcam: bool = True,
        log_to_db: bool = True,
        save_overlay_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run full verification pipeline and optionally persist to SQLite.

        Returns a rich dictionary containing ``verdict``, ``confidence``,
        ``explanation``, per-module ``modules`` dicts, ``visuals`` (PIL images
        for ELA & Grad-CAM), ``record_id``, and ``input_hash``.
        """
        t0 = time.perf_counter()

        img_res = self.image_detector.analyze(image)
        ela_res = self.ela.analyze(image)
        meta_res = self.metadata.analyze(image)
        text_res = self.text_detector.analyze(caption)
        cv_res = self.crossverify.analyze(image, caption)

        fusion_res = self.fusion.fuse(
            image_result=img_res,
            ela_result=ela_res,
            metadata_result=meta_res,
            text_result=text_res,
            crossverify_result=cv_res,
        )

        gradcam_res = None
        gradcam_overlay: Image.Image | None = None
        if include_gradcam:
            verdict_prelim = fusion_res["evidence"]["verdict"]
            target_cls = 0 if verdict_prelim == "AUTHENTIC" else 1
            gradcam_overlay, _, gradcam_res = self.gradcam.compute_heatmap_and_overlay(
                image=image,
                target_class=target_cls,
                save_overlay_path=save_overlay_path,
            )

        ela_visual = self.ela.generate_ela_image(image)
        explain_res = self.explainer.analyze(
            image_result=img_res,
            ela_result=ela_res,
            metadata_result=meta_res,
            text_result=text_res,
            crossverify_result=cv_res,
            fusion_result=fusion_res,
            gradcam_result=gradcam_res,
        )

        verdict = str(fusion_res["evidence"]["verdict"])
        confidence = float(fusion_res["evidence"]["confidence"])
        explanation_md = str(explain_res["evidence"]["report_markdown"])
        input_hash = compute_input_hash(image, caption)

        record_id: int | None = None
        if log_to_db:
            inferred_name = filename or (Path(image).name if isinstance(image, (str, Path)) else "uploaded_image")
            record_id = self.db.log_verification(
                input_hash=input_hash,
                filename=inferred_name,
                caption=caption,
                signal_scores={
                    "image_detector": img_res["score"],
                    "ela": ela_res["score"],
                    "metadata": meta_res["score"],
                    "text_detector": text_res["score"],
                    "sensationalism": text_res["evidence"].get("sensationalism_score", 0.0),
                    "crossverify": cv_res["score"],
                    "gradcam": gradcam_res["score"] if gradcam_res else None,
                    "fusion": fusion_res["score"],
                },
                verdict=verdict,
                confidence=confidence,
                explanation=explanation_md,
                details={
                    "signal_breakdown": explain_res["evidence"]["signal_breakdown"],
                    "fusion_flags": fusion_res["flags"],
                    "unverifiable_reasons": fusion_res["evidence"].get("unverifiable_reasons", []),
                },
            )

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "verdict": verdict,
            "confidence": confidence,
            "input_hash": input_hash,
            "record_id": record_id,
            "explanation": explanation_md,
            "total_time_ms": total_ms,
            "modules": {
                "image_detector": img_res,
                "ela": ela_res,
                "metadata": meta_res,
                "text_detector": text_res,
                "crossverify": cv_res,
                "fusion": fusion_res,
                "gradcam": gradcam_res,
                "explain": explain_res,
            },
            "visuals": {
                "ela_image": ela_visual,
                "gradcam_overlay": gradcam_overlay,
            },
        }
