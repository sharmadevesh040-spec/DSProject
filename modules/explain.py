"""Plain-English verification explanation generator (Gemini API + deterministic fallback).

Produces a human-readable report listing each signal, its score, its weight
in the verdict, key diagnostic flags, and supporting cross-verification evidence.
Returns ``{score, flags, evidence}``.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from modules.config import load_config
from modules.llm_client import LLMClient
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

_SIGNAL_LABELS: dict[str, str] = {
    "image_detector": "CLIP Visual Authenticity Detector",
    "ela": "Error Level Analysis (ELA)",
    "metadata": "EXIF & C2PA Metadata Forensics",
    "text_detector": "AI-Text & Linguistic Detector",
    "crossverify": "Multimodal Cross-Verification (CLIP + FAISS + RAG)",
}

_EXPLAIN_SYSTEM_PROMPT = (
    "You are an expert digital forensics analyst explaining an automated "
    "content-authenticity verdict to a non-technical user. Write a clear, concise "
    "plain-English report in Markdown. You MUST:\n"
    "1. State the exact verdict (AUTHENTIC, MANIPULATED, SYNTHETIC, or UNVERIFIABLE) "
    "and calibrated confidence percentage provided in the input JSON.\n"
    "2. List EVERY active signal from signal_breakdown with its exact score (0.00-1.00), "
    "its exact weight in the verdict, and what its flags/evidence mean in plain English.\n"
    "3. Explain any conflicting or weak evidence if the verdict is UNVERIFIABLE.\n"
    "4. Do NOT invent any numbers, URLs, or facts not present in the input JSON."
)


class ExplanationGenerator:
    """Generate structured and plain-English verification explanations."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        """Initialize explanation generator with ``config.yaml`` and ``LLMClient``."""
        self.config = config or load_config()
        self.llm = llm_client or LLMClient(self.config)

    @staticmethod
    def _build_signal_breakdown(
        image_result: ModuleResult,
        ela_result: ModuleResult,
        metadata_result: ModuleResult,
        text_result: ModuleResult | None,
        crossverify_result: ModuleResult,
        fusion_result: ModuleResult,
        gradcam_result: ModuleResult | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble normalized per-signal breakdown rows with score, weight, and summary."""
        fusion_ev = fusion_result.get("evidence", {})
        weights = fusion_ev.get("signal_weights", {})
        contributions = fusion_ev.get("signal_contributions", {})

        raw_modules: list[tuple[str, ModuleResult | None]] = [
            ("image_detector", image_result),
            ("ela", ela_result),
            ("metadata", metadata_result),
            ("text_detector", text_result),
            ("crossverify", crossverify_result),
        ]

        rows: list[dict[str, Any]] = []
        for key, mod in raw_modules:
            if mod is None:
                continue
            mod_flags = list(mod.get("flags", []))
            mod_ev = mod.get("evidence", {})
            score = round(float(mod.get("score", 0.0)), 4)
            weight = round(float(weights.get(key, 0.0)), 4)
            contrib = round(float(contributions.get(key, score * weight)), 4)

            summary = ExplanationGenerator._summarize_signal(key, score, mod_flags, mod_ev)
            rows.append(
                {
                    "signal": key,
                    "label": _SIGNAL_LABELS.get(key, key),
                    "score": score,
                    "weight": weight,
                    "weighted_contribution": contrib,
                    "flags": mod_flags,
                    "summary": summary,
                }
            )

        if gradcam_result is not None:
            g_ev = gradcam_result.get("evidence", {})
            rows.append(
                {
                    "signal": "gradcam",
                    "label": "Grad-CAM Visual Saliency",
                    "score": round(float(gradcam_result.get("score", 0.0)), 4),
                    "weight": 0.0,
                    "weighted_contribution": 0.0,
                    "flags": list(gradcam_result.get("flags", [])),
                    "summary": (
                        f"Peak attention concentrated at normalized region "
                        f"{g_ev.get('hot_region_bbox_norm', 'N/A')} "
                        f"(high-salience area {g_ev.get('high_salience_area_ratio', 0.0):.1%})."
                    ),
                }
            )

        return rows

    @staticmethod
    def _summarize_signal(
        key: str,
        score: float,
        flags: list[str],
        ev: dict[str, Any],
    ) -> str:
        """Create a concise plain-English summary for one forensic/verification signal."""
        if key == "image_detector":
            pred = ev.get("predicted_class", "unknown")
            backbone = ev.get("backbone", "CLIP")
            return f"{backbone} classified the visual features as {pred} (synthetic probability {score:.2f})."

        if key == "ela":
            n_anom = ev.get("anomalous_block_count", 0)
            max_z = ev.get("max_block_zscore", 0.0)
            return (
                f"ELA detected {n_anom} anomalous grid patch(es) with peak block z-score {max_z:.2f} "
                f"(tamper likelihood {score:.2f})."
            )

        if key == "metadata":
            make = ev.get("camera_make")
            model = ev.get("camera_model")
            c2pa_status = (ev.get("c2pa") or {}).get("status", "unknown")
            editors = ev.get("matched_editing_software") or []
            ai_tags = ev.get("matched_ai_generators") or []
            parts = []
            if make or model:
                parts.append(f"camera EXIF ({make or ''} {model or ''})".strip())
            elif not ev.get("exif_present"):
                parts.append("no EXIF metadata found")
            if editors:
                parts.append(f"editing software tag(s): {', '.join(editors)}")
            if ai_tags:
                parts.append(f"AI generator tag(s): {', '.join(ai_tags)}")
            parts.append(f"C2PA status: {c2pa_status}")
            return "; ".join(parts).capitalize() + f" (risk {score:.2f})."

        if key == "text_detector":
            if "NO_TEXT_PROVIDED" in flags:
                return "No caption or text was provided (inactive signal)."
            sens = ev.get("sensationalism_score", 0.0)
            author = ev.get("predicted_author", "unknown")
            return f"Text classified as {author}-written (AI probability {score:.2f}, sensationalism {sens:.2f})."

        if key == "crossverify":
            if "NO_CAPTION_FOR_CROSSVERIFY" in flags:
                return f"No caption provided; near-duplicate archive status: {ev.get('near_duplicate_status', 'no_match')}."
            sim = ev.get("clip_similarity")
            judgments = ev.get("rag_judgments") or []
            stances = [j.get("stance") for j in judgments if j.get("stance")]
            sim_txt = f"{sim:.3f}" if sim is not None else "N/A"
            stance_txt = ", ".join(stances) if stances else "not evaluated"
            return (
                f"CLIP image-caption similarity {sim_txt}; near-duplicate status: "
                f"{ev.get('near_duplicate_status', 'no_match')}; RAG evidence stance: {stance_txt}."
            )

        return f"Signal score {score:.2f}."

    @staticmethod
    def _deterministic_report(
        verdict: str,
        confidence: float,
        cal_inauth_prob: float,
        breakdown: list[dict[str, Any]],
        fusion_ev: dict[str, Any],
        crossverify_ev: dict[str, Any],
    ) -> str:
        """Build a clean, deterministic Markdown report listing every signal, score, and weight."""
        lines = [
            f"### Verdict: **{verdict}** (Calibrated Confidence: **{confidence:.1%}**)",
            "",
        ]

        if verdict == "AUTHENTIC":
            lines.append(
                f"Overall forensic and contextual signals indicate this content is likely authentic "
                f"(calibrated inauthenticity risk: `{cal_inauth_prob:.2f}`)."
            )
        elif verdict == "SYNTHETIC":
            lines.append(
                f"Strong synthetic-generation indicators were detected across visual and/or provenance "
                f"signals (calibrated inauthenticity risk: `{cal_inauth_prob:.2f}`)."
            )
        elif verdict == "MANIPULATED":
            lines.append(
                f"Evidence points to post-capture editing, splicing, or out-of-context manipulation "
                f"(calibrated inauthenticity risk: `{cal_inauth_prob:.2f}`)."
            )
        else:
            uv_reasons = fusion_ev.get("unverifiable_reasons") or ["weak or conflicting evidence"]
            lines.append(
                "Signals are currently weak or conflicting, so a decisive authenticity call cannot be made "
                f"({', '.join(uv_reasons)})."
            )

        lines.extend(
            [
                "",
                "#### Signal Breakdown",
                "| Signal | Score | Weight in Verdict | Weighted Contribution | Summary |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for row in breakdown:
            lines.append(
                f"| {row['label']} | `{row['score']:.2f}` | `{row['weight']:.1%}` | "
                f"`{row['weighted_contribution']:.3f}` | {row['summary']} |"
            )

        rag_judgments = crossverify_ev.get("rag_judgments") or []
        if rag_judgments:
            lines.extend(["", "#### Fact-Check & RAG Evidence"])
            for j in rag_judgments:
                hit = j.get("top_hit") or {}
                src = hit.get("source", "Knowledge Base")
                sim = hit.get("similarity")
                sim_str = f" (sim={sim:.2f})" if sim is not None else ""
                lines.append(
                    f"- **Claim:** \"{j.get('claim', '')}\" -> **{j.get('stance', 'INSUFFICIENT')}** "
                    f"[{src}{sim_str}]: {j.get('rationale', '')}"
                )

        return "\n".join(lines)

    def analyze(
        self,
        image_result: ModuleResult,
        ela_result: ModuleResult,
        metadata_result: ModuleResult,
        text_result: ModuleResult | None,
        crossverify_result: ModuleResult,
        fusion_result: ModuleResult,
        gradcam_result: ModuleResult | None = None,
    ) -> ModuleResult:
        """Generate a plain-English verification report returning ``{score, flags, evidence}``."""
        t0 = time.perf_counter()
        fusion_ev = fusion_result.get("evidence", {})
        verdict = str(fusion_ev.get("verdict", "UNVERIFIABLE"))
        confidence = float(fusion_ev.get("confidence", 0.5))
        cal_inauth_prob = float(fusion_ev.get("calibrated_inauthentic_probability", fusion_result.get("score", 0.5)))

        breakdown = self._build_signal_breakdown(
            image_result=image_result,
            ela_result=ela_result,
            metadata_result=metadata_result,
            text_result=text_result,
            crossverify_result=crossverify_result,
            fusion_result=fusion_result,
            gradcam_result=gradcam_result,
        )

        llm_used = False
        llm_error: str | None = None
        report_md: str | None = None

        if self.llm.is_available():
            try:
                payload = {
                    "verdict": verdict,
                    "calibrated_confidence": round(confidence, 4),
                    "calibrated_inauthentic_probability": round(cal_inauth_prob, 4),
                    "unverifiable_reasons": fusion_ev.get("unverifiable_reasons", []),
                    "signal_breakdown": breakdown,
                    "rag_judgments": crossverify_result.get("evidence", {}).get("rag_judgments", []),
                }
                prompt = (
                    "Write a plain-English verification report for the following multimodal "
                    "authenticity analysis:\n\n"
                    f"```json\n{json.dumps(payload, indent=2)}\n```"
                )
                generated = self.llm.generate_text(prompt, system_instruction=_EXPLAIN_SYSTEM_PROMPT)
                if generated:
                    report_md = generated
                    llm_used = True
            except Exception as exc:
                logger.warning("LLM explanation failed (%s); using structured fallback.", exc)
                llm_error = f"{type(exc).__name__}: {exc}"

        if not report_md:
            report_md = self._deterministic_report(
                verdict=verdict,
                confidence=confidence,
                cal_inauth_prob=cal_inauth_prob,
                breakdown=breakdown,
                fusion_ev=fusion_ev,
                crossverify_ev=crossverify_result.get("evidence", {}),
            )

        flags = ["LLM_EXPLANATION_GENERATED" if llm_used else "STRUCTURED_FALLBACK_EXPLANATION"]
        if llm_error:
            flags.append("LLM_EXPLANATION_FALLBACK_TRIGGERED")

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return make_module_result(
            score=confidence,
            flags=flags,
            evidence={
                "verdict": verdict,
                "confidence": round(confidence, 4),
                "report_markdown": report_md,
                "signal_breakdown": breakdown,
                "llm_used": llm_used,
                "provider": self.llm.provider,
                "model": self.llm.model_name if llm_used else None,
                "llm_error": llm_error,
                "analysis_time_ms": elapsed_ms,
            },
        )


def explain_verdict(
    image_result: ModuleResult,
    ela_result: ModuleResult,
    metadata_result: ModuleResult,
    text_result: ModuleResult | None,
    crossverify_result: ModuleResult,
    fusion_result: ModuleResult,
    gradcam_result: ModuleResult | None = None,
    config: dict[str, Any] | None = None,
) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for explanation."""
    return ExplanationGenerator(config).analyze(
        image_result=image_result,
        ela_result=ela_result,
        metadata_result=metadata_result,
        text_result=text_result,
        crossverify_result=crossverify_result,
        fusion_result=fusion_result,
        gradcam_result=gradcam_result,
    )
