"""Claim extraction module backed by Gemini API with rule-based fallback.

Extracts atomic, fact-checkable claims, entities, and temporal markers from
captions or social-media text. Always returns ``{score, flags, evidence}``.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from modules.config import load_config
from modules.llm_client import LLMClient
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBER_OR_DATE_RE = re.compile(
    r"\b(?:\d{4}|\d+(?:\.\d+)?%?|\$\d+|\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b)\b",
    re.IGNORECASE,
)
_ENTITY_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+){0,3}\b")
_FACTUAL_VERBS = {
    "announced",
    "arrested",
    "banned",
    "collapsed",
    "confirmed",
    "destroyed",
    "discovered",
    "erupted",
    "killed",
    "launched",
    "passed",
    "released",
    "resigned",
    "signed",
    "struck",
    "won",
    "declared",
    "happened",
    "occurred",
    "caused",
}

_SYSTEM_PROMPT = (
    "You are a fact-checking claim extractor. Given a social-media caption or "
    "news snippet, extract atomic verifiable factual claims (ignoring pure opinions). "
    "Return valid JSON with exact keys: "
    '"claims" (list of objects with "claim", "claim_type", "checkworthy"), '
    '"entities" (list of strings), and "summary" (short string). '
    'Allowed claim_type values: "factual_event", "attribution", "quantity", "location", "opinion".'
)


class ClaimExtractor:
    """Extract checkworthy factual claims using Gemini API or deterministic rules."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        """Initialize the claim extractor and underlying LLM client."""
        self.config = config or load_config()
        self.llm = llm_client or LLMClient(self.config)

    @staticmethod
    def _rule_based_extract(text: str) -> dict[str, Any]:
        """Deterministic fallback claim extractor when no LLM API key is active."""
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
        if not sentences:
            sentences = [text.strip()]

        entities: list[str] = []
        seen_entities: set[str] = set()
        for match in _ENTITY_SPAN_RE.findall(text):
            cleaned = match.strip()
            if len(cleaned) > 1 and cleaned.lower() not in {"the", "this", "that", "breaking", "urgent"}:
                if cleaned not in seen_entities:
                    seen_entities.add(cleaned)
                    entities.append(cleaned)

        claims: list[dict[str, Any]] = []
        for sent in sentences:
            lower_tokens = set(re.findall(r"[a-z]+", sent.lower()))
            has_num_or_date = bool(_NUMBER_OR_DATE_RE.search(sent))
            has_factual_verb = bool(lower_tokens & _FACTUAL_VERBS)
            has_entities = bool(_ENTITY_SPAN_RE.search(sent))
            is_question_only = sent.endswith("?") and not has_num_or_date

            checkworthy = (has_num_or_date or has_factual_verb or (has_entities and len(sent.split()) >= 5)) and not is_question_only

            if has_num_or_date:
                ctype = "quantity"
            elif has_factual_verb:
                ctype = "factual_event"
            elif has_entities and checkworthy:
                ctype = "location"
            else:
                ctype = "opinion"

            claims.append(
                {
                    "claim": sent,
                    "claim_type": ctype,
                    "checkworthy": bool(checkworthy),
                }
            )

        return {
            "claims": claims,
            "entities": entities[:15],
            "summary": sentences[0][:160],
        }

    def analyze(self, text: str | None) -> ModuleResult:
        """Extract claims from text and return ``{score, flags, evidence}``.

        ``score`` represents checkworthiness density in ``[0.0, 1.0]``.
        """
        t0 = time.perf_counter()
        cleaned = (text or "").strip()

        if not cleaned:
            return make_module_result(
                score=0.0,
                flags=["NO_TEXT_PROVIDED"],
                evidence={
                    "claims": [],
                    "entities": [],
                    "claim_count": 0,
                    "checkworthy_count": 0,
                    "llm_used": False,
                    "provider": self.llm.provider,
                    "model": None,
                    "analysis_time_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
            )

        llm_used = False
        llm_error: str | None = None
        parsed: dict[str, Any] | None = None

        if self.llm.is_available():
            try:
                prompt = f'Extract verifiable claims from this caption/text:\n"""\n{cleaned}\n"""'
                parsed = self.llm.generate_json(prompt, system_instruction=_SYSTEM_PROMPT)
                if isinstance(parsed, dict) and isinstance(parsed.get("claims"), list):
                    llm_used = True
                else:
                    llm_error = "invalid_json_structure"
                    parsed = None
            except Exception as exc:
                logger.warning("LLM claim extraction failed (%s); using fallback.", exc)
                llm_error = f"{type(exc).__name__}: {exc}"
                parsed = None

        if parsed is None:
            parsed = self._rule_based_extract(cleaned)

        raw_claims = parsed.get("claims", [])
        claims: list[dict[str, Any]] = []
        for item in raw_claims:
            if isinstance(item, dict) and item.get("claim"):
                claims.append(
                    {
                        "claim": str(item["claim"]).strip(),
                        "claim_type": str(item.get("claim_type", "factual_event")),
                        "checkworthy": bool(item.get("checkworthy", True)),
                    }
                )
            elif isinstance(item, str) and item.strip():
                claims.append(
                    {
                        "claim": item.strip(),
                        "claim_type": "factual_event",
                        "checkworthy": True,
                    }
                )

        entities = [str(e).strip() for e in parsed.get("entities", []) if str(e).strip()]
        checkworthy_claims = [c for c in claims if c["checkworthy"]]

        if not claims:
            score = 0.0
        else:
            ratio = len(checkworthy_claims) / len(claims)
            volume_boost = min(0.25, 0.1 * len(checkworthy_claims))
            score = float(min(1.0, 0.75 * ratio + (volume_boost if checkworthy_claims else 0.0)))

        flags: list[str] = []
        flags.append("LLM_CLAIM_EXTRACTION" if llm_used else "FALLBACK_RULE_BASED_EXTRACTION")
        if checkworthy_claims:
            flags.append("CHECKWORTHY_CLAIMS_FOUND")
        else:
            flags.append("NO_VERIFIABLE_CLAIMS")
        if llm_error:
            flags.append("LLM_FALLBACK_TRIGGERED")

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return make_module_result(
            score=score,
            flags=flags,
            evidence={
                "claims": claims,
                "checkworthy_claims": [c["claim"] for c in checkworthy_claims],
                "entities": entities,
                "claim_count": len(claims),
                "checkworthy_count": len(checkworthy_claims),
                "summary": parsed.get("summary", ""),
                "llm_used": llm_used,
                "provider": self.llm.provider,
                "model": self.llm.model_name if llm_used else None,
                "llm_error": llm_error,
                "analysis_time_ms": elapsed_ms,
            },
        )


def extract_claims(text: str | None, config: dict[str, Any] | None = None) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for claim extraction."""
    return ClaimExtractor(config).analyze(text)
