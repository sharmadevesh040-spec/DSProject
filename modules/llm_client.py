"""Shared LLM client adapter (Gemini API primary via .env, safe fallback).

Loads credentials exclusively via ``.env`` / environment variables. Used by
Phase 3 claim extraction and Phase 6 plain-English explanation generation.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from google import genai
from google.genai import types

from modules.config import get_env_var, load_config

logger = logging.getLogger(__name__)


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


class LLMClient:
    """Thin wrapper around the Google Gemini SDK with graceful offline fallback."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize provider configuration and read API key from ``.env``."""
        self.config = config or load_config()
        llm_cfg = self.config.get("llm", {})
        self.provider: str = str(llm_cfg.get("provider", "gemini")).lower()
        self.model_name: str = str(llm_cfg.get("gemini_model", "gemini-2.5-flash"))
        self.temperature: float = float(llm_cfg.get("temperature", 0.2))
        self.max_tokens: int = int(llm_cfg.get("max_tokens", 1024))

        raw_key = get_env_var("GEMINI_API_KEY") or ""
        # Treat placeholder template values as unconfigured
        if raw_key and not raw_key.startswith("your_"):
            self._api_key: str | None = raw_key.strip()
        else:
            self._api_key = None

        self._client: genai.Client | None = None

    def is_available(self) -> bool:
        """Return ``True`` when the configured LLM provider has a valid API key."""
        return self.provider == "gemini" and bool(self._api_key)

    def _get_client(self) -> genai.Client:
        if not self.is_available():
            raise RuntimeError("GEMINI_API_KEY is not configured in .env.")
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        """Generate a plain-text completion via Gemini API."""
        client = self._get_client()
        gen_cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=gen_cfg,
        )
        return (response.text or "").strip()

    def generate_json(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON response via Gemini API."""
        client = self._get_client()
        gen_cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            response_mime_type="application/json",
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=gen_cfg,
        )
        raw = (response.text or "").strip()
        return _extract_json_block(raw)
