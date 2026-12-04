"""AI-generated text and sensational-language detection module.

Uses Hugging Face ``Hello-SimpleAI/chatgpt-detector-roberta`` (HC3-trained) to
estimate AI-authorship probability, paired with configurable rule-based
sensationalism and clickbait heuristics.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Iterable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from modules.config import load_config, resolve_device
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\b[\w'-]+\b")


class TextDetector:
    """HC3 RoBERTa AI-text classifier + rule-based sensational-language detector."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize text detector settings from ``config.yaml``."""
        self.config = config or load_config()
        text_cfg = self.config.get("text_detector", {})
        runtime_cfg = self.config.get("runtime", {})

        self.model_name: str = text_cfg.get(
            "model_name", "Hello-SimpleAI/chatgpt-detector-roberta"
        )
        self.max_length: int = int(text_cfg.get("max_length", 512))
        self.device: str = resolve_device(runtime_cfg.get("device", "cpu"))
        self.thresholds: dict[str, float] = text_cfg.get(
            "thresholds",
            {
                "ai_text_high": 0.75,
                "ai_text_suspicious": 0.50,
                "sensational_high": 0.60,
                "sensational_suspicious": 0.35,
            },
        )
        self.sensational_phrases: list[str] = [
            str(p).lower()
            for p in text_cfg.get(
                "sensational_phrases",
                [
                    "breaking",
                    "shocking",
                    "must see",
                    "share before deleted",
                    "coverup",
                    "cover-up",
                    "bombshell",
                    "unbelievable",
                    "exposed",
                    "100% proof",
                    "urgent",
                    "wake up",
                    "share now",
                ],
            )
        ]

        self._tokenizer: Any = None
        self._model: Any = None
        self._ai_label_idx: int = 1

    def _ensure_model_loaded(self) -> None:
        """Lazy-load the pretrained RoBERTa tokenizer and sequence classifier."""
        if self._model is not None:
            return
        logger.info("Loading AI-text detector %s on %s", self.model_name, self.device)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        model.to(self.device)
        model.eval()

        # Dynamically identify the AI/ChatGPT class index from model config
        id2label = getattr(model.config, "id2label", {0: "Human", 1: "ChatGPT"})
        ai_idx = 1
        for idx, label in id2label.items():
            norm = str(label).lower()
            if any(tok in norm for tok in ("chatgpt", "ai", "fake", "synthetic", "machine")):
                ai_idx = int(idx)
                break

        self._tokenizer = tokenizer
        self._model = model
        self._ai_label_idx = ai_idx

    def analyze_sensationalism(self, text: str) -> tuple[float, list[str], dict[str, Any]]:
        """Detect clickbait, ALL-CAPS shouting, and excessive punctuation signals.

        Args:
            text: Input caption or article snippet.

        Returns:
            Tuple ``(sensationalism_score, flags, details)``.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return 0.0, [], {
                "word_count": 0,
                "all_caps_words": [],
                "exclamation_count": 0,
                "question_count": 0,
                "matched_phrases": [],
            }

        words = _WORD_RE.findall(cleaned)
        alpha_words = [w for w in words if any(c.isalpha() for c in w)]
        all_caps_words = [
            w for w in alpha_words if len(w) >= 4 and w.isupper()
        ]
        caps_ratio = len(all_caps_words) / max(len(alpha_words), 1)

        excl_count = cleaned.count("!")
        quest_count = cleaned.count("?")
        multi_punct_runs = len(re.findall(r"[!?]{2,}", cleaned))

        lower_text = cleaned.lower()
        matched_phrases = [p for p in self.sensational_phrases if p in lower_text]

        # Bounded additive scoring in [0, 1]
        caps_score = min(0.35, caps_ratio * 1.1) if len(all_caps_words) >= 1 else 0.0
        punct_score = min(0.30, 0.08 * excl_count + 0.12 * multi_punct_runs + (0.05 if quest_count >= 2 else 0.0))
        phrase_score = min(0.55, 0.25 * len(matched_phrases))
        sensational_score = float(min(1.0, caps_score + punct_score + phrase_score))

        flags: list[str] = []
        if len(all_caps_words) >= 2 or caps_ratio >= 0.25:
            flags.append("SENSATIONAL_ALL_CAPS")
        if excl_count >= 2 or multi_punct_runs >= 1:
            flags.append("EXCESSIVE_PUNCTUATION")
        if matched_phrases:
            flags.append("SENSATIONAL_CLICKBAIT_PHRASES")

        high_th = float(self.thresholds.get("sensational_high", 0.60))
        susp_th = float(self.thresholds.get("sensational_suspicious", 0.35))
        if sensational_score >= high_th:
            flags.append("HIGH_SENSATIONALISM")
        elif sensational_score >= susp_th:
            flags.append("MODERATE_SENSATIONALISM")

        details = {
            "word_count": len(words),
            "all_caps_words": all_caps_words[:10],
            "caps_ratio": round(caps_ratio, 4),
            "exclamation_count": excl_count,
            "question_count": quest_count,
            "multi_punct_runs": multi_punct_runs,
            "matched_phrases": matched_phrases,
        }
        return round(sensational_score, 6), flags, details

    @torch.inference_mode()
    def predict_proba(
        self,
        texts: Iterable[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Compute AI-generated text probabilities for a batch of texts.

        Args:
            texts: Sequence of strings to score.
            batch_size: Mini-batch size for CPU/GPU inference.

        Returns:
            Float32 numpy array of AI probabilities in ``[0, 1]``.
        """
        self._ensure_model_loaded()
        assert self._tokenizer is not None and self._model is not None

        text_list = [str(t or "").strip() for t in texts]
        if not text_list:
            return np.empty((0,), dtype=np.float32)

        probs_out: list[np.ndarray] = []
        for start in range(0, len(text_list), batch_size):
            chunk = text_list[start : start + batch_size]
            encoded = self._tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self._model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[:, self._ai_label_idx]
            probs_out.append(probs.cpu().numpy().astype(np.float32))

        return np.concatenate(probs_out)

    def analyze(self, text: str | None) -> ModuleResult:
        """Analyze caption/text for AI authorship and sensational language.

        Returns ``{score, flags, evidence}`` where ``score`` is the estimated
        AI-text probability in ``[0, 1]`` (``0.0`` when no text is provided).
        """
        t0 = time.perf_counter()
        cleaned = (text or "").strip()

        if not cleaned:
            return make_module_result(
                score=0.0,
                flags=["NO_TEXT_PROVIDED"],
                evidence={
                    "model_name": self.model_name,
                    "device": self.device,
                    "text_length_chars": 0,
                    "word_count": 0,
                    "ai_probability": 0.0,
                    "sensationalism_score": 0.0,
                    "sensationalism_details": {},
                    "analysis_time_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
            )

        sens_score, sens_flags, sens_details = self.analyze_sensationalism(cleaned)
        ai_prob = float(self.predict_proba([cleaned], batch_size=1)[0])

        high_th = float(self.thresholds.get("ai_text_high", 0.75))
        susp_th = float(self.thresholds.get("ai_text_suspicious", 0.50))

        flags: list[str] = []
        if ai_prob >= high_th:
            flags.append("HIGH_AI_TEXT_PROBABILITY")
        elif ai_prob >= susp_th:
            flags.append("SUSPICIOUS_AI_TEXT_STYLE")
        else:
            flags.append("LOW_AI_TEXT_PROBABILITY")

        if sens_details["word_count"] < 8:
            flags.append("SHORT_TEXT_LOW_CONFIDENCE")

        flags.extend(sens_flags)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return make_module_result(
            score=ai_prob,
            flags=flags,
            evidence={
                "model_name": self.model_name,
                "device": self.device,
                "text_length_chars": len(cleaned),
                "word_count": sens_details["word_count"],
                "ai_probability": round(ai_prob, 6),
                "human_probability": round(1.0 - ai_prob, 6),
                "predicted_author": "ai" if ai_prob >= susp_th else "human",
                "sensationalism_score": sens_score,
                "sensationalism_details": sens_details,
                "analysis_time_ms": elapsed_ms,
            },
        )


_TEXT_DETECTOR_CACHE: dict[str, TextDetector] = {}


def get_text_detector(config: dict[str, Any] | None = None) -> TextDetector:
    """Return a cached ``TextDetector`` instance keyed by model and device."""
    cfg = config or load_config()
    text_cfg = cfg.get("text_detector", {})
    runtime_cfg = cfg.get("runtime", {})
    key = (
        f"{text_cfg.get('model_name', 'Hello-SimpleAI/chatgpt-detector-roberta')}:"
        f"{resolve_device(runtime_cfg.get('device', 'cpu'))}"
    )
    if key not in _TEXT_DETECTOR_CACHE:
        _TEXT_DETECTOR_CACHE[key] = TextDetector(cfg)
    return _TEXT_DETECTOR_CACHE[key]


def detect_text(text: str | None, config: dict[str, Any] | None = None) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for input text."""
    return get_text_detector(config).analyze(text)
