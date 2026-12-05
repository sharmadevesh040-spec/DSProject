"""Multimodal signal fusion and confidence calibration module.

Combines standardized ``{score, flags, evidence}`` outputs from:
- ``image_detector`` (CLIP real-vs-AI)
- ``ela`` (Pillow Error Level Analysis)
- ``metadata`` (EXIF + PNG chunks + C2PA)
- ``text_detector`` (RoBERTa AI-text + sensationalism)
- ``crossverify`` (CLIP consistency + FAISS near-duplicate + MiniLM RAG)

Supports both a domain-informed prior combiner (bootstrap mode) and a fitted
``scikit-learn`` LogisticRegression + Isotonic/Temperature calibration pipeline.
Returns ``{score, flags, evidence}`` with one of four verdicts:
``AUTHENTIC``, ``MANIPULATED``, ``SYNTHETIC``, or ``UNVERIFIABLE``.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from modules.config import load_config, resolve_path
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

FUSION_FEATURE_NAMES: list[str] = [
    "image_synth_score",
    "ela_tamper_score",
    "metadata_risk_score",
    "text_ai_score",
    "sensationalism_score",
    "crossverify_risk_score",
    "clip_mismatch_risk",
    "has_text",
    "has_c2pa_valid_authentic",
    "has_hard_ai_metadata",
    "has_rag_contradiction",
    "has_out_of_context_dup",
]


class TemperatureScaler:
    """Single-parameter post-hoc logistic temperature scaling calibrator."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(max(0.05, temperature))

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        """Fit optimal temperature minimizing binary cross-entropy (NLL)."""
        clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        logits = logit(clipped)
        targets = np.asarray(y_true, dtype=np.float64)

        def nll(temp: float) -> float:
            scaled = expit(logits / temp)
            scaled = np.clip(scaled, 1e-7, 1.0 - 1e-7)
            return float(-np.mean(targets * np.log(scaled) + (1.0 - targets) * np.log(1.0 - scaled)))

        res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply learned temperature scaling to uncalibrated probabilities."""
        clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        return np.asarray(expit(logit(clipped) / self.temperature), dtype=np.float64)


def extract_fusion_features(
    image_result: ModuleResult,
    ela_result: ModuleResult,
    metadata_result: ModuleResult,
    text_result: ModuleResult | None,
    crossverify_result: ModuleResult,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build the ordered 12-d feature vector from module result dictionaries."""
    text_ev = (text_result or {}).get("evidence", {})
    text_flags = set((text_result or {}).get("flags", []))
    meta_flags = set(metadata_result.get("flags", []))
    cv_flags = set(crossverify_result.get("flags", []))
    cv_ev = crossverify_result.get("evidence", {})

    has_text = 1.0 if (text_result is not None and "NO_TEXT_PROVIDED" not in text_flags) else 0.0
    text_ai_score = float(text_result["score"]) if has_text > 0 else 0.0
    sens_score = float(text_ev.get("sensationalism_score", 0.0)) if has_text > 0 else 0.0
    clip_mismatch = cv_ev.get("clip_mismatch_risk")
    clip_mismatch_val = float(clip_mismatch) if clip_mismatch is not None else 0.25

    feature_dict: dict[str, float] = {
        "image_synth_score": float(image_result.get("score", 0.5)),
        "ela_tamper_score": float(ela_result.get("score", 0.0)),
        "metadata_risk_score": float(metadata_result.get("score", 0.0)),
        "text_ai_score": text_ai_score,
        "sensationalism_score": sens_score,
        "crossverify_risk_score": float(crossverify_result.get("score", 0.25)),
        "clip_mismatch_risk": clip_mismatch_val,
        "has_text": has_text,
        "has_c2pa_valid_authentic": 1.0 if "C2PA_VALID_AUTHENTIC_PROVENANCE" in meta_flags else 0.0,
        "has_hard_ai_metadata": 1.0
        if ("AI_GENERATOR_METADATA_DETECTED" in meta_flags or "C2PA_AI_GENERATED_ASSERTION" in meta_flags)
        else 0.0,
        "has_rag_contradiction": 1.0 if "RAG_CLAIM_CONTRADICTED" in cv_flags else 0.0,
        "has_out_of_context_dup": 1.0
        if ("OUT_OF_CONTEXT_REUSED_IMAGE" in cv_flags or "KNOWN_MISINFO_IMAGE_MATCH" in cv_flags)
        else 0.0,
    }
    vec = np.array([feature_dict[name] for name in FUSION_FEATURE_NAMES], dtype=np.float32)
    return vec, feature_dict


class FusionEngine:
    """Combines all forensic/verification signals into a calibrated 4-way verdict."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize fusion thresholds, signal weights, and optional saved model."""
        self.config = config or load_config()
        f_cfg = self.config.get("fusion", {})
        self.model_path: Path = resolve_path(
            f_cfg.get("model_path", "data/artifacts/fusion_model.joblib")
        )
        self.calibration_method: str = str(f_cfg.get("calibration_method", "isotonic")).lower()
        self.unverifiable_threshold: float = float(
            f_cfg.get("unverifiable_confidence_threshold", 0.55)
        )
        self.synthetic_threshold: float = float(f_cfg.get("synthetic_threshold", 0.55))
        self.manipulated_threshold: float = float(f_cfg.get("manipulated_threshold", 0.50))
        self.conflict_delta_threshold: float = float(
            f_cfg.get("conflict_delta_threshold", 0.55)
        )
        self.base_weights: dict[str, float] = dict(
            f_cfg.get(
                "signal_weights",
                {
                    "image_detector": 0.36,
                    "ela": 0.22,
                    "metadata": 0.14,
                    "text_detector": 0.10,
                    "crossverify": 0.18,
                },
            )
        )

        self.scaler: StandardScaler | None = None
        self.classifier: LogisticRegression | None = None
        self.calibrator: IsotonicRegression | TemperatureScaler | None = None
        self.model_metadata: dict[str, Any] = {}

        if self.model_path.exists():
            self.load_model(self.model_path)

    def fit(
        self,
        X: np.ndarray,
        y_inauthentic: np.ndarray,
        calibration_method: str | None = None,
    ) -> dict[str, Any]:
        """Fit standardized LogisticRegression + post-hoc Isotonic or Temperature calibration.

        Args:
            X: Feature matrix of shape ``(N, 12)`` matching ``FUSION_FEATURE_NAMES``.
            y_inauthentic: Binary labels (``0`` = AUTHENTIC, ``1`` = SYNTHETIC/MANIPULATED).
            calibration_method: ``"isotonic"`` or ``"temperature"``.

        Returns:
            Training metadata dictionary.
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y_inauthentic, dtype=int)
        method = (calibration_method or self.calibration_method).lower()
        seed = int(self.config.get("project", {}).get("random_seed", 42))

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        clf = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )

        # Out-of-fold probability estimates prevent calibration overfitting
        min_class_count = int(min(np.sum(y == 0), np.sum(y == 1)))
        n_folds = min(5, max(2, min_class_count))
        if min_class_count >= 2:
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            oof_probs = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]
        else:
            clf.fit(X_scaled, y)
            oof_probs = clf.predict_proba(X_scaled)[:, 1]

        clf.fit(X_scaled, y)

        if method == "temperature":
            calibrator: IsotonicRegression | TemperatureScaler = TemperatureScaler().fit(oof_probs, y)
        else:
            iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            iso.fit(oof_probs, y)
            calibrator = iso
            method = "isotonic"

        self.scaler = scaler
        self.classifier = clf
        self.calibrator = calibrator
        self.calibration_method = method
        self.model_metadata = {
            "n_samples": int(len(y)),
            "positive_rate": round(float(np.mean(y)), 4),
            "calibration_method": method,
            "feature_names": FUSION_FEATURE_NAMES,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        return self.model_metadata

    def save_model(self, path: str | Path | None = None) -> Path:
        """Persist fitted scaler, logistic fusion classifier, and calibrator."""
        if self.classifier is None or self.scaler is None:
            raise RuntimeError("Cannot save fusion model before fit().")
        target = resolve_path(path) if path else self.model_path
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "classifier": self.classifier,
                "calibrator": self.calibrator,
                "metadata": self.model_metadata,
            },
            target,
        )
        return target

    def load_model(self, path: str | Path | None = None) -> None:
        """Load a fitted fusion pipeline from disk."""
        target = resolve_path(path) if path else self.model_path
        payload = joblib.load(target)
        self.scaler = payload["scaler"]
        self.classifier = payload["classifier"]
        self.calibrator = payload.get("calibrator")
        self.model_metadata = payload.get("metadata", {})
        if self.model_metadata.get("calibration_method"):
            self.calibration_method = str(self.model_metadata["calibration_method"]).lower()

    def _active_normalized_weights(self, has_text: bool) -> dict[str, float]:
        """Compute normalized signal weights, dropping inactive text weights when absent."""
        weights = dict(self.base_weights)
        if not has_text:
            weights["text_detector"] = 0.0
        total = sum(max(0.0, w) for w in weights.values()) or 1.0
        return {k: round(max(0.0, v) / total, 4) for k, v in weights.items()}

    def _predict_inauthentic_probability(
        self,
        feat_vec: np.ndarray,
        feat_dict: dict[str, float],
        p_synthetic: float,
        p_manipulated: float,
        norm_weights: dict[str, float],
    ) -> tuple[float, float, bool]:
        """Return ``(raw_prob, calibrated_prob, used_trained_model)``."""
        if self.classifier is not None and self.scaler is not None:
            X_scaled = self.scaler.transform(feat_vec.reshape(1, -1))
            raw_prob = float(self.classifier.predict_proba(X_scaled)[0, 1])
            if isinstance(self.calibrator, IsotonicRegression):
                cal_prob = float(self.calibrator.predict([raw_prob])[0])
            elif isinstance(self.calibrator, TemperatureScaler):
                cal_prob = float(self.calibrator.transform(np.array([raw_prob]))[0])
            else:
                cal_prob = raw_prob
            return raw_prob, float(np.clip(cal_prob, 0.0, 1.0)), True

        # Bootstrap specialized-channel fusion before Phase 8 supervised fitting:
        # Combine weighted baseline risk with noisy-OR across complementary
        # synthetic (whole-image AI) and manipulated (local/context edit) channels.
        linear_mix = (
            norm_weights["image_detector"] * feat_dict["image_synth_score"]
            + norm_weights["ela"] * feat_dict["ela_tamper_score"]
            + norm_weights["metadata"] * feat_dict["metadata_risk_score"]
            + norm_weights["text_detector"] * max(feat_dict["text_ai_score"], 0.7 * feat_dict["sensationalism_score"])
            + norm_weights["crossverify"] * feat_dict["crossverify_risk_score"]
        )
        noisy_or = 1.0 - (1.0 - p_synthetic) * (1.0 - p_manipulated)
        raw_prob = float(np.clip(0.35 * linear_mix + 0.65 * noisy_or, 0.01, 0.99))

        # Apply C2PA valid digital-capture confidence discount unless hard contradiction
        if feat_dict["has_c2pa_valid_authentic"] > 0 and feat_dict["has_rag_contradiction"] == 0:
            raw_prob = float(max(0.02, raw_prob * 0.55))

        # Mild temperature calibration (T=1.10) in bootstrap mode to avoid overconfidence
        cal_prob = float(TemperatureScaler(temperature=1.10).transform(np.array([raw_prob]))[0])
        return raw_prob, float(np.clip(cal_prob, 0.0, 1.0)), False

    def _compute_specialized_channels(
        self,
        feat_dict: dict[str, float],
        metadata_result: ModuleResult,
        crossverify_result: ModuleResult,
    ) -> tuple[float, float]:
        """Estimate separate ``p_synthetic`` and ``p_manipulated`` channel strengths."""
        meta_flags = set(metadata_result.get("flags", []))
        cv_flags = set(crossverify_result.get("flags", []))

        # Synthetic channel: whole-image AI generation + AI metadata + AI text
        img_s = feat_dict["image_synth_score"]
        ai_meta_boost = 0.85 if feat_dict["has_hard_ai_metadata"] > 0 else 0.0
        text_boost = (
            0.35 * feat_dict["text_ai_score"]
            if (feat_dict["has_text"] > 0 and feat_dict["text_ai_score"] >= 0.70)
            else 0.0
        )
        p_synthetic = float(np.clip(max(img_s, ai_meta_boost, 0.75 * img_s + text_boost), 0.0, 0.99))

        # Manipulation channel: ELA local splicing + editing metadata + context/RAG contradiction
        ela_s = feat_dict["ela_tamper_score"]
        edit_meta_boost = 0.0
        if "C2PA_VALIDATION_FAILED" in meta_flags:
            edit_meta_boost = 0.85
        elif "EDITING_SOFTWARE_DETECTED" in meta_flags or "INCONSISTENT_EXIF_DATES" in meta_flags:
            edit_meta_boost = max(0.65, feat_dict["metadata_risk_score"])

        context_boost = 0.0
        if feat_dict["has_rag_contradiction"] > 0 or feat_dict["has_out_of_context_dup"] > 0:
            context_boost = max(0.75, feat_dict["crossverify_risk_score"])
        elif "IMAGE_CAPTION_MISMATCH" in cv_flags:
            context_boost = max(0.55, feat_dict["crossverify_risk_score"])

        p_manipulated = float(
            np.clip(max(ela_s, edit_meta_boost, context_boost), 0.0, 0.99)
        )
        return p_synthetic, p_manipulated

    def _detect_conflict_or_weakness(
        self,
        feat_dict: dict[str, float],
        p_synthetic: float,
        p_manipulated: float,
        cal_inauth_prob: float,
        metadata_result: ModuleResult,
        crossverify_result: ModuleResult,
    ) -> tuple[bool, bool, float, list[str]]:
        """Detect weak signals or strong inter-module conflicts warranting UNVERIFIABLE."""
        meta_flags = set(metadata_result.get("flags", []))
        cv_flags = set(crossverify_result.get("flags", []))
        reasons: list[str] = []

        # Collect active independent risk readings
        active_scores = [
            feat_dict["image_synth_score"],
            feat_dict["ela_tamper_score"],
            feat_dict["metadata_risk_score"],
        ]
        if feat_dict["has_text"] > 0:
            active_scores.append(feat_dict["text_ai_score"])
            active_scores.append(feat_dict["crossverify_risk_score"])

        spread = float(max(active_scores) - min(active_scores)) if active_scores else 0.0

        # Explicit conflict scenarios:
        # 1) Valid authentic C2PA digital-capture signature directly conflicts with strong AI visual score
        c2pa_vs_clip_conflict = (
            feat_dict["has_c2pa_valid_authentic"] > 0 and feat_dict["image_synth_score"] >= 0.70
        )
        if c2pa_vs_clip_conflict:
            reasons.append("valid_c2pa_conflicts_with_clip_synthetic")

        # 2) Strong visual authenticity (real camera EXIF + low CLIP + low ELA) vs high AI-text score
        #    with no corroborating RAG contradiction or image-caption mismatch
        visual_looks_real = (
            feat_dict["image_synth_score"] < 0.25
            and feat_dict["ela_tamper_score"] < 0.25
            and bool(metadata_result.get("evidence", {}).get("exif_present"))
            and "EDITING_SOFTWARE_DETECTED" not in meta_flags
            and "INCONSISTENT_EXIF_DATES" not in meta_flags
        )
        text_only_conflict = (
            visual_looks_real
            and feat_dict["has_text"] > 0
            and feat_dict["text_ai_score"] >= 0.75
            and feat_dict["has_rag_contradiction"] == 0
            and feat_dict["has_out_of_context_dup"] == 0
            and "IMAGE_CAPTION_MISMATCH" not in cv_flags
        )
        if text_only_conflict:
            reasons.append("authentic_photo_conflicts_with_ai_caption_only")

        # 2b) Authentic camera EXIF (Make/Model present, consistent dates, no editing software)
        #     versus moderately high CLIP synthetic score (without hard AI metadata)
        camera_exif_present = bool(
            metadata_result.get("evidence", {}).get("camera_make")
            or metadata_result.get("evidence", {}).get("camera_model")
        )
        camera_exif_clean = (
            camera_exif_present
            and "EDITING_SOFTWARE_DETECTED" not in meta_flags
            and "INCONSISTENT_EXIF_DATES" not in meta_flags
            and feat_dict["has_hard_ai_metadata"] == 0
        )
        exif_vs_clip_conflict = (
            camera_exif_clean
            and feat_dict["ela_tamper_score"] < 0.45
            and feat_dict["image_synth_score"] >= 0.60
        )
        if exif_vs_clip_conflict:
            reasons.append("camera_exif_conflicts_with_clip_synthetic")

        # 3) Weak/borderline signals without corroborating evidence
        borderline_image = 0.35 <= feat_dict["image_synth_score"] <= 0.65
        no_hard_proof = (
            feat_dict["has_hard_ai_metadata"] == 0
            and feat_dict["has_rag_contradiction"] == 0
            and feat_dict["has_out_of_context_dup"] == 0
            and "C2PA_VALIDATION_FAILED" not in meta_flags
            and "EDITING_SOFTWARE_DETECTED" not in meta_flags
            and feat_dict["ela_tamper_score"] < 0.55
        )
        weak_ambiguous = (
            borderline_image
            and no_hard_proof
            and (feat_dict["has_text"] == 0 or "INSUFFICIENT_EXTERNAL_EVIDENCE" in cv_flags)
        )
        if weak_ambiguous:
            reasons.append("ambiguous_borderline_signals_without_corroboration")

        # Confidence check against configured threshold
        verdict_conf_candidate = max(cal_inauth_prob, 1.0 - cal_inauth_prob)
        low_confidence = verdict_conf_candidate < self.unverifiable_threshold
        if low_confidence:
            reasons.append("calibrated_confidence_below_threshold")

        # True cross-channel tie where neither synthetic nor manipulated dominates cleanly
        synthetic_vs_manip_tie = (
            p_synthetic >= 0.50
            and p_manipulated >= 0.50
            and abs(p_synthetic - p_manipulated) <= 0.06
            and no_hard_proof
        )
        if synthetic_vs_manip_tie:
            reasons.append("synthetic_vs_manipulated_tie")

        has_conflict = c2pa_vs_clip_conflict or text_only_conflict or exif_vs_clip_conflict or synthetic_vs_manip_tie
        is_weak = low_confidence or weak_ambiguous
        return has_conflict, is_weak, round(spread, 4), reasons

    def fuse(
        self,
        image_result: ModuleResult,
        ela_result: ModuleResult,
        metadata_result: ModuleResult,
        text_result: ModuleResult | None = None,
        crossverify_result: ModuleResult | None = None,
    ) -> ModuleResult:
        """Fuse all verification module outputs into a calibrated verdict and confidence.

        Returns standardized ``{score, flags, evidence}`` where ``score`` is the
        calibrated probability of inauthentic content (``[0, 1]``) and ``evidence``
        contains ``verdict``, ``confidence``, ``signal_weights``, and
        ``signal_contributions``.
        """
        t0 = time.perf_counter()

        # Default neutral crossverify block if omitted (e.g., partial pipeline calls)
        cv_res = crossverify_result or make_module_result(
            score=0.25,
            flags=["CROSSVERIFY_NOT_RUN"],
            evidence={"clip_mismatch_risk": 0.25},
        )
        feat_vec, feat_dict = extract_fusion_features(
            image_result=image_result,
            ela_result=ela_result,
            metadata_result=metadata_result,
            text_result=text_result,
            crossverify_result=cv_res,
        )

        has_text = feat_dict["has_text"] > 0
        norm_weights = self._active_normalized_weights(has_text=has_text)
        p_synthetic, p_manipulated = self._compute_specialized_channels(
            feat_dict, metadata_result, cv_res
        )
        raw_prob, cal_prob, used_trained = self._predict_inauthentic_probability(
            feat_vec=feat_vec,
            feat_dict=feat_dict,
            p_synthetic=p_synthetic,
            p_manipulated=p_manipulated,
            norm_weights=norm_weights,
        )

        has_conflict, is_weak, spread, uv_reasons = self._detect_conflict_or_weakness(
            feat_dict=feat_dict,
            p_synthetic=p_synthetic,
            p_manipulated=p_manipulated,
            cal_inauth_prob=cal_prob,
            metadata_result=metadata_result,
            crossverify_result=cv_res,
        )

        flags: list[str] = []
        if has_conflict:
            flags.append("CONFLICTING_SIGNALS")
        if is_weak:
            flags.append("WEAK_OR_INSUFFICIENT_SIGNALS")

        # Determine final 4-way verdict and calibrated verdict confidence
        has_hard_override = (
            feat_dict["has_hard_ai_metadata"] > 0
            or feat_dict["has_rag_contradiction"] > 0
            or feat_dict["has_out_of_context_dup"] > 0
            or "C2PA_VALIDATION_FAILED" in set(metadata_result.get("flags", []))
        )
        is_inauthentic = (
            cal_prob >= 0.50
            or has_hard_override
            or p_synthetic >= self.synthetic_threshold
            or p_manipulated >= self.manipulated_threshold
        )

        if has_conflict or is_weak:
            verdict = "UNVERIFIABLE"
            confidence = float(min(self.unverifiable_threshold - 0.01, max(0.25, 1.0 - spread * 0.5)))
            flags.append("VERDICT_UNVERIFIABLE")
        elif is_inauthentic:
            # Distinguish SYNTHETIC vs MANIPULATED
            if p_synthetic >= self.synthetic_threshold and p_synthetic >= p_manipulated:
                verdict = "SYNTHETIC"
                confidence = float(max(cal_prob, p_synthetic * 0.92))
                flags.append("VERDICT_SYNTHETIC")
            elif p_manipulated >= self.manipulated_threshold:
                verdict = "MANIPULATED"
                confidence = float(max(cal_prob, p_manipulated * 0.92))
                flags.append("VERDICT_MANIPULATED")
            else:
                verdict = "SYNTHETIC" if p_synthetic >= p_manipulated else "MANIPULATED"
                confidence = float(cal_prob)
                flags.append(f"VERDICT_{verdict}")
        else:
            verdict = "AUTHENTIC"
            confidence = float(1.0 - cal_prob)
            flags.append("VERDICT_AUTHENTIC")

        confidence = float(np.clip(confidence, 0.0, 0.99))

        # Per-signal breakdown (scores, weights, weighted contributions) for explain.py & UI
        signal_scores = {
            "image_detector": round(feat_dict["image_synth_score"], 4),
            "ela": round(feat_dict["ela_tamper_score"], 4),
            "metadata": round(feat_dict["metadata_risk_score"], 4),
            "text_detector": round(feat_dict["text_ai_score"], 4),
            "crossverify": round(feat_dict["crossverify_risk_score"], 4),
        }
        signal_contributions = {
            k: round(signal_scores[k] * norm_weights[k], 4) for k in signal_scores
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return make_module_result(
            score=cal_prob,
            flags=flags,
            evidence={
                "verdict": verdict,
                "confidence": round(confidence, 4),
                "calibrated_inauthentic_probability": round(cal_prob, 6),
                "raw_inauthentic_probability": round(raw_prob, 6),
                "channel_scores": {
                    "synthetic": round(p_synthetic, 4),
                    "manipulated": round(p_manipulated, 4),
                    "authentic": round(1.0 - cal_prob, 4),
                },
                "signal_scores": signal_scores,
                "signal_weights": norm_weights,
                "signal_contributions": signal_contributions,
                "signal_spread": spread,
                "unverifiable_reasons": uv_reasons,
                "calibration_method": self.calibration_method if used_trained else "bootstrap_temperature",
                "used_trained_fusion_model": used_trained,
                "feature_vector": {k: round(v, 4) for k, v in feat_dict.items()},
                "analysis_time_ms": elapsed_ms,
            },
        )


_FUSION_CACHE: dict[str, FusionEngine] = {}


def get_fusion_engine(config: dict[str, Any] | None = None) -> FusionEngine:
    """Return a cached ``FusionEngine`` instance keyed by model artifact path."""
    cfg = config or load_config()
    f_cfg = cfg.get("fusion", {})
    key = f"{f_cfg.get('model_path', '')}:{f_cfg.get('calibration_method', 'isotonic')}"
    if key not in _FUSION_CACHE:
        _FUSION_CACHE[key] = FusionEngine(cfg)
    return _FUSION_CACHE[key]


def fuse_signals(
    image_result: ModuleResult,
    ela_result: ModuleResult,
    metadata_result: ModuleResult,
    text_result: ModuleResult | None = None,
    crossverify_result: ModuleResult | None = None,
    config: dict[str, Any] | None = None,
) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` from fused signals."""
    return get_fusion_engine(config).fuse(
        image_result=image_result,
        ela_result=ela_result,
        metadata_result=metadata_result,
        text_result=text_result,
        crossverify_result=crossverify_result,
    )
