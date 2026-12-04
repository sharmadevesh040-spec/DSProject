"""CLIP-based real-vs-AI image detector following the UniversalFakeDetect approach.

Uses frozen OpenAI CLIP visual embeddings (ViT-B/32 on CPU, configurable to
ViT-L/14 on GPU) paired with a linear/logistic regression classifier.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from modules.config import load_config, resolve_device, resolve_path
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

ImageInput = str | Path | Image.Image


class CLIPImageDetector:
    """UniversalFakeDetect-style frozen CLIP feature extractor + logistic probe."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize CLIP backbone and optionally load a saved linear classifier.

        Args:
            config: Parsed ``config.yaml`` dictionary. Loaded automatically if omitted.
        """
        self.config = config or load_config()
        img_cfg = self.config.get("image_detector", {})
        runtime_cfg = self.config.get("runtime", {})

        self.model_name: str = img_cfg.get("model_name", "ViT-B-32")
        self.pretrained: str = img_cfg.get("pretrained", "openai")
        self.device: str = resolve_device(runtime_cfg.get("device", "cpu"))
        self.batch_size: int = int(img_cfg.get("batch_size", 32))
        self.logistic_c: float = float(img_cfg.get("logistic_c", 1.0))
        self.max_iter: int = int(img_cfg.get("max_iter", 1000))
        self.thresholds: dict[str, float] = img_cfg.get(
            "thresholds",
            {
                "synthetic_high": 0.75,
                "synthetic_suspicious": 0.50,
                "uncertain_margin": 0.15,
            },
        )
        self.classifier_path: Path = resolve_path(
            img_cfg.get("classifier_path", "data/artifacts/clip_image_clf.joblib")
        )

        self._model: torch.nn.Module | None = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self.classifier: LogisticRegression | None = None
        self.classifier_metadata: dict[str, Any] = {}

        if self.classifier_path.exists():
            self.load_classifier(self.classifier_path)

    def _ensure_clip_loaded(self) -> None:
        """Lazy-load the frozen CLIP backbone, image preprocessor, and tokenizer."""
        if self._model is not None:
            return
        logger.info(
            "Loading CLIP backbone %s (%s) on %s",
            self.model_name,
            self.pretrained,
            self.device,
        )
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    @staticmethod
    def _to_pil(image: ImageInput) -> Image.Image:
        """Convert a path or PIL image into an RGB ``PIL.Image.Image``."""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as img:
            return img.convert("RGB")

    def extract_features(
        self,
        images: Iterable[ImageInput],
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Extract L2-normalized CLIP visual features for a sequence of images.

        Args:
            images: Iterable of file paths or ``PIL.Image.Image`` objects.
            batch_size: Optional override for inference batch size.

        Returns:
            Float32 numpy array of shape ``(N, D)`` with unit-norm rows.
        """
        self._ensure_clip_loaded()
        assert self._model is not None and self._preprocess is not None

        bs = batch_size or self.batch_size
        image_list = list(images)
        if not image_list:
            return np.empty((0, 0), dtype=np.float32)

        all_features: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(image_list), bs):
                chunk = image_list[start : start + bs]
                tensors = torch.stack([self._preprocess(self._to_pil(img)) for img in chunk])
                tensors = tensors.to(self.device)
                feats = self._model.encode_image(tensors)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                all_features.append(feats.cpu().numpy().astype(np.float32))

        return np.vstack(all_features)

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Extract L2-normalized CLIP text embeddings for reuse in cross-verification.

        Args:
            texts: List of text captions or queries.

        Returns:
            Float32 numpy array of shape ``(N, D)`` with unit-norm rows.
        """
        self._ensure_clip_loaded()
        assert self._model is not None and self._tokenizer is not None

        with torch.no_grad():
            tokens = self._tokenizer(texts).to(self.device)
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.cpu().numpy().astype(np.float32)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        dataset_name: str = "CIFAKE",
    ) -> LogisticRegression:
        """Fit a L2-regularized logistic regression classifier on CLIP embeddings.

        Args:
            features: Array of shape ``(N, D)`` containing L2-normalized features.
            labels: Binary array of shape ``(N,)`` where ``1`` = synthetic, ``0`` = real.
            dataset_name: Dataset identifier stored in saved classifier metadata.

        Returns:
            Fitted ``LogisticRegression`` estimator.
        """
        clf = LogisticRegression(
            C=self.logistic_c,
            max_iter=self.max_iter,
            random_state=int(self.config.get("project", {}).get("random_seed", 42)),
            solver="lbfgs",
        )
        clf.fit(features, labels)
        self.classifier = clf
        self.classifier_metadata = {
            "model_name": self.model_name,
            "pretrained": self.pretrained,
            "feature_dim": int(features.shape[1]),
            "train_samples": int(features.shape[0]),
            "dataset": dataset_name,
            "logistic_c": self.logistic_c,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        return clf

    def save_classifier(self, path: str | Path | None = None) -> Path:
        """Persist the fitted logistic probe and metadata to disk using joblib."""
        if self.classifier is None:
            raise RuntimeError("Cannot save classifier before calling fit().")
        target = resolve_path(path) if path else self.classifier_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "classifier": self.classifier,
            "metadata": self.classifier_metadata,
        }
        joblib.dump(payload, target)
        return target

    def load_classifier(self, path: str | Path | None = None) -> None:
        """Load a previously fitted logistic probe from disk."""
        target = resolve_path(path) if path else self.classifier_path
        payload = joblib.load(target)
        self.classifier = payload["classifier"]
        self.classifier_metadata = payload.get("metadata", {})

        trained_backbone = self.classifier_metadata.get("model_name")
        if trained_backbone and trained_backbone != self.model_name:
            logger.warning(
                "Classifier was trained with %s, but config specifies %s.",
                trained_backbone,
                self.model_name,
            )

    def predict_from_features(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict synthetic probabilities and raw decision margins from precomputed features.

        Args:
            features: Feature matrix of shape ``(N, D)``.

        Returns:
            Tuple ``(probabilities, margins)`` each of shape ``(N,)``.
        """
        if self.classifier is None:
            raise RuntimeError(
                f"No trained classifier loaded (expected at {self.classifier_path}). "
                "Train the baseline first with eval/eval_cifake.py."
            )
        probs = self.classifier.predict_proba(features)[:, 1]
        margins = self.classifier.decision_function(features)
        return probs, margins

    def analyze(self, image: ImageInput) -> ModuleResult:
        """Run end-to-end CLIP real-vs-AI detection on a single image.

        Args:
            image: Path to an image file or a ``PIL.Image.Image``.

        Returns:
            Standardized ``{score, flags, evidence}`` dictionary where ``score``
            is the estimated probability that the image is AI-generated (``[0, 1]``).
        """
        t0 = time.perf_counter()

        if self.classifier is None:
            return make_module_result(
                score=0.5,
                flags=["CLASSIFIER_NOT_TRAINED"],
                evidence={
                    "backbone": f"{self.model_name} ({self.pretrained})",
                    "device": self.device,
                    "classifier_loaded": False,
                    "expected_classifier_path": str(self.classifier_path),
                    "inference_time_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
            )

        feats = self.extract_features([image], batch_size=1)
        probs, margins = self.predict_from_features(feats)
        prob_synth = float(probs[0])
        margin = float(margins[0])
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        high_th = float(self.thresholds.get("synthetic_high", 0.75))
        susp_th = float(self.thresholds.get("synthetic_suspicious", 0.50))
        margin_th = float(self.thresholds.get("uncertain_margin", 0.15))

        flags: list[str] = []
        if prob_synth >= high_th:
            flags.append("HIGH_SYNTHETIC_PROBABILITY")
        elif prob_synth >= susp_th:
            flags.append("SUSPICIOUS_SYNTHETIC_FEATURES")
        else:
            flags.append("LOW_SYNTHETIC_PROBABILITY")

        if abs(prob_synth - 0.5) <= margin_th:
            flags.append("BORDERLINE_IMAGE_SIGNAL")

        return make_module_result(
            score=prob_synth,
            flags=flags,
            evidence={
                "backbone": f"{self.model_name} ({self.pretrained})",
                "device": self.device,
                "classifier_loaded": True,
                "predicted_class": "synthetic" if prob_synth >= susp_th else "authentic",
                "synthetic_probability": round(prob_synth, 6),
                "authentic_probability": round(1.0 - prob_synth, 6),
                "raw_decision_margin": round(margin, 6),
                "feature_dim": int(feats.shape[1]),
                "classifier_metadata": self.classifier_metadata,
                "inference_time_ms": elapsed_ms,
            },
        )


_DETECTOR_CACHE: dict[str, CLIPImageDetector] = {}


def get_image_detector(config: dict[str, Any] | None = None) -> CLIPImageDetector:
    """Return a cached ``CLIPImageDetector`` instance keyed by model/device config."""
    cfg = config or load_config()
    img_cfg = cfg.get("image_detector", {})
    runtime_cfg = cfg.get("runtime", {})
    key = (
        f"{img_cfg.get('model_name', 'ViT-B-32')}:"
        f"{img_cfg.get('pretrained', 'openai')}:"
        f"{resolve_device(runtime_cfg.get('device', 'cpu'))}:"
        f"{img_cfg.get('classifier_path', '')}"
    )
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = CLIPImageDetector(cfg)
    return _DETECTOR_CACHE[key]


def detect_image(image: ImageInput, config: dict[str, Any] | None = None) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for a single image."""
    return get_image_detector(config).analyze(image)
