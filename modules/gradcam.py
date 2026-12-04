"""Grad-CAM visual saliency heatmap overlay module using ``pytorch-grad-cam``.

Targets the final Vision Transformer block normalization layer of the cached
CLIP backbone paired with the trained logistic probe (UniversalFakeDetect) to
highlight image regions driving the synthetic/authentic classification.
Returns ``{score, flags, evidence}``.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from modules.config import load_config
from modules.image_detector import CLIPImageDetector, get_image_detector
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

ImageInput = str | Path | Image.Image


class _CLIPProbeGradWrapper(nn.Module):
    """Differentiable wrapper combining frozen CLIP visual encoder + linear probe."""

    def __init__(
        self,
        clip_model: nn.Module,
        coef: np.ndarray | None = None,
        intercept: float = 0.0,
    ) -> None:
        super().__init__()
        self.clip_model = clip_model
        if coef is not None:
            w = torch.tensor(coef, dtype=torch.float32).reshape(-1, 1)
            b = torch.tensor([float(intercept)], dtype=torch.float32)
            self.register_buffer("probe_weight", w)
            self.register_buffer("probe_bias", b)
            self.has_probe = True
        else:
            self.has_probe = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.clip_model.encode_image(x)
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        if self.has_probe:
            logit = feats @ self.probe_weight + self.probe_bias  # (B, 1)
            return torch.cat([-logit, logit], dim=-1)  # [authentic, synthetic]
        # Fallback if classifier isn't loaded: maximize L2 feature projection energy
        energy = (feats ** 2).sum(dim=-1, keepdim=True)
        return torch.cat([-energy, energy], dim=-1)


def _vit_reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape CLIP ViT token tensor ``(B, 1+H*W, C)`` into ``(B, C, H, W)``."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D ViT tensor, got shape {tuple(tensor.shape)}")
    b, n, c = tensor.shape
    spatial_tokens = n - 1
    side = int(round(math.sqrt(spatial_tokens)))
    if side * side != spatial_tokens:
        # Handle (L, B, C) fallback if a ViT variant is sequence-first
        b, n, c = tensor.shape[1], tensor.shape[0], tensor.shape[2]
        spatial_tokens = n - 1
        side = int(round(math.sqrt(spatial_tokens)))
        tensor = tensor.permute(1, 0, 2)
    return tensor[:, 1:, :].reshape(b, side, side, c).permute(0, 3, 1, 2)


class GradCAMAnalyzer:
    """Compute ViT Grad-CAM saliency overlays for CLIP authenticity predictions."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        image_detector: CLIPImageDetector | None = None,
    ) -> None:
        self.config = config or load_config()
        self.detector = image_detector or get_image_detector(self.config)

    @staticmethod
    def _to_pil(image: ImageInput) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as img:
            return img.convert("RGB")

    def compute_heatmap_and_overlay(
        self,
        image: ImageInput,
        target_class: int = 1,
        save_overlay_path: str | Path | None = None,
    ) -> tuple[Image.Image, np.ndarray, ModuleResult]:
        """Generate a Grad-CAM heatmap overlay and standardized ``{score, flags, evidence}``.

        Args:
            image: Input image path or ``PIL.Image.Image``.
            target_class: ``1`` explains synthetic probability, ``0`` explains authentic.
            save_overlay_path: Optional path to save the rendered PNG overlay.

        Returns:
            Tuple ``(overlay_pil, cam_resized_float_2d, module_result)``.
        """
        t0 = time.perf_counter()
        self.detector._ensure_clip_loaded()
        assert self.detector._model is not None and self.detector._preprocess is not None

        pil_img = self._to_pil(image)
        orig_w, orig_h = pil_img.size

        clf = self.detector.classifier
        has_probe = clf is not None
        coef = clf.coef_[0] if has_probe else None
        intercept = float(clf.intercept_[0]) if has_probe else 0.0

        wrapper = _CLIPProbeGradWrapper(
            clip_model=self.detector._model,
            coef=coef,
            intercept=intercept,
        ).to(self.detector.device)
        wrapper.eval()

        # Target last ViT block LayerNorm before attention
        target_layer = self.detector._model.visual.transformer.resblocks[-1].ln_1
        target_layer_name = "visual.transformer.resblocks[-1].ln_1"

        prev_grad_flags = [p.requires_grad for p in target_layer.parameters()]
        for p in target_layer.parameters():
            p.requires_grad_(True)

        input_tensor = (
            self.detector._preprocess(pil_img)
            .unsqueeze(0)
            .to(self.detector.device)
            .requires_grad_(True)
        )

        cam_obj: GradCAM | None = None
        try:
            cam_obj = GradCAM(
                model=wrapper,
                target_layers=[target_layer],
                reshape_transform=_vit_reshape_transform,
            )
            grayscale_cam = cam_obj(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(target_class)],
            )[0]
        finally:
            if cam_obj is not None and hasattr(cam_obj, "activations_and_gradients"):
                try:
                    cam_obj.activations_and_gradients.release()
                except Exception:
                    pass
            for p, prev in zip(target_layer.parameters(), prev_grad_flags):
                p.requires_grad_(prev)

        # Resize 224x224 normalized CAM back to original image dimensions
        cam_uint8 = np.clip(grayscale_cam * 255.0, 0, 255).astype(np.uint8)
        cam_pil = Image.fromarray(cam_uint8, mode="L").resize(
            (orig_w, orig_h), resample=Image.Resampling.BILINEAR
        )
        cam_resized = np.asarray(cam_pil, dtype=np.float32) / 255.0

        rgb_float = np.asarray(pil_img, dtype=np.float32) / 255.0
        overlay_np = show_cam_on_image(rgb_float, cam_resized, use_rgb=True)
        overlay_pil = Image.fromarray(overlay_np, mode="RGB")

        saved_path_str: str | None = None
        if save_overlay_path is not None:
            out_p = Path(save_overlay_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            overlay_pil.save(out_p, format="PNG")
            saved_path_str = str(out_p)

        # Saliency localization metrics
        peak_val = float(np.max(cam_resized)) if cam_resized.size else 0.0
        mean_val = float(np.mean(cam_resized)) if cam_resized.size else 0.0
        high_mask = cam_resized >= 0.60
        high_area_ratio = float(np.mean(high_mask)) if cam_resized.size else 0.0

        # Bounding box of high-salience region (normalized [x1, y1, x2, y2])
        if np.any(high_mask):
            ys, xs = np.where(high_mask)
            bbox_norm = [
                round(float(xs.min() / orig_w), 4),
                round(float(ys.min() / orig_h), 4),
                round(float((xs.max() + 1) / orig_w), 4),
                round(float((ys.max() + 1) / orig_h), 4),
            ]
        else:
            bbox_norm = [0.0, 0.0, 1.0, 1.0]

        # Concentration score: sharp localized focus scores higher than uniform blur
        concentration = float(
            np.clip(
                0.55 * (1.0 - min(1.0, high_area_ratio / 0.65)) + 0.45 * max(0.0, peak_val - mean_val),
                0.0,
                1.0,
            )
        )

        flags: list[str] = []
        if not has_probe:
            flags.append("GRADCAM_FALLBACK_NO_CLASSIFIER")
        if 0.01 <= high_area_ratio <= 0.40 and (peak_val - mean_val) >= 0.35:
            flags.append("GRADCAM_CONCENTRATED_SUSPICIOUS_REGION")
        else:
            flags.append("GRADCAM_DIFFUSE_ACTIVATION")

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        result = make_module_result(
            score=concentration,
            flags=flags,
            evidence={
                "target_class": "synthetic" if target_class == 1 else "authentic",
                "target_layer": target_layer_name,
                "used_trained_probe": has_probe,
                "image_size": [orig_w, orig_h],
                "peak_activation": round(peak_val, 4),
                "mean_activation": round(mean_val, 4),
                "high_salience_area_ratio": round(high_area_ratio, 4),
                "hot_region_bbox_norm": bbox_norm,
                "overlay_path": saved_path_str,
                "analysis_time_ms": elapsed_ms,
            },
        )
        return overlay_pil, cam_resized, result

    def analyze(
        self,
        image: ImageInput,
        target_class: int = 1,
        save_overlay_path: str | Path | None = None,
    ) -> ModuleResult:
        """Run Grad-CAM and return only the standardized ``{score, flags, evidence}`` dict."""
        _, _, result = self.compute_heatmap_and_overlay(
            image=image,
            target_class=target_class,
            save_overlay_path=save_overlay_path,
        )
        return result


def generate_gradcam(
    image: ImageInput,
    target_class: int = 1,
    save_overlay_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for Grad-CAM."""
    return GradCAMAnalyzer(config).analyze(
        image=image,
        target_class=target_class,
        save_overlay_path=save_overlay_path,
    )
