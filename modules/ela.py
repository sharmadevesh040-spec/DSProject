"""Error Level Analysis (ELA) module implemented with Pillow.

Re-compresses an image at a reference JPEG quality, computes pixel-level
compression residuals, and evaluates spatial error heterogeneity across grid
blocks to flag localized splicing or post-capture manipulation.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageEnhance

from modules.config import load_config
from modules.schema import ModuleResult, make_module_result

ImageInput = str | Path | Image.Image


class ELAAnalyzer:
    """Pillow-based Error Level Analysis (ELA) tamper detector."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize ELA parameters from ``config.yaml``.

        Args:
            config: Parsed configuration dictionary. Loaded automatically if omitted.
        """
        self.config = config or load_config()
        ela_cfg = self.config.get("ela", {})
        self.jpeg_quality: int = int(ela_cfg.get("jpeg_quality", 90))
        self.scale_factor: int = int(ela_cfg.get("scale_factor", 15))
        self.grid_size: int = int(ela_cfg.get("grid_size", 8))
        self.thresholds: dict[str, float] = ela_cfg.get(
            "thresholds",
            {"suspicious": 0.50, "high_tamper": 0.75},
        )

    @staticmethod
    def _load_rgb_with_format(image: ImageInput) -> tuple[Image.Image, str]:
        """Load image as RGB while preserving original detected file format."""
        if isinstance(image, Image.Image):
            fmt = (image.format or "UNKNOWN").upper()
            return image.convert("RGB"), fmt
        with Image.open(image) as img:
            fmt = (img.format or Path(image).suffix.lstrip(".") or "UNKNOWN").upper()
            return img.convert("RGB"), fmt

    def compute_ela_difference(
        self,
        image: ImageInput,
        jpeg_quality: int | None = None,
        scale_factor: int | None = None,
    ) -> tuple[Image.Image, np.ndarray, str]:
        """Compute raw ELA residual array and amplified visual ELA image.

        Args:
            image: Input image path or ``PIL.Image.Image``.
            jpeg_quality: JPEG recompression quality (1-100).
            scale_factor: Multiplier for amplifying visual ELA differences.

        Returns:
            Tuple ``(ela_visual_pil, raw_diff_rgb_array, original_format)``.
        """
        quality = jpeg_quality or self.jpeg_quality
        scale = scale_factor or self.scale_factor
        rgb_img, orig_fmt = self._load_rgb_with_format(image)

        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as resaved:
            resaved_rgb = resaved.convert("RGB")

        diff_img = ImageChops.difference(rgb_img, resaved_rgb)
        raw_diff = np.asarray(diff_img, dtype=np.float32)

        # Build human-inspectable amplified ELA visualization
        extrema = diff_img.getextrema()
        max_diff = max(hi for _, hi in extrema) if extrema else 1
        adaptive_scale = min(float(scale), 255.0 / max(max_diff, 1)) if max_diff > 0 else 1.0
        ela_visual = ImageEnhance.Brightness(diff_img).enhance(max(1.0, adaptive_scale))
        return ela_visual, raw_diff, orig_fmt

    def generate_ela_image(
        self,
        image: ImageInput,
        jpeg_quality: int | None = None,
        scale_factor: int | None = None,
    ) -> Image.Image:
        """Return an amplified RGB ELA image suitable for UI display."""
        ela_visual, _, _ = self.compute_ela_difference(
            image,
            jpeg_quality=jpeg_quality,
            scale_factor=scale_factor,
        )
        return ela_visual

    def analyze(self, image: ImageInput) -> ModuleResult:
        """Analyze an image with ELA and return ``{score, flags, evidence}``.

        The edited-region score emphasizes *localized* compression anomalies
        (grid block outliers and tail-to-median contrast) rather than uniform
        high-frequency texture alone.
        """
        t0 = time.perf_counter()
        _, raw_diff, orig_fmt = self.compute_ela_difference(image)

        # Per-pixel error magnitude (mean across RGB channels)
        pixel_err = raw_diff.mean(axis=2)
        h, w = pixel_err.shape

        global_mean = float(np.mean(pixel_err))
        global_std = float(np.std(pixel_err))
        median_err = float(np.median(pixel_err))
        p95_err = float(np.percentile(pixel_err, 95))
        p99_err = float(np.percentile(pixel_err, 99))
        max_err = float(np.max(pixel_err))

        # Partition into a spatial grid to detect localized edited patches
        g = max(2, min(self.grid_size, h, w))
        ys = np.linspace(0, h, g + 1, dtype=int)
        xs = np.linspace(0, w, g + 1, dtype=int)

        blocks: list[dict[str, Any]] = []
        block_means = np.zeros((g, g), dtype=np.float32)
        for r in range(g):
            for c in range(g):
                patch = pixel_err[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
                b_mean = float(np.mean(patch)) if patch.size else 0.0
                block_means[r, c] = b_mean
                blocks.append(
                    {
                        "row": r,
                        "col": c,
                        "bbox_norm": [
                            round(float(xs[c] / w), 4),
                            round(float(ys[r] / h), 4),
                            round(float(xs[c + 1] / w), 4),
                            round(float(ys[r + 1] / h), 4),
                        ],
                        "mean_error": round(b_mean, 4),
                    }
                )

        flat_blocks = block_means.ravel()
        block_median = float(np.median(flat_blocks))
        block_mad = float(np.median(np.abs(flat_blocks - block_median)))
        robust_scale = max(1.4826 * block_mad, 0.35)
        z_scores = (flat_blocks - block_median) / robust_scale

        # Anomalous blocks: significant relative jump AND non-trivial absolute excess
        anomalous_mask = (z_scores > 3.0) & ((flat_blocks - block_median) > 1.25)
        anomalous_count = int(np.sum(anomalous_mask))
        anomalous_ratio = float(anomalous_count / max(len(flat_blocks), 1))
        max_block_z = float(np.max(z_scores)) if z_scores.size else 0.0
        max_block_delta = float(np.max(flat_blocks) - block_median) if flat_blocks.size else 0.0

        # Localized anomaly score components in [0, 1]
        # 1) Peak block z-score (saturates around z=8)
        z_component = float(np.clip((max_block_z - 1.5) / 6.5, 0.0, 1.0))
        # 2) Tail contrast (p99 vs median, dampened for tiny uniform images)
        tail_delta = max(0.0, p99_err - median_err)
        tail_component = float(np.clip((tail_delta - 1.5) / 14.0, 0.0, 1.0))
        # 3) Localized fraction: splicing affects some blocks (0.02..0.35), not 100% uniformly
        if anomalous_ratio == 0.0:
            region_component = 0.0
        elif anomalous_ratio <= 0.45:
            region_component = float(np.clip(anomalous_ratio / 0.20, 0.0, 1.0))
        else:
            # Very widespread variance is often natural scene texture rather than a localized splice
            region_component = float(np.clip(1.0 - (anomalous_ratio - 0.45), 0.25, 1.0))

        # Absolute noise floor gate so near-zero solid images stay near 0
        intensity_gate = float(np.clip(max_block_delta / 3.0, 0.0, 1.0))
        raw_score = intensity_gate * (
            0.45 * z_component + 0.35 * tail_component + 0.20 * region_component
        )

        # Mild dampening if input is lossless PNG/BMP/UNKNOWN where initial JPEG compression hasn't occurred
        is_non_jpeg = orig_fmt not in {"JPEG", "JPG"}
        if is_non_jpeg:
            raw_score *= 0.85

        score = float(np.clip(raw_score, 0.0, 1.0))

        susp_th = float(self.thresholds.get("suspicious", 0.50))
        high_th = float(self.thresholds.get("high_tamper", 0.75))

        flags: list[str] = []
        if score >= high_th:
            flags.append("HIGH_ELA_TAMPER_SIGNAL")
        elif score >= susp_th:
            flags.append("LOCALIZED_ELA_ANOMALY")
        else:
            flags.append("LOW_ELA_ANOMALY")

        if anomalous_count > 0:
            flags.append("ANOMALOUS_ERROR_PATCHES_DETECTED")
        if is_non_jpeg:
            flags.append("NON_JPEG_INPUT_LOWER_ELA_CONFIDENCE")

        # Top 3 hottest spatial blocks for downstream UI/explanation
        for idx, b in enumerate(blocks):
            b["z_score"] = round(float(z_scores[idx]), 4)
        hot_regions = sorted(blocks, key=lambda b: b["mean_error"], reverse=True)[:3]

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return make_module_result(
            score=score,
            flags=flags,
            evidence={
                "input_format": orig_fmt,
                "image_size": [w, h],
                "jpeg_quality_used": self.jpeg_quality,
                "scale_factor": self.scale_factor,
                "global_mean_error": round(global_mean, 4),
                "global_std_error": round(global_std, 4),
                "median_error": round(median_err, 4),
                "p95_error": round(p95_err, 4),
                "p99_error": round(p99_err, 4),
                "max_error": round(max_err, 4),
                "grid_size": g,
                "anomalous_block_count": anomalous_count,
                "anomalous_block_ratio": round(anomalous_ratio, 4),
                "max_block_zscore": round(max_block_z, 4),
                "max_block_delta": round(max_block_delta, 4),
                "hot_regions": hot_regions,
                "analysis_time_ms": elapsed_ms,
            },
        )


def analyze_ela(image: ImageInput, config: dict[str, Any] | None = None) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for ELA."""
    return ELAAnalyzer(config).analyze(image)
