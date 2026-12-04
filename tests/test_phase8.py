"""Unit tests for Phase 8 evaluation transforms and plotting utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from eval.eval_full import (
    _apply_jpeg_compression,
    _apply_resize_cycle,
    _apply_screenshot_sim,
    _save_ablation_plot,
    _save_calibration_comparison_plot,
    _save_robustness_plot,
)


class Phase8Tests(unittest.TestCase):
    """Verify Phase 8 robustness transforms and report plot builders."""

    def test_robustness_image_transforms(self) -> None:
        img = Image.new("RGB", (64, 64), color=(120, 160, 200))

        jpg = _apply_jpeg_compression(img, 35)
        self.assertEqual(jpg.size, (64, 64))
        self.assertEqual(jpg.mode, "RGB")

        res = _apply_resize_cycle(img, 0.5)
        self.assertEqual(res.size, (64, 64))

        scr = _apply_screenshot_sim(img)
        self.assertEqual(scr.size, (288, 288))
        self.assertEqual(scr.mode, "RGB")

    def test_phase8_plot_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            rob_p = _save_robustness_plot(
                {
                    "Clean": {"accuracy": 0.93, "roc_auc": 0.98},
                    "JPEG Q=50": {"accuracy": 0.88, "roc_auc": 0.95},
                },
                tmp / "rob.png",
            )
            self.assertTrue(rob_p.exists())

            abl_p = _save_ablation_plot(
                {
                    "Full Multimodal": {"f1": 0.82, "roc_auc": 0.88},
                    "CLIP Only": {"f1": 0.65, "roc_auc": 0.70},
                },
                tmp / "abl.png",
            )
            self.assertTrue(abl_p.exists())

            y = np.array([0] * 30 + [1] * 30)
            raw_p = np.concatenate([np.full(30, 0.15), np.full(30, 0.85)])
            cal_p = np.concatenate([np.full(30, 0.08), np.full(30, 0.92)])
            cal_path = _save_calibration_comparison_plot(y, raw_p, cal_p, tmp / "cal.png")
            self.assertTrue(cal_path.exists())


if __name__ == "__main__":
    unittest.main()
