"""Unit and forensic behavior tests for Phase 2 (ELA + MetadataAnalyzer)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

from modules.ela import ELAAnalyzer, analyze_ela
from modules.metadata import MetadataAnalyzer, analyze_metadata


class Phase2Tests(unittest.TestCase):
    """Verify ELA tamper sensitivity and EXIF/C2PA rule-based flagging."""

    def test_ela_clean_vs_spliced_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rng = np.random.default_rng(7)

            # Build a smooth natural-like background saved at JPEG Q=65
            y_grid, x_grid = np.mgrid[0:256, 0:256]
            base_arr = np.stack(
                [
                    (80 + 0.4 * x_grid).clip(0, 255),
                    (100 + 0.3 * y_grid).clip(0, 255),
                    np.full((256, 256), 120.0),
                ],
                axis=-1,
            ).astype(np.uint8)
            clean_path = tmp / "clean.jpg"
            Image.fromarray(base_arr, mode="RGB").save(clean_path, format="JPEG", quality=65)

            # Re-open clean Q=65 image and splice an uncompressed high-frequency patch, save at Q=96
            with Image.open(clean_path) as base_img:
                spliced_arr = np.array(base_img.convert("RGB"), dtype=np.uint8)
            patch = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            spliced_arr[32:96, 32:96] = patch
            spliced_path = tmp / "spliced.jpg"
            Image.fromarray(spliced_arr, mode="RGB").save(spliced_path, format="JPEG", quality=96)

            clean_res = analyze_ela(clean_path)
            spliced_res = analyze_ela(spliced_path)

            self.assertEqual(set(clean_res.keys()), {"score", "flags", "evidence"})
            self.assertEqual(set(spliced_res.keys()), {"score", "flags", "evidence"})
            self.assertGreater(spliced_res["score"], clean_res["score"] + 0.25)
            self.assertGreaterEqual(spliced_res["score"], 0.45)
            self.assertIn("ANOMALOUS_ERROR_PATCHES_DETECTED", spliced_res["flags"])

            # Visual ELA map helper matches image size
            ela_vis = ELAAnalyzer().generate_ela_image(spliced_path)
            self.assertEqual(ela_vis.size, (256, 256))
            self.assertEqual(ela_vis.mode, "RGB")

    def test_metadata_authentic_exif(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "camera.jpg"
            img = Image.new("RGB", (128, 128), color=(90, 140, 200))
            exif = img.getexif()
            exif[0x010F] = "Canon"  # Make
            exif[0x0110] = "EOS R6"  # Model
            exif[0x0132] = "2025:05:10 14:30:00"  # DateTime
            exif[0x9003] = "2025:05:10 14:25:00"  # DateTimeOriginal (in ExifIFD/root fallback)
            img.save(path, format="JPEG", exif=exif)

            res = analyze_metadata(path)
            self.assertEqual(set(res.keys()), {"score", "flags", "evidence"})
            self.assertTrue(res["evidence"]["exif_present"])
            self.assertEqual(res["evidence"]["camera_make"], "Canon")
            self.assertEqual(res["evidence"]["camera_model"], "EOS R6")
            self.assertLess(res["score"], 0.25)
            self.assertNotIn("SUSPICIOUS_METADATA", res["flags"])

    def test_metadata_editing_software_and_inconsistent_dates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "edited.jpg"
            img = Image.new("RGB", (128, 128), color=(100, 100, 100))
            exif = img.getexif()
            exif[0x010F] = "Nikon"
            exif[0x0110] = "Z8"
            exif[0x0131] = "Adobe Photoshop 25.0 (Windows)"  # Software
            exif[0x0132] = "2024:01:01 10:00:00"  # File DateTime EARLIER than DateTimeOriginal
            exif[0x9003] = "2025:06:15 12:00:00"  # DateTimeOriginal
            img.save(path, format="JPEG", exif=exif)

            res = MetadataAnalyzer().analyze(path)
            self.assertIn("EDITING_SOFTWARE_DETECTED", res["flags"])
            self.assertIn("INCONSISTENT_EXIF_DATES", res["flags"])
            self.assertIn("SUSPICIOUS_METADATA", res["flags"])
            self.assertGreaterEqual(res["score"], 0.50)

    def test_metadata_png_ai_parameters_and_stripped_exif(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ai_png = Path(tmpdir) / "sd_gen.png"
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_text("parameters", "a photo of a cat\nSteps: 20, Sampler: Euler a, CFG scale: 7")
            Image.new("RGB", (64, 64), color=(50, 60, 70)).save(ai_png, format="PNG", pnginfo=pnginfo)

            ai_res = analyze_metadata(ai_png)
            self.assertIn("MISSING_EXIF", ai_res["flags"])
            self.assertIn("AI_GENERATOR_METADATA_DETECTED", ai_res["flags"])
            self.assertGreaterEqual(ai_res["score"], 0.75)

            stripped_jpg = Path(tmpdir) / "stripped.jpg"
            Image.new("RGB", (64, 64), color=(50, 60, 70)).save(stripped_jpg, format="JPEG")
            stripped_res = analyze_metadata(stripped_jpg)
            self.assertIn("MISSING_EXIF", stripped_res["flags"])
            self.assertIn("NO_C2PA_MANIFEST", stripped_res["flags"])
            self.assertEqual(stripped_res["evidence"]["c2pa"]["status"], "no_manifest")
            self.assertLess(stripped_res["score"], 0.50)


if __name__ == "__main__":
    unittest.main()
