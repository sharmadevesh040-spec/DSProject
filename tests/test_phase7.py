"""Unit and integration tests for Phase 7 (FastAPI backend + Streamlit helpers)."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app import api
from app.samples import build_sample_post as _build_sample_post
from app.streamlit_app import _b64_to_pil
from db.database import VerificationDB
from modules.config import load_config
from modules.pipeline import ContentVerificationPipeline


class Phase7Tests(unittest.TestCase):
    """Verify FastAPI /health, /verify, /history endpoints and UI helpers."""

    def test_fastapi_endpoints_with_temp_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = load_config()
            cfg["paths"]["db_path"] = str(tmp / "api_test.sqlite")
            cfg["crossverify"]["faiss_kb_index_path"] = str(tmp / "kb.index")
            cfg["crossverify"]["faiss_kb_meta_path"] = str(tmp / "kb_meta.json")
            cfg["crossverify"]["faiss_image_index_path"] = str(tmp / "img.index")
            cfg["crossverify"]["faiss_image_meta_path"] = str(tmp / "img_meta.json")

            test_db = VerificationDB(db_path=cfg["paths"]["db_path"], config=cfg)
            test_pipeline = ContentVerificationPipeline(config=cfg, db=test_db)

            with (
                patch.object(api, "get_db", return_value=test_db),
                patch.object(api, "get_pipeline", return_value=test_pipeline),
            ):
                client = TestClient(api.app)

                # 1) /health
                h_resp = client.get("/health")
                self.assertEqual(h_resp.status_code, 200)
                self.assertEqual(h_resp.json()["status"], "ok")

                # 2) /verify
                img_buf = io.BytesIO()
                Image.new("RGB", (128, 128), color=(90, 150, 220)).save(img_buf, format="JPEG")
                img_buf.seek(0)

                v_resp = client.post(
                    "/verify",
                    files={"file": ("sample.jpg", img_buf.getvalue(), "image/jpeg")},
                    data={"caption": "NASA and NOAA confirmed 2023 was the warmest year on record.", "include_gradcam": "true"},
                )
                self.assertEqual(v_resp.status_code, 200)
                payload = v_resp.json()
                self.assertIn(payload["verdict"], {"AUTHENTIC", "MANIPULATED", "SYNTHETIC", "UNVERIFIABLE"})
                self.assertIsNotNone(payload["record_id"])
                self.assertIsNotNone(payload["visuals_b64"]["ela_png_b64"])
                self.assertIsNotNone(payload["visuals_b64"]["gradcam_png_b64"])

                # Decode base64 PNGs back to PIL to verify image validity
                ela_pil = _b64_to_pil(payload["visuals_b64"]["ela_png_b64"])
                cam_pil = _b64_to_pil(payload["visuals_b64"]["gradcam_png_b64"])
                self.assertEqual(ela_pil.size, (128, 128))
                self.assertEqual(cam_pil.size, (128, 128))

                # 3) /history and /history/{id}
                hist_resp = client.get("/history?limit=10")
                self.assertEqual(hist_resp.status_code, 200)
                self.assertEqual(hist_resp.json()["count"], 1)

                rec_id = payload["record_id"]
                detail_resp = client.get(f"/history/{rec_id}")
                self.assertEqual(detail_resp.status_code, 200)
                self.assertEqual(detail_resp.json()["verdict"], payload["verdict"])

                missing_resp = client.get("/history/999999")
                self.assertEqual(missing_resp.status_code, 404)

    def test_streamlit_demo_sample_builders(self) -> None:
        b1, name1, cap1 = _build_sample_post("spliced_demo")
        self.assertTrue(len(b1) > 100)
        self.assertTrue(name1.endswith(".jpg"))
        self.assertIn("BREAKING", cap1)

        b2, name2, cap2 = _build_sample_post("verified_demo")
        self.assertTrue(len(b2) > 100)
        self.assertTrue(name2.endswith(".png"))
        self.assertIn("NASA", cap2)

    def test_hf_gradio_fastapi_mount_routes(self) -> None:
        import hf_app

        client = TestClient(hf_app.app)
        self.assertEqual(client.get("/").status_code, 200)
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")
        hist = client.get("/history")
        self.assertEqual(hist.status_code, 200)
        base_app = hf_app._create_api_base_app()
        route_paths = {getattr(r, "path", None) for r in base_app.routes}
        self.assertTrue({"/health", "/verify", "/history", "/history/{record_id}"}.issubset(route_paths))


if __name__ == "__main__":
    unittest.main()
