"""Hugging Face Spaces entrypoint combining Gradio UI and FastAPI REST endpoints.

Serves:
- Interactive Gradio web UI at ``/`` (for Hugging Face Spaces ``sdk: gradio``)
- FastAPI REST endpoints at ``/health``, ``/verify``, and ``/history``
  (for the Vercel static web frontend and external API consumers)
"""

from __future__ import annotations

try:
    import spaces  # Must be imported before torch/transformers on Hugging Face ZeroGPU
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

    spaces = _SpacesFallback()  # type: ignore[assignment]

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Disable Gradio Node SSR proxying so port 7860 is never bound twice on Spaces.
os.environ.setdefault("GRADIO_SSR_MODE", "false")

import gradio as gr
import pandas as pd
from PIL import Image
from starlette.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import app as fastapi_app
from app.api import (
    get_db,
    get_pipeline,
    health,
    history_detail_endpoint,
    history_endpoint,
    verify_endpoint,
)
from app.samples import build_sample_post as _build_sample_post

_VERDICT_COLORS = {
    "AUTHENTIC": ("#064E3B", "#10B981"),
    "MANIPULATED": ("#78350F", "#F59E0B"),
    "SYNTHETIC": ("#7F1D1D", "#EF4444"),
    "UNVERIFIABLE": ("#334155", "#94A3B8"),
}


def _format_verdict_html(verdict: str, confidence: float, inauth_prob: float, latency_ms: float) -> str:
    bg, border = _VERDICT_COLORS.get(verdict, ("#334155", "#94A3B8"))
    return f"""
    <div style="background:{bg};border-left:6px solid {border};border-radius:10px;padding:16px 20px;color:#F8FAFC;">
      <div style="font-size:12px;letter-spacing:0.08em;opacity:0.85;">AUTHENTICITY VERDICT</div>
      <div style="font-size:28px;font-weight:800;margin:4px 0;">{verdict}</div>
      <div style="font-size:14px;opacity:0.95;">
        Calibrated Confidence: <b>{confidence:.1%}</b> &nbsp;|&nbsp;
        Inauthenticity Risk: <b>{inauth_prob:.2f}</b> &nbsp;|&nbsp;
        Latency: <b>{latency_ms:.0f} ms</b>
      </div>
    </div>
    """


@spaces.GPU
def run_gradio_verify(
    image: Image.Image | None,
    caption: str,
    include_gradcam: bool,
) -> tuple[str, Image.Image | None, Image.Image | None, pd.DataFrame, str]:
    """Run full multimodal verification and return UI components."""
    if image is None:
        return (
            "<div style='padding:12px;color:#f87171;'>Please upload an image or load a demo sample first.</div>",
            None,
            None,
            pd.DataFrame(),
            "",
        )

    pipeline = get_pipeline()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "gradio_upload.png"
        image.convert("RGB").save(tmp_path, format="PNG")
        res = pipeline.verify(
            image=tmp_path,
            caption=caption.strip() or None,
            filename="gradio_upload.png",
            include_gradcam=include_gradcam,
            log_to_db=True,
        )

    verdict = res["verdict"]
    conf = float(res["confidence"])
    fusion_ev = res["modules"]["fusion"]["evidence"]
    explain_ev = res["modules"]["explain"]["evidence"]
    inauth_prob = float(fusion_ev.get("calibrated_inauthentic_probability", 0.5))
    latency_ms = float(res.get("total_time_ms", 0.0))

    visuals = res.get("visuals", {})
    ela_img = visuals.get("ela_image")
    gradcam_img = visuals.get("gradcam_overlay")

    df = pd.DataFrame(
        [
            {
                "Signal": r["label"],
                "Score": r["score"],
                "Weight": r["weight"],
                "Contribution": r["weighted_contribution"],
                "Flags": ", ".join(r["flags"]),
            }
            for r in explain_ev.get("signal_breakdown", [])
        ]
    )
    return (
        _format_verdict_html(verdict, conf, inauth_prob, latency_ms),
        gradcam_img,
        ela_img,
        df,
        res.get("explanation", ""),
    )


def load_demo(kind: str) -> tuple[Image.Image, str]:
    import io

    raw, _, cap = _build_sample_post(kind)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        rgb.load()
    return rgb, cap


def fetch_history_df() -> pd.DataFrame:
    rows = get_db().get_recent(limit=50)
    if not rows:
        return pd.DataFrame(columns=["id", "timestamp", "filename", "verdict", "confidence"])
    cols = ["id", "timestamp", "filename", "verdict", "confidence", "image_score", "ela_score", "metadata_score", "text_score", "crossverify_score", "caption"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in rows])


def build_gradio_blocks() -> gr.Blocks:
    """Create the Gradio Blocks interface."""
    with gr.Blocks(title="Multimodal Content Authenticity Verifier") as blocks:
        gr.Markdown(
            "# Multimodal Digital Content Authenticity Verifier\n"
            "Analyzes an image + optional caption across CLIP `ViT-B/32`, Error Level Analysis, "
            "EXIF/C2PA metadata, RoBERTa AI-text detection, FAISS/MiniLM RAG, Grad-CAM, and calibrated fusion.\n\n"
            "**API Endpoints active on this Space:** `GET /health`, `POST /verify`, `GET /history`"
        )
        with gr.Tab("Verify Content"):
            with gr.Row():
                with gr.Column():
                    img_in = gr.Image(type="pil", label="Upload Image")
                    with gr.Row():
                        demo_splice_btn = gr.Button("Demo: Spliced + Sensational")
                        demo_claim_btn = gr.Button("Demo: Verified Climate Claim")
                with gr.Column():
                    cap_in = gr.Textbox(
                        label="Caption / Claim Text (Optional)",
                        lines=4,
                        placeholder="Paste the accompanying post caption or claim...",
                    )
                    gradcam_chk = gr.Checkbox(value=True, label="Generate Grad-CAM saliency overlay")
                    with gr.Row():
                        verify_btn = gr.Button("Verify Content", variant="primary")
                        clear_btn = gr.Button("Clear")

            verdict_html = gr.HTML(label="Verdict")
            with gr.Row():
                gradcam_out = gr.Image(type="pil", label="Grad-CAM Saliency Overlay")
                ela_out = gr.Image(type="pil", label="Error Level Analysis (ELA) Map")

            signal_table = gr.Dataframe(label="Signal Breakdown")
            report_md = gr.Markdown(label="Plain-English Verification Report")

            demo_splice_btn.click(fn=lambda: load_demo("spliced_demo"), outputs=[img_in, cap_in])
            demo_claim_btn.click(fn=lambda: load_demo("verified_demo"), outputs=[img_in, cap_in])
            clear_btn.click(fn=lambda: (None, ""), outputs=[img_in, cap_in])
            verify_btn.click(
                fn=run_gradio_verify,
                inputs=[img_in, cap_in, gradcam_chk],
                outputs=[verdict_html, gradcam_out, ela_out, signal_table, report_md],
            )

        with gr.Tab("Verification History"):
            refresh_btn = gr.Button("Refresh History")
            hist_table = gr.Dataframe(value=fetch_history_df)
            refresh_btn.click(fn=fetch_history_df, outputs=[hist_table])

    return blocks


def _create_api_base_app() -> gr.routes.App:
    """Create a Gradio FastAPI App instance pre-wired with REST API routes and CORS."""
    base_app = gr.routes.App()
    base_app.add_api_route("/health", health, methods=["GET"])
    base_app.add_api_route("/verify", verify_endpoint, methods=["POST"])
    base_app.add_api_route("/history", history_endpoint, methods=["GET"])
    base_app.add_api_route("/history/{record_id}", history_detail_endpoint, methods=["GET"])
    base_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return base_app


demo = build_gradio_blocks()
app = gr.mount_gradio_app(fastapi_app, build_gradio_blocks(), path="/", ssr_mode=False)

if __name__ == "__main__":
    port = int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        ssr_mode=False,
        strict_cors=False,
        _app=_create_api_base_app(),
    )
