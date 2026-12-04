"""Streamlit UI for the Multimodal Digital Content Authenticity Verifier."""

from __future__ import annotations

import base64
import io
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.database import VerificationDB
from modules.config import load_config

st.set_page_config(
    page_title="Multimodal Content Authenticity Verifier",
    page_icon="🛡️",
    layout="wide",
)

_VERDICT_STYLES: dict[str, dict[str, str]] = {
    "AUTHENTIC": {
        "bg": "#064E3B",
        "border": "#10B981",
        "badge": "AUTHENTIC",
        "desc": "Visual, forensic, and contextual signals align with genuine media.",
    },
    "MANIPULATED": {
        "bg": "#78350F",
        "border": "#F59E0B",
        "badge": "MANIPULATED",
        "desc": "Evidence indicates post-capture editing, splicing, or out-of-context reuse.",
    },
    "SYNTHETIC": {
        "bg": "#7F1D1D",
        "border": "#EF4444",
        "badge": "SYNTHETIC",
        "desc": "Strong indicators of AI-generated visual or multimodal synthesis.",
    },
    "UNVERIFIABLE": {
        "bg": "#334155",
        "border": "#94A3B8",
        "badge": "UNVERIFIABLE",
        "desc": "Signals are weak, incomplete, or conflicting; manual verification advised.",
    },
}


@st.cache_resource
def _get_config() -> dict[str, Any]:
    return load_config()


@st.cache_resource
def _get_local_pipeline():
    from modules.pipeline import ContentVerificationPipeline

    return ContentVerificationPipeline(config=_get_config())


@st.cache_resource
def _get_db() -> VerificationDB:
    return VerificationDB(config=_get_config())


def _b64_to_pil(b64_str: str | None) -> Image.Image | None:
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _check_api_health(api_url: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{api_url}/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def _run_verification(
    image_bytes: bytes,
    filename: str,
    caption: str,
    include_gradcam: bool,
    api_url: str,
    use_api: bool,
) -> tuple[dict[str, Any], Image.Image | None, Image.Image | None]:
    """Run verification via FastAPI if available, otherwise local pipeline."""
    if use_api:
        try:
            resp = requests.post(
                f"{api_url}/verify",
                files={"file": (filename, image_bytes)},
                data={
                    "caption": caption,
                    "include_gradcam": "true" if include_gradcam else "false",
                },
                timeout=120,
            )
            if resp.status_code == 200:
                payload = resp.json()
                vis = payload.get("visuals_b64", {})
                return (
                    payload,
                    _b64_to_pil(vis.get("ela_png_b64")),
                    _b64_to_pil(vis.get("gradcam_png_b64")),
                )
        except Exception as exc:
            st.warning(f"FastAPI unavailable ({exc}); switching to direct local pipeline.")

    pipeline = _get_local_pipeline()
    suffix = Path(filename).suffix or ".jpg"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"input{suffix}"
        tmp_path.write_bytes(image_bytes)
        res = pipeline.verify(
            image=tmp_path,
            caption=caption or None,
            filename=filename,
            include_gradcam=include_gradcam,
            log_to_db=True,
        )
    visuals = res.pop("visuals", {})
    return res, visuals.get("ela_image"), visuals.get("gradcam_overlay")


def _build_sample_post(kind: str) -> tuple[bytes, str, str]:
    """Generate a lightweight local demo sample for quick interactive testing."""
    if kind == "spliced_demo":
        rng = np.random.default_rng(7)
        y_g, x_g = np.mgrid[0:224, 0:224]
        arr = np.stack(
            [
                (70 + 0.4 * x_g).clip(0, 255),
                (110 + 0.3 * y_g).clip(0, 255),
                np.full((224, 224), 140.0),
            ],
            axis=-1,
        ).astype(np.uint8)
        buf1 = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf1, format="JPEG", quality=65)
        buf1.seek(0)
        with Image.open(buf1) as base_img:
            spliced = np.array(base_img.convert("RGB"), dtype=np.uint8)
        spliced[40:110, 50:130] = rng.integers(0, 255, size=(70, 80, 3), dtype=np.uint8)
        out = io.BytesIO()
        Image.fromarray(spliced, mode="RGB").save(out, format="JPEG", quality=96)
        return (
            out.getvalue(),
            "demo_spliced.jpg",
            "BREAKING!! SHOCKING COVERUP EXPOSED AT THE PORT!! SHARE NOW!!",
        )

    img = Image.new("RGB", (224, 224), color=(240, 245, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 140, 224, 224), fill=(35, 110, 65))
    draw.ellipse((150, 25, 195, 70), fill=(250, 200, 40))
    return (
        _pil_to_png_bytes(img),
        "demo_claim.png",
        "NASA and NOAA confirmed that 2023 was the warmest calendar year on record globally since 1880.",
    )


def _render_verdict_card(verdict: str, confidence: float, total_ms: float, inauth_prob: float) -> None:
    style = _VERDICT_STYLES.get(verdict, _VERDICT_STYLES["UNVERIFIABLE"])
    st.markdown(
        f"""
        <div style="
            background-color: {style['bg']};
            border-left: 6px solid {style['border']};
            border-radius: 10px;
            padding: 18px 22px;
            color: #F8FAFC;
            margin-bottom: 12px;
        ">
            <div style="font-size: 0.85rem; letter-spacing: 0.08em; opacity: 0.85;">AUTHENTICITY VERDICT</div>
            <div style="font-size: 2rem; font-weight: 800; margin: 4px 0;">{style['badge']}</div>
            <div style="font-size: 0.98rem; opacity: 0.95;">{style['desc']}</div>
            <div style="margin-top: 10px; font-size: 0.88rem; opacity: 0.85;">
                Calibrated Confidence: <b>{confidence:.1%}</b> &nbsp;|&nbsp;
                Inauthenticity Risk: <b>{inauth_prob:.2f}</b> &nbsp;|&nbsp;
                Latency: <b>{total_ms:.0f} ms</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Calibrated Confidence: {confidence:.1%}")
    st.progress(min(1.0, max(0.0, float(confidence))))


def _render_verify_page(api_url: str, api_online: bool) -> None:
    st.title("Multimodal Digital Content Authenticity")
    st.caption(
        "Analyzes image + optional caption across CLIP ViT-B/32, Error Level Analysis, "
        "EXIF/C2PA metadata, RoBERTa AI-text detection, FAISS/MiniLM RAG, and Grad-CAM."
    )

    col_up, col_cap = st.columns([1, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload an image to verify",
            type=["jpg", "jpeg", "png", "webp"],
        )
    with col_cap:
        default_caption = st.session_state.get("demo_caption", "")
        caption = st.text_area(
            "Caption / Claim Text (Optional)",
            value=default_caption,
            height=105,
            placeholder="Paste the accompanying post caption, headline, or claim...",
        )

    # Optional quick demo loaders
    d_col1, d_col2, _ = st.columns([1, 1, 2])
    if d_col1.button("Load Demo: Spliced + Sensational", use_container_width=True):
        b, name, cap = _build_sample_post("spliced_demo")
        st.session_state["demo_bytes"] = b
        st.session_state["demo_name"] = name
        st.session_state["demo_caption"] = cap
        st.rerun()
    if d_col2.button("Load Demo: Verified Climate Claim", use_container_width=True):
        b, name, cap = _build_sample_post("verified_demo")
        st.session_state["demo_bytes"] = b
        st.session_state["demo_name"] = name
        st.session_state["demo_caption"] = cap
        st.rerun()

    include_gradcam = st.checkbox("Generate Grad-CAM saliency overlay", value=True)

    active_bytes: bytes | None = None
    active_name: str = "uploaded_image.jpg"
    if uploaded is not None:
        active_bytes = uploaded.getvalue()
        active_name = uploaded.name
    elif "demo_bytes" in st.session_state:
        active_bytes = st.session_state["demo_bytes"]
        active_name = st.session_state.get("demo_name", "demo.jpg")
        st.info(f"Loaded demo input: `{active_name}` (upload a file above to replace).")

    if active_bytes is not None:
        with Image.open(io.BytesIO(active_bytes)) as preview:
            preview_rgb = preview.convert("RGB")
    else:
        preview_rgb = None

    if st.button("Verify Content", type="primary", disabled=(active_bytes is None)):
        assert active_bytes is not None
        with st.spinner("Running multimodal forensic & RAG verification..."):
            result, ela_img, gradcam_img = _run_verification(
                image_bytes=active_bytes,
                filename=active_name,
                caption=caption,
                include_gradcam=include_gradcam,
                api_url=api_url,
                use_api=api_online,
            )
        st.session_state["last_result"] = result
        st.session_state["last_orig"] = preview_rgb
        st.session_state["last_ela"] = ela_img
        st.session_state["last_gradcam"] = gradcam_img

    if "last_result" not in st.session_state:
        return

    res = st.session_state["last_result"]
    modules = res.get("modules", {})
    fusion_ev = modules.get("fusion", {}).get("evidence", {})
    explain_ev = modules.get("explain", {}).get("evidence", {})
    cv_ev = modules.get("crossverify", {}).get("evidence", {})
    meta_ev = modules.get("metadata", {}).get("evidence", {})

    verdict = res["verdict"]
    confidence = float(res["confidence"])
    inauth_prob = float(fusion_ev.get("calibrated_inauthentic_probability", 0.5))
    total_ms = float(res.get("total_time_ms", 0.0))

    st.divider()
    _render_verdict_card(verdict, confidence, total_ms, inauth_prob)
    st.caption(
        f"Logged DB Record ID: `{res.get('record_id')}` | "
        f"Input SHA-256: `{str(res.get('input_hash', ''))[:16]}...`"
    )

    # Visual Forensics Section
    st.subheader("Visual Forensics & Heatmap Overlays")
    v1, v2, v3 = st.columns(3)
    with v1:
        if st.session_state.get("last_orig") is not None:
            st.image(st.session_state["last_orig"], caption="Original Input", use_container_width=True)
    with v2:
        if st.session_state.get("last_gradcam") is not None:
            st.image(
                st.session_state["last_gradcam"],
                caption="Grad-CAM Saliency Overlay (ViT-B/32)",
                use_container_width=True,
            )
        else:
            st.info("Grad-CAM overlay disabled.")
    with v3:
        if st.session_state.get("last_ela") is not None:
            st.image(
                st.session_state["last_ela"],
                caption="Error Level Analysis (ELA) Map",
                use_container_width=True,
            )

    # Signal Breakdown
    st.subheader("Signal Breakdown")
    breakdown = explain_ev.get("signal_breakdown", [])
    if breakdown:
        df = pd.DataFrame(
            [
                {
                    "Signal": row["label"],
                    "Score": row["score"],
                    "Weight": row["weight"],
                    "Weighted Contribution": row["weighted_contribution"],
                    "Flags": ", ".join(row["flags"]),
                }
                for row in breakdown
            ]
        )
        b_col1, b_col2 = st.columns([3, 2])
        with b_col1:
            st.dataframe(df, use_container_width=True, hide_index=True)
        with b_col2:
            chart_df = df[df["Weight"] > 0][["Signal", "Score"]].set_index("Signal")
            if not chart_df.empty:
                st.bar_chart(chart_df)

    # Plain-English Explanation
    st.subheader("Plain-English Verification Report")
    st.markdown(res.get("explanation", ""))

    # Detailed Evidence Expanders
    with st.expander("Cross-Verification, Claims & RAG Evidence Details"):
        st.write(f"**CLIP Image-Caption Similarity:** `{cv_ev.get('clip_similarity')}`")
        st.write(f"**Near-Duplicate Archive Status:** `{cv_ev.get('near_duplicate_status')}`")
        if cv_ev.get("claims_extracted"):
            st.write("**Extracted Claims:**", cv_ev["claims_extracted"])
        if cv_ev.get("rag_judgments"):
            st.json(cv_ev["rag_judgments"])

    with st.expander("EXIF & C2PA Metadata Inspection"):
        st.json(meta_ev)


def _render_history_page(api_url: str, api_online: bool) -> None:
    st.title("Verification History")
    st.caption("Audit log stored in SQLite (`db/authenticity.sqlite`).")

    records: list[dict[str, Any]] = []
    if api_online:
        try:
            resp = requests.get(f"{api_url}/history?limit=100", timeout=3.0)
            if resp.status_code == 200:
                records = resp.json().get("records", [])
        except Exception:
            records = []
    if not records:
        records = _get_db().get_recent(limit=100)

    if not records:
        st.info("No verifications logged yet. Run a check on the Verify Content page first.")
        return

    df = pd.DataFrame(records)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Verifications", len(df))
    m2.metric("Authentic", int((df["verdict"] == "AUTHENTIC").sum()))
    m3.metric("Manipulated / Synthetic", int(df["verdict"].isin(["MANIPULATED", "SYNTHETIC"]).sum()))
    m4.metric("Unverifiable", int((df["verdict"] == "UNVERIFIABLE").sum()))

    verdict_filter = st.multiselect(
        "Filter by verdict",
        options=["AUTHENTIC", "MANIPULATED", "SYNTHETIC", "UNVERIFIABLE"],
        default=["AUTHENTIC", "MANIPULATED", "SYNTHETIC", "UNVERIFIABLE"],
    )
    filtered = df[df["verdict"].isin(verdict_filter)] if verdict_filter else df

    display_cols = [
        "id",
        "timestamp",
        "filename",
        "verdict",
        "confidence",
        "image_score",
        "ela_score",
        "metadata_score",
        "text_score",
        "crossverify_score",
        "caption",
    ]
    available_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[available_cols], use_container_width=True, hide_index=True)

    if not filtered.empty:
        selected_id = st.selectbox(
            "Inspect logged explanation by Record ID",
            options=filtered["id"].tolist(),
        )
        row = next((r for r in records if r["id"] == selected_id), None)
        if row:
            st.markdown(f"**Input Hash:** `{row['input_hash']}`")
            st.markdown(row["explanation"])


def main() -> None:
    cfg = _get_config()
    app_cfg = cfg.get("app", {})
    api_url = str(app_cfg.get("api_url", "http://127.0.0.1:8000")).rstrip("/")
    health_info = _check_api_health(api_url)
    api_online = health_info is not None

    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Select View", ["Verify Content", "Verification History"])
        st.divider()
        st.subheader("System Status")
        if api_online:
            st.success(f"FastAPI Connected\n`{api_url}`")
            st.caption(
                f"Backbone: `{health_info.get('backbone')}` | "
                f"Device: `{health_info.get('device')}` | "
                f"Logs: `{health_info.get('db_records')}`"
            )
        else:
            st.warning("FastAPI offline — using Direct Local Pipeline")
            st.caption(f"Backbone: `{cfg.get('image_detector', {}).get('model_name')}`")

    if page == "Verify Content":
        _render_verify_page(api_url, api_online)
    else:
        _render_history_page(api_url, api_online)


if __name__ == "__main__":
    main()
