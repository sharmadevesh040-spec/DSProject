# Multimodal AI System for Digital Content Authenticity

A proof-of-concept multimodal content-verification system that analyses an image (plus optional caption/text) and returns a calibrated verdict—`AUTHENTIC`, `MANIPULATED`, `SYNTHETIC`, or `UNVERIFIABLE`—along with confidence calibration and a human-readable explanation of every signal.

> **Current Status:** Phase 7 (FastAPI Backend + Streamlit Interactive UI)

---

## Folder Structure

```text
DSProject/
├── modules/
│   ├── __init__.py
│   ├── schema.py            # Shared {score, flags, evidence} output contract
│   ├── config.py            # YAML config, .env loader, and device resolution
│   ├── image_detector.py    # Phase 1: CLIP ViT-B/32 (CPU) + Logistic Probe
│   ├── ela.py               # Phase 2: Pillow Error Level Analysis (ELA)
│   ├── metadata.py          # Phase 2: exifread + PNG chunks + c2pa-python
│   ├── text_detector.py     # Phase 3: RoBERTa AI-text + sensationalism flags
│   ├── llm_client.py        # Phase 3+: Gemini API adapter via .env
│   ├── claim_extractor.py   # Phase 3: LLM / rule-based claim extraction
│   ├── crossverify.py       # Phase 4: CLIP match + FAISS lookup + MiniLM RAG
│   ├── fusion.py            # Phase 5: Logistic/prior fusion + Isotonic/Temp calibration
│   ├── gradcam.py           # Phase 6: pytorch-grad-cam ViT heatmap overlay
│   ├── explain.py           # Phase 6: Plain-English signal-weight report
│   └── pipeline.py          # Phase 6: Unified verification orchestrator
├── db/
│   └── database.py          # Phase 6: SQLite verification history logger
├── app/
│   ├── api.py               # Phase 7: FastAPI REST backend (/verify, /history, /health)
│   └── streamlit_app.py     # Phase 7: Streamlit UI (upload, verdict, overlays, history)
├── eval/                    # Phase 1 & Phase 8: Dataset evaluation & plots
├── db/                      # Phase 6: SQLite verification history logger
├── data/                    # Raw datasets, cached embeddings, artifacts, RAG KB
├── notebooks/               # Exploratory analysis notebooks
├── config.yaml              # Paths, model backbones, thresholds, runtime device
├── requirements.txt         # Python dependencies
├── .env.example             # Template for API keys (never commit .env)
└── README.md
```

---

## Setup

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Add GEMINI_API_KEY (and optional keys) to .env
   ```
3. **Train & evaluate Phase 1 CLIP baseline on CIFAKE**:
   ```bash
   python eval/eval_cifake.py
   ```
   Pass `--full` to run on the full CIFAKE dataset (defaults to a CPU-friendly subset configured in `config.yaml` with cached CLIP embeddings).
4. **Launch FastAPI backend + Streamlit UI on localhost**:
   ```bash
   # Terminal 1: FastAPI backend
   uvicorn app.api:app --host 127.0.0.1 --port 8000

   # Terminal 2: Streamlit UI
   streamlit run app/streamlit_app.py --server.port 8501
   ```
   Open `http://127.0.0.1:8501` in your browser.

---

## Architecture & Module Contract

Every analysis module returns a standardized dictionary:

```python
{
    "score": float,       # Normalized [0.0, 1.0] risk/probability score
    "flags": list[str],   # Diagnostic flags triggered
    "evidence": dict,     # Supporting measurements, metadata, and timings
}
```

---

## Credits & References

- **UniversalFakeDetect:** Ojha, U., Li, Y., & Lee, Y. J. (2023). *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. CVPR 2023. ([GitHub](https://github.com/Yuheng-Li/UniversalFakeDetect))
- **CLIP:** Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021.
- **OpenCLIP:** Ilharco, G. et al. (2021). *OpenCLIP*. ([GitHub](https://github.com/mlfoundations/open_clip))
- **CIFAKE Dataset:** Bird, J. J., & Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*. IEEE Access.
- **Error Level Analysis (ELA):** Krawetz, N. (2007). *A Picture's Worth... Digital Image Analysis and Forensics*. Black Hat Briefings.
- **EXIF & Content Provenance:** `exifread` ([GitHub](https://github.com/ianare/exif-py)) and Coalition for Content Provenance and Authenticity `c2pa-python` ([GitHub](https://github.com/contentauth/c2pa-python)).
- **AI-Text Detection (HC3):** Guo, B. et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection* (`Hello-SimpleAI/chatgpt-detector-roberta`, [Hugging Face](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta)).
- **LLM Claim Extraction & Explanation:** Google Gemini API (`google-genai` SDK).
- **Dense Retrieval & Vector Search:** Reimers, N., & Gurevych, I. (2019). *Sentence-BERT* (`sentence-transformers/all-MiniLM-L6-v2`) and Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs* (`FAISS`, [GitHub](https://github.com/facebookresearch/faiss)).
- **Fusion & Calibration:** Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python* (`LogisticRegression`, `IsotonicRegression`), and Guo, C. et al. (2017). *On Calibration of Modern Neural Networks* (Temperature Scaling).
- **Visual Explanations (Grad-CAM):** Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (ICCV 2017), implemented via `pytorch-grad-cam` (Gildenblat et al., [GitHub](https://github.com/jacobgil/pytorch-grad-cam)).
- **Backend & Web UI:** `FastAPI` (Ramírez, S.) and `Streamlit`.
- **Additional planned stack (Phase 8):** multi-benchmark evaluations (DFBench, CASIA v2, HC3/LIAR, Fakeddit).
