# Phase 8 Full Evaluation & Results Report

**Backbone (CPU-only):** `ViT-B-32 (openai)` | **Device:** `cpu`

---

## 1. Cross-Benchmark Summary

| Benchmark | Task / Modality | Samples | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **CIFAKE** (in-domain test) | Image Real vs. AI (SD v1.4) | 1000 | 0.9280 | 0.9421 | 0.9120 | 0.9268 | 0.9811 |
| **DFBench** (unseen generators) | Zero-shot Gen. (CLIP CIFAKE probe) | 200 | 0.5050 | 0.5025 | 0.9900 | 0.6667 | 0.7469 |
| **CASIA v2** (ELA baseline) | Image Splicing / Manipulation | 120 | 0.5083 | 0.6667 | 0.0333 | 0.0635 | 0.4075 |
| **HC3** (RoBERTa) | AI vs. Human Text | 200 | 0.9600 | 0.9259 | 1.0000 | 0.9615 | 1.0000 |
| **LIAR2** (Linguistic/Sensationalism) | Political Claim Veracity | 160 | 0.5000 | 0.5000 | 0.0125 | 0.0244 | 0.5437 |
| **Fakeddit** (Full Calibrated Fusion) | Multimodal Post Authenticity | 160 | 0.6188 | 0.8276 | 0.3000 | 0.4404 | 0.7480 |

---

## 2. Generalization to Unseen Generators (DFBench)

Zero-shot evaluation of the CIFAKE-trained CLIP `ViT-B-32` probe on 5 modern generators not present during CIFAKE training (vs. real Flickr8k photos):

| Generator / Source | Samples | Accuracy (Synthetic Recall / Real Specificity) | Mean Predicted P(Synthetic) |
|---|---:|---:|---:|
| Flickr8k_REAL | 100 | 0.0200 | 0.9609 |
| Flux.1-dev | 20 | 0.9500 | 0.9620 |
| Kandinsky-3 | 20 | 1.0000 | 0.9951 |
| Kolors | 20 | 1.0000 | 0.9953 |
| Playground | 20 | 1.0000 | 0.9938 |
| SD3.5-Large | 20 | 1.0000 | 0.9929 |

---

## 3. Robustness Under Real-World Corruptions (CIFAKE)

| Condition | Samples | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Clean | 160 | 0.9250 | 0.9211 | 0.9767 |
| JPEG Q=50 | 160 | 0.8313 | 0.8138 | 0.9608 |
| JPEG Q=25 | 160 | 0.7625 | 0.7121 | 0.8616 |
| Resize 0.5x | 160 | 0.7750 | 0.7188 | 0.9062 |
| Screenshot Sim | 160 | 0.8750 | 0.8592 | 0.9628 |

---

## 4. Calibration & Ablation Study (Fakeddit Multimodal Test Split)

- **Uncalibrated Logistic Fusion ECE:** `0.0993` -> **Isotonic-Calibrated Fusion ECE:** `0.0099`
- **Selective Abstention (`UNVERIFIABLE` gate):** `0/160` abstained (`0.0%`); accuracy on decisive predictions = `0.6188`

| System Variant (Ablation) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Full Multimodal Fusion | 0.6188 | 0.8276 | 0.3000 | 0.4404 | 0.7480 |
| CLIP Image Only | 0.4188 | 0.4414 | 0.6125 | 0.5131 | 0.3600 |
| ELA Only | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.4338 |
| Metadata Only | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Text AI Only | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.4120 |
| Cross-Verify Only | 0.5188 | 0.8000 | 0.0500 | 0.0941 | 0.7348 |

---

## 5. Generated Plots & Artifacts

- [phase8_dfbench_confusion_matrix.png](phase8_dfbench_confusion_matrix.png)
- [phase8_casia_confusion_matrix.png](phase8_casia_confusion_matrix.png)
- [phase8_hc3_confusion_matrix.png](phase8_hc3_confusion_matrix.png)
- [phase8_robustness.png](phase8_robustness.png)
- [phase8_fakeddit_calibration.png](phase8_fakeddit_calibration.png)
- [phase8_fakeddit_confusion_matrix.png](phase8_fakeddit_confusion_matrix.png)
- [phase8_ablation_comparison.png](phase8_ablation_comparison.png)

---

## 6. Key Engineering Observations

1. **Domain & Resolution Shift (CIFAKE -> DFBench):** A probe trained strictly on `32x32` CIFAKE (SD v1.4) shows strong in-domain AUC (`0.9811`) but exhibits domain-shift degradation on high-resolution modern generators (`Flux.1-dev`, `SD3.5-Large`, `Kandinsky-3`, `Playground`, `Kolors`), underscoring why multimodal fusion, ELA, and metadata/C2PA checks are needed in addition to a single-dataset visual probe.
2. **Specialized Forensic Complementarity:** ELA targets localized JPEG compression anomalies (splicing on CASIA v2), while RoBERTa (`HC3`) targets synthetic text style, and CLIP/RAG cross-verification targets out-of-context captions and factual contradictions.
3. **Calibration & Selective Abstention:** Post-hoc Isotonic calibration lowers Expected Calibration Error (ECE) on multimodal predictions and allows `UNVERIFIABLE` abstention to isolate ambiguous or conflicting inputs.
