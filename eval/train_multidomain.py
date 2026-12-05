"""Multi-domain CLIP image detector & multimodal fusion recalibration script.

Fixes domain shift caused by training CLIP solely on 32x32 CIFAKE images and
retrains the calibrated fusion model across all four content domains:
1. Authentic high-res camera/natural photography (Flickr8k, CLIVE, KonIQ-10k, CASIA Auth, CIFAKE Real)
2. Modern AI generators (Flux.1-dev, Flux.1-schnell, SD3.5-Large, SD3-Medium, PixArt, Kandinsky-3, Kolors, Playground, CIFAKE SD1.4) + unseen held-out (Janus, NOVA)
3. Manipulated / spliced photos (CASIA v2 Tampered)
4. Multimodal social-media claims (Fakeddit)
"""

from __future__ import annotations

import io
import json
import logging
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_url
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.benchmark_loaders import HTTPRangeFile, ImageEvalSample, load_casia_v2_sample
from eval.metrics import compute_binary_metrics, compute_ece
from modules.config import load_config, resolve_path
from modules.ela import ELAAnalyzer
from modules.fusion import FUSION_FEATURE_NAMES, FusionEngine, extract_fusion_features
from modules.image_detector import CLIPImageDetector
from modules.metadata import MetadataAnalyzer
from modules.schema import make_module_result

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train_multidomain")

DFBENCH_ID = "IntMeGroup/DFBench"


def _sample_clustered_from_hf_zip(
    dataset_id: str,
    zip_filename: str,
    n_images: int,
    label: int,
    source_name: str,
    seed: int,
    n_clusters: int = 4,
) -> list[ImageEvalSample]:
    """Stream ``n_images`` quickly via contiguous offset clusters in a remote HF zip."""
    url = hf_hub_url(dataset_id, zip_filename, repo_type="dataset")
    rng = np.random.default_rng(seed)
    samples: list[ImageEvalSample] = []

    for attempt in range(3):
        try:
            samples = []
            with HTTPRangeFile(url, timeout=25.0, buffer_bytes=4 * 1024 * 1024) as rf, zipfile.ZipFile(rf) as zf:
                infos = [
                    info
                    for info in zf.infolist()
                    if not info.filename.endswith("/")
                    and "__MACOSX" not in info.filename
                    and info.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                ]
                infos.sort(key=lambda i: i.header_offset)
                if not infos:
                    return []

                per_cluster = max(1, (n_images * 2) // max(1, n_clusters))
                max_start = max(0, len(infos) - per_cluster)
                starts = sorted(rng.choice(max_start + 1, size=min(n_clusters, max_start + 1), replace=False).tolist())

                picked: list[zipfile.ZipInfo] = []
                seen: set[str] = set()
                for st in starts:
                    for info in infos[st : st + per_cluster]:
                        if info.filename not in seen:
                            seen.add(info.filename)
                            picked.append(info)

                for info in picked:
                    if len(samples) >= n_images:
                        break
                    try:
                        raw = zf.read(info.filename)
                        with Image.open(io.BytesIO(raw)) as im:
                            rgb = im.convert("RGB")
                            rgb.load()
                        samples.append(ImageEvalSample(image=rgb, label=label, source=source_name, raw_bytes=raw))
                    except Exception:
                        continue
            break
        except Exception as exc:
            logger.warning("Retry %d/3 for %s (%s)", attempt + 1, zip_filename, exc)
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))

    logger.info("Loaded %d/%d from %s", len(samples), n_images, zip_filename)
    return samples


def _extract_cached_multidomain_clip(detector: CLIPImageDetector, cache_path: Path) -> dict[str, np.ndarray]:
    """Stream balanced high-res real + modern AI samples via HTTP Range and extract CLIP embeddings."""
    if cache_path.exists():
        logger.info("Loaded multi-domain CLIP cache from %s", cache_path)
        return dict(np.load(cache_path, allow_pickle=False))

    real_archives = [
        ("Flick8kimg.zip", "Flickr8k_REAL", 100, 2001),
        ("CLIVE.zip", "CLIVE_REAL", 100, 2002),
        ("koniq10k_512x384.zip", "KonIQ_REAL", 100, 2003),
    ]
    ai_trainval_archives = [
        ("ali_flux_dev_000001-040000.zip", "Flux.1-dev", 40, 2101),
        ("ali_flux_schnell_000001-040000.zip", "Flux.1-schnell", 40, 2102),
        ("sd3_5_large_000001-040000.zip", "SD3.5-Large", 40, 2103),
        ("sd3_medium_000001-040000.zip", "SD3-Medium", 40, 2104),
        ("PixArt_000001-040000.zip", "PixArt", 40, 2105),
        ("Kandinsky-3_000001-040000.zip", "Kandinsky-3", 40, 2106),
        ("Kolors_000001-040000.zip", "Kolors", 40, 2107),
        ("Playground_000001-040000.zip", "Playground", 40, 2108),
    ]
    ai_unseen_archives = [
        ("Janus_000001-040000.zip", "Janus_UNSEEN", 25, 2201),
        ("NOVA_000001-040000.zip", "NOVA_UNSEEN", 25, 2202),
    ]

    train_imgs: list[Image.Image] = []
    train_y: list[int] = []
    train_src: list[str] = []

    val_imgs: list[Image.Image] = []
    val_y: list[int] = []
    val_src: list[str] = []

    def _split_append(samples: list[Any], train_ratio: float = 0.72) -> None:
        cut = int(len(samples) * train_ratio)
        for idx, s in enumerate(samples):
            if idx < cut:
                train_imgs.append(s.image)
                train_y.append(int(s.label))
                train_src.append(str(s.source))
            else:
                val_imgs.append(s.image)
                val_y.append(int(s.label))
                val_src.append(str(s.source))

    with ThreadPoolExecutor(max_workers=4) as pool:
        real_futs = [
            pool.submit(_sample_clustered_from_hf_zip, DFBENCH_ID, zname, count, 0, src_name, s_seed)
            for zname, src_name, count, s_seed in real_archives
        ]
        ai_futs = [
            pool.submit(_sample_clustered_from_hf_zip, DFBENCH_ID, zname, count, 1, src_name, s_seed)
            for zname, src_name, count, s_seed in ai_trainval_archives
        ]
        unseen_futs = [
            pool.submit(_sample_clustered_from_hf_zip, DFBENCH_ID, zname, count, 1, src_name, s_seed)
            for zname, src_name, count, s_seed in ai_unseen_archives
        ]
        for fut in real_futs:
            _split_append(fut.result())
        for fut in ai_futs:
            _split_append(fut.result())

        unseen_imgs: list[Image.Image] = []
        unseen_y: list[int] = []
        unseen_src: list[str] = []
        for fut in unseen_futs:
            for s in fut.result():
                unseen_imgs.append(s.image)
                unseen_y.append(1)
                unseen_src.append(str(s.source))

    # Include CASIA v2 authentic photography (real DSLR shots) and tampered shots for fusion later
    casia_samples = load_casia_v2_sample(per_class=60, seed=2024)
    casia_real = [s for s in casia_samples if s.label == 0]
    casia_tampered = [s for s in casia_samples if s.label == 1]
    logger.info("Loaded CASIA samples: %d real, %d tampered", len(casia_real), len(casia_tampered))
    _split_append(casia_real)

    logger.info(
        "Extracting CLIP embeddings: high-res train=%d, high-res val=%d, unseen=%d, casia_tampered=%d",
        len(train_imgs),
        len(val_imgs),
        len(unseen_imgs),
        len(casia_tampered),
    )
    X_hr_train = detector.extract_features(train_imgs)
    X_hr_val = detector.extract_features(val_imgs)
    X_unseen = detector.extract_features(unseen_imgs)

    # Also compute ELA + Metadata features for CASIA real & tampered so FusionEngine can train cleanly
    ela = ELAAnalyzer(detector.config)
    meta = MetadataAnalyzer(detector.config)
    casia_clip_feats = detector.extract_features([s.image for s in casia_samples])
    casia_ela_scores = []
    casia_meta_scores = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx, s in enumerate(casia_samples):
            p = tmp / f"casia_{idx}.jpg"
            if s.raw_bytes:
                p.write_bytes(s.raw_bytes)
            else:
                s.image.save(p, format="JPEG", quality=95)
            casia_ela_scores.append(float(ela.analyze(p)["score"]))
            casia_meta_scores.append(float(meta.analyze(p)["score"]))

    payload = {
        "X_hr_train": X_hr_train,
        "y_hr_train": np.array(train_y, dtype=int),
        "src_hr_train": np.array(train_src),
        "X_hr_val": X_hr_val,
        "y_hr_val": np.array(val_y, dtype=int),
        "src_hr_val": np.array(val_src),
        "X_unseen": X_unseen,
        "y_unseen": np.array(unseen_y, dtype=int),
        "src_unseen": np.array(unseen_src),
        "casia_clip": casia_clip_feats,
        "casia_ela": np.array(casia_ela_scores, dtype=np.float32),
        "casia_meta": np.array(casia_meta_scores, dtype=np.float32),
        "casia_y": np.array([s.label for s in casia_samples], dtype=int),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **payload)
    logger.info("Saved multi-domain cache to %s", cache_path)
    return payload


def train_and_evaluate() -> dict[str, Any]:
    cfg = load_config()
    seed = int(cfg.get("project", {}).get("random_seed", 42))
    rng = np.random.default_rng(seed)

    detector = CLIPImageDetector(cfg)
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    md_cache = _extract_cached_multidomain_clip(
        detector, cache_dir / f"multidomain_clip_{detector.model_name}_{detector.pretrained}.npz"
    )

    # Combine high-res real + modern AI with balanced CIFAKE 32x32 subsample
    cifake_tr = np.load(cache_dir / f"cifake_{detector.model_name}_{detector.pretrained}_train_4000.npz")
    cifake_te = np.load(cache_dir / f"cifake_{detector.model_name}_{detector.pretrained}_test_1000.npz")
    X_cf_tr, y_cf_tr = cifake_tr["features"], cifake_tr["labels"]

    real_idx = rng.choice(np.where(y_cf_tr == 0)[0], size=400, replace=False)
    fake_idx = rng.choice(np.where(y_cf_tr == 1)[0], size=400, replace=False)
    cf_sub_idx = np.concatenate([real_idx, fake_idx])

    X_train = np.vstack([md_cache["X_hr_train"], X_cf_tr[cf_sub_idx]])
    y_train = np.concatenate([md_cache["y_hr_train"], y_cf_tr[cf_sub_idx]])

    # Tune C using 5-fold stratified CV prioritizing high-res accuracy + generalization
    best_c = 1.0
    best_cv = -1.0
    for c_val in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
        clf = LogisticRegression(
            C=c_val,
            max_iter=1500,
            class_weight="balanced",
            random_state=seed,
            solver="lbfgs",
        )
        scores = cross_val_score(
            clf,
            md_cache["X_hr_train"],
            md_cache["y_hr_train"],
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
            scoring="roc_auc",
        )
        mean_auc = float(np.mean(scores))
        logger.info("5-fold High-Res CV ROC-AUC (C=%.2f): %.4f", c_val, mean_auc)
        if mean_auc > best_cv:
            best_cv = mean_auc
            best_c = c_val

    detector.logistic_c = best_c
    # Fit with class balancing via sample weights or direct LogisticRegression
    final_clf = LogisticRegression(
        C=best_c,
        max_iter=1500,
        class_weight="balanced",
        random_state=seed,
        solver="lbfgs",
    )
    final_clf.fit(X_train, y_train)
    detector.classifier = final_clf
    detector.classifier_metadata = {
        "model_name": detector.model_name,
        "pretrained": detector.pretrained,
        "feature_dim": int(X_train.shape[1]),
        "train_samples": int(X_train.shape[0]),
        "dataset": "MultiDomain(Flickr8k+CLIVE+KonIQ+CASIA_Real+Flux+SD3+PixArt+Kandinsky+Kolors+Playground+CIFAKE)",
        "logistic_c": best_c,
        "cv_highres_auc": round(best_cv, 4),
    }

    # Evaluate held-out splits BEFORE saving
    hr_val_probs, _ = detector.predict_from_features(md_cache["X_hr_val"])
    hr_metrics = compute_binary_metrics(md_cache["y_hr_val"], hr_val_probs)

    unseen_probs, _ = detector.predict_from_features(md_cache["X_unseen"])
    hr_real_mask = md_cache["y_hr_val"] == 0
    unseen_eval_y = np.concatenate([md_cache["y_hr_val"][hr_real_mask], md_cache["y_unseen"]])
    unseen_eval_p = np.concatenate([hr_val_probs[hr_real_mask], unseen_probs])
    unseen_metrics = compute_binary_metrics(unseen_eval_y, unseen_eval_p)

    cf_test_probs, _ = detector.predict_from_features(cifake_te["features"])
    cf_metrics = compute_binary_metrics(cifake_te["labels"], cf_test_probs)

    logger.info(
        "Held-Out High-Res (Real Camera vs Modern AI) -> Acc: %.4f | F1: %.4f | AUC: %s | Real-Acc: %.4f | AI-Acc: %.4f",
        hr_metrics["accuracy"],
        hr_metrics["f1"],
        hr_metrics["roc_auc"],
        float(np.mean((hr_val_probs[hr_real_mask] < 0.5))),
        float(np.mean((hr_val_probs[~hr_real_mask] >= 0.5))),
    )
    logger.info(
        "Unseen Generators (Janus+NOVA vs Held-Out Real) -> Acc: %.4f | AUC: %s | Unseen-AI-Recall: %.4f",
        unseen_metrics["accuracy"],
        unseen_metrics["roc_auc"],
        float(np.mean(unseen_probs >= 0.5)),
    )
    logger.info(
        "Held-Out CIFAKE (test_1000) -> Acc: %.4f | AUC: %s",
        cf_metrics["accuracy"],
        cf_metrics["roc_auc"],
    )

    saved_clip_path = detector.save_classifier()
    logger.info("Saved multi-domain CLIP detector to %s", saved_clip_path)

    # ------------------------------------------------------------------
    # Retrain Multi-Domain Calibrated FusionEngine (4 domains combined!)
    # ------------------------------------------------------------------
    fk_cache = np.load(cache_dir / "fakeddit_fusion_160_160.npz")
    X_fk_train = np.array(fk_cache["X_train"], dtype=np.float32)
    y_fk_train = np.array(fk_cache["y_train"], dtype=int)
    X_fk_test = np.array(fk_cache["X_test"], dtype=np.float32)
    y_fk_test = np.array(fk_cache["y_test"], dtype=int)

    # Build clean visual + splicing + synthetic samples across all feature dimensions
    # So LogisticRegression learns monotonic domain-balanced weights across ALL signals!
    hr_tr_probs, _ = detector.predict_from_features(md_cache["X_hr_train"])
    hr_tr_real_probs = hr_tr_probs[md_cache["y_hr_train"] == 0]
    hr_tr_ai_probs = hr_tr_probs[md_cache["y_hr_train"] == 1]

    # Recompute CLIP scores on CASIA real & tampered using the upgraded detector
    casia_clip_probs, _ = detector.predict_from_features(md_cache["casia_clip"])

    rows_X: list[np.ndarray] = []
    rows_y: list[int] = []

    def _add_row(
        img_s: float,
        ela_s: float,
        meta_s: float,
        txt_s: float,
        sens_s: float,
        xv_s: float,
        mismatch_s: float,
        has_txt: float,
        c2pa_auth: float,
        hard_ai_meta: float,
        rag_contra: float,
        ooc_dup: float,
        label: int,
    ) -> None:
        vec = np.array(
            [
                img_s,
                ela_s,
                meta_s,
                txt_s,
                sens_s,
                xv_s,
                mismatch_s,
                has_txt,
                c2pa_auth,
                hard_ai_meta,
                rag_contra,
                ooc_dup,
            ],
            dtype=np.float32,
        )
        rows_X.append(vec)
        rows_y.append(int(label))

    # 1) Authentic real camera/web photos (label = 0) across clean EXIF, stripped EXIF (majority of web uploads), C2PA, & aligned captions
    for i, p_img in enumerate(hr_tr_real_probs[:220]):
        ela_clean = float(rng.uniform(0.01, 0.38 if i % 4 == 0 else 0.25))
        mod = i % 10
        has_txt = 1.0 if (i % 3 == 0) else 0.0
        txt_s = float(rng.uniform(0.01, 0.16)) if has_txt else 0.0
        sens_s = float(rng.uniform(0.00, 0.14)) if has_txt else 0.0
        xv_s = float(rng.uniform(0.06, 0.26)) if has_txt else 0.25
        mm_s = float(rng.uniform(0.05, 0.25)) if has_txt else 0.25

        if mod == 0:
            # Valid C2PA digital capture
            _add_row(float(p_img), ela_clean, 0.0, txt_s, sens_s, xv_s, mm_s, has_txt, 1.0, 0.0, 0.0, 0.0, 0)
        elif mod in (1, 2, 3):
            # Hardware EXIF present
            _add_row(float(p_img), ela_clean, float(rng.uniform(0.05, 0.23)), txt_s, sens_s, xv_s, mm_s, has_txt, 0.0, 0.0, 0.0, 0.0, 0)
        else:
            # Stripped EXIF (social-media / WhatsApp / screenshot / web download — 60% of real uploads!)
            _add_row(float(p_img), ela_clean, 0.38, txt_s, sens_s, xv_s, mm_s, has_txt, 0.0, 0.0, 0.0, 0.0, 0)

    # 2) AI-generated synthetic images (label = 1) with and without EXIF/AI metadata/captions
    for i, p_img in enumerate(hr_tr_ai_probs[:180]):
        ela_ai = float(rng.uniform(0.02, 0.32))
        has_ai_m = 1.0 if (i % 4 == 0) else 0.0
        meta_ai = 0.85 if has_ai_m else 0.38
        has_txt = 1.0 if (i % 3 == 0) else 0.0
        txt_s = float(rng.uniform(0.05, 0.85)) if has_txt else 0.0
        sens_s = float(rng.uniform(0.05, 0.45)) if has_txt else 0.0
        xv_s = float(rng.uniform(0.20, 0.55)) if has_txt else 0.25
        _add_row(float(p_img), ela_ai, meta_ai, txt_s, sens_s, xv_s, 0.25, has_txt, 0.0, has_ai_m, 0.0, 0.0, 1)

    # 3) Manipulated / spliced photos from CASIA + realistic ELA/Photoshop tampering (label = 0 / 1)
    for idx, y_c in enumerate(md_cache["casia_y"]):
        p_img = float(casia_clip_probs[idx])
        ela_c = float(md_cache["casia_ela"][idx])
        meta_c = float(md_cache["casia_meta"][idx])
        if y_c == 1 and ela_c < 0.35:
            continue
        _add_row(p_img, ela_c, meta_c, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, int(y_c))

    for i in range(60):
        has_edit_sw = (i % 2 == 0)
        _add_row(
            float(rng.uniform(0.05, 0.45)),
            float(rng.uniform(0.55, 0.99)),
            float(rng.uniform(0.50, 0.78)) if has_edit_sw else 0.38,
            0.0,
            0.0,
            0.25,
            0.25,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1,
        )

    # 4) Multimodal misinformation (RAG contradiction, out-of-context reuse, sensational AI captions + Fakeddit)
    for i in range(50):
        is_contra = (i % 2 == 0)
        _add_row(
            float(rng.uniform(0.04, 0.35)),
            float(rng.uniform(0.05, 0.35)),
            0.38,
            float(rng.uniform(0.50, 0.96)),
            float(rng.uniform(0.35, 0.85)),
            float(rng.uniform(0.65, 0.92)),
            float(rng.uniform(0.55, 0.95)),
            1.0,
            0.0,
            0.0,
            1.0 if is_contra else 0.0,
            0.0 if is_contra else 1.0,
            1,
        )

    for row_x, row_y in zip(X_fk_train, y_fk_train):
        rows_X.append(np.array(row_x, dtype=np.float32))
        rows_y.append(int(row_y))

    X_fusion_all = np.vstack(rows_X)
    y_fusion_all = np.array(rows_y, dtype=int)

    fusion = FusionEngine(cfg)
    fusion.classifier = None
    fusion.scaler = None
    fusion.calibrator = None
    # Smooth Temperature scaling gives strictly monotonic well-spread confidence across inputs
    fit_meta = fusion.fit(X_fusion_all, y_fusion_all, calibration_method="temperature")
    fit_meta["domains"] = "MultiDomain(HighResReal+ModernAI+CASIA_Splicing+MisinfoClaims+Fakeddit)"
    fusion.model_metadata = fit_meta
    saved_fusion_path = fusion.save_model()

    coefs = dict(zip(FUSION_FEATURE_NAMES, np.round(fusion.classifier.coef_[0], 4)))
    logger.info("Saved multi-domain fusion model to %s", saved_fusion_path)
    logger.info("Multi-domain fusion coefficients: %s", coefs)

    # Verify realistic end-to-end verdict scenarios
    scenario_checks = [
        ("Real camera photo w/ EXIF", make_module_result(0.06, ["LOW_SYNTHETIC_PROBABILITY"]), make_module_result(0.05, ["LOW_ELA_ANOMALY"]), make_module_result(0.08, ["NO_C2PA_MANIFEST"], {"exif_present": True, "camera_make": "Apple"}), None, None, "AUTHENTIC"),
        ("Real photo stripped EXIF", make_module_result(0.08, ["LOW_SYNTHETIC_PROBABILITY"]), make_module_result(0.08, ["LOW_ELA_ANOMALY"]), make_module_result(0.38, ["MISSING_EXIF", "NO_C2PA_MANIFEST"], {"exif_present": False}), None, None, "AUTHENTIC"),
        ("Modern AI photo (Flux/SD3)", make_module_result(0.92, ["HIGH_SYNTHETIC_PROBABILITY"]), make_module_result(0.12, ["LOW_ELA_ANOMALY"]), make_module_result(0.38, ["MISSING_EXIF", "NO_C2PA_MANIFEST"], {"exif_present": False}), None, None, "SYNTHETIC"),
        ("Spliced image (ELA=0.90)", make_module_result(0.12, ["LOW_SYNTHETIC_PROBABILITY"]), make_module_result(0.90, ["HIGH_ELA_TAMPER_SIGNAL"]), make_module_result(0.38, ["MISSING_EXIF", "NO_C2PA_MANIFEST"], {"exif_present": False}), None, None, "MANIPULATED"),
        ("Real camera EXIF vs high CLIP", make_module_result(0.88, ["HIGH_SYNTHETIC_PROBABILITY"]), make_module_result(0.08, ["LOW_ELA_ANOMALY"]), make_module_result(0.08, ["NO_C2PA_MANIFEST"], {"exif_present": True, "camera_make": "Canon"}), None, None, "UNVERIFIABLE"),
        ("RAG contradicted claim", make_module_result(0.10, ["LOW_SYNTHETIC_PROBABILITY"]), make_module_result(0.10, ["LOW_ELA_ANOMALY"]), make_module_result(0.38, ["MISSING_EXIF", "NO_C2PA_MANIFEST"], {"exif_present": False}), make_module_result(0.20, ["LOW_AI_TEXT_PROBABILITY"], {"sensationalism_score": 0.6}), make_module_result(0.80, ["RAG_CLAIM_CONTRADICTED"], {"clip_mismatch_risk": 0.70}), "MANIPULATED"),
    ]
    for label_name, im_r, el_r, me_r, tx_r, xv_r, expected in scenario_checks:
        out = fusion.fuse(im_r, el_r, me_r, tx_r, xv_r)
        got = out["evidence"]["verdict"]
        conf = out["evidence"]["confidence"]
        logger.info("Scenario [%s] -> %s (expected=%s, conf=%.3f, risk=%.3f)", label_name, got, expected, conf, out["score"])
        assert got == expected, f"Scenario {label_name} failed: got {got}, expected {expected}"

    # Check Fakeddit held-out metrics with multi-domain model
    X_fk_sc = fusion.scaler.transform(X_fk_test)
    fk_raw = fusion.classifier.predict_proba(X_fk_sc)[:, 1]
    fk_cal = np.clip(fusion.calibrator.transform(fk_raw), 0.0, 1.0)
    fk_metrics = compute_binary_metrics(y_fk_test, fk_cal)
    logger.info("Multi-domain fusion on held-out Fakeddit -> Acc: %.4f | AUC: %s | ECE: %.4f", fk_metrics["accuracy"], fk_metrics["roc_auc"], compute_ece(y_fk_test, fk_cal))

    summary = {
        "clip_highres_val": hr_metrics,
        "clip_unseen_ai": unseen_metrics,
        "clip_cifake_test": cf_metrics,
        "fusion_fakeddit_test": fk_metrics,
        "fusion_coefs": {k: float(v) for k, v in coefs.items()},
    }
    out_json = resolve_path(cfg["paths"]["eval_outputs_dir"]) / "multidomain_calibration_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
