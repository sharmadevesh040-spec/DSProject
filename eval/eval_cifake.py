"""Phase 1 training & evaluation of the CLIP UniversalFakeDetect baseline on CIFAKE.

Loads the CIFAKE dataset (Hugging Face ``dragonintelligence/CIFAKE-image-dataset``),
extracts frozen CLIP visual features (cached to disk for fast iteration), trains
an L2-regularized logistic probe on the training split, tunes regularization C on
a stratified validation split, and reports full metrics + plots on the test split.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit

# Ensure project root is importable whether invoked as `python eval/eval_cifake.py`
# or `python -m eval.eval_cifake`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (
    compute_binary_metrics,
    save_confusion_matrix_plot,
    save_metrics_json,
    save_roc_and_calibration_plot,
)
from modules.config import load_config, resolve_path
from modules.image_detector import CLIPImageDetector, detect_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("eval_cifake")


def _build_label_mapper(label_feature: Any) -> dict[int, int]:
    """Map dataset class IDs to standardized binary targets (0=REAL, 1=FAKE/SYNTHETIC)."""
    if not hasattr(label_feature, "names"):
        # Fallback if label is already integer 0/1; warn explicitly.
        logger.warning("Dataset label feature has no ClassLabel names; assuming 0=REAL, 1=FAKE.")
        return {0: 0, 1: 1}

    names = [str(n).strip().upper() for n in label_feature.names]
    mapping: dict[int, int] = {}
    for idx, name in enumerate(names):
        if name in {"FAKE", "SYNTHETIC", "AI", "GENERATED"}:
            mapping[idx] = 1
        elif name in {"REAL", "AUTHENTIC", "NATURAL"}:
            mapping[idx] = 0
        else:
            raise ValueError(f"Unrecognized CIFAKE label name: {name!r}")
    logger.info("Resolved CIFAKE label mapping (original -> binary synthetic=1): %s (%s)", mapping, names)
    return mapping


def _stratified_subset_indices(
    labels: np.ndarray,
    max_samples: int | None,
    seed: int,
) -> np.ndarray:
    """Return deterministic stratified indices up to ``max_samples``."""
    n_total = len(labels)
    if max_samples is None or max_samples <= 0 or max_samples >= n_total:
        return np.arange(n_total, dtype=int)

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=int(max_samples),
        random_state=seed,
    )
    selected_idx, _ = next(splitter.split(np.zeros(n_total), labels))
    return np.sort(selected_idx)


def _load_or_extract_split_features(
    detector: CLIPImageDetector,
    hf_split: Any,
    indices: np.ndarray,
    mapped_labels: np.ndarray,
    cache_path: Path,
    use_cache: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached CLIP embeddings if matching, otherwise extract and cache them."""
    if use_cache and cache_path.exists():
        cached = np.load(cache_path)
        if (
            len(cached["labels"]) == len(indices)
            and np.array_equal(cached["indices"], indices)
        ):
            logger.info("Loaded cached CLIP embeddings from %s (%s)", cache_path, cached["features"].shape)
            return cached["features"].astype(np.float32), cached["labels"].astype(int)

    logger.info("Extracting CLIP features for %d images (device=%s)...", len(indices), detector.device)
    t0 = time.perf_counter()
    subset = hf_split.select(indices.tolist())
    images = [row["image"] for row in subset]
    features = detector.extract_features(images)
    labels = mapped_labels[indices]
    elapsed = time.perf_counter() - t0
    logger.info(
        "Extracted %s features in %.2fs (%.1f img/s)",
        features.shape,
        elapsed,
        len(indices) / max(elapsed, 1e-6),
    )

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, features=features, labels=labels, indices=indices)
        logger.info("Saved cached embeddings to %s", cache_path)

    return features, labels


def run_cifake_evaluation(
    config_path: str | Path | None = None,
    full_dataset: bool = False,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Train and evaluate the Phase 1 CLIP baseline on CIFAKE."""
    cfg = load_config(config_path)
    if device_override:
        cfg.setdefault("runtime", {})["device"] = device_override

    seed = int(cfg.get("project", {}).get("random_seed", 42))
    cifake_cfg = cfg.get("evaluation", {}).get("cifake", {})
    dataset_id = cifake_cfg.get("hf_dataset_id", "dragonintelligence/CIFAKE-image-dataset")
    max_train = None if full_dataset else cifake_cfg.get("max_train_samples", 4000)
    max_test = None if full_dataset else cifake_cfg.get("max_test_samples", 1000)
    val_split = float(cifake_cfg.get("val_split", 0.15))
    use_cache = bool(cifake_cfg.get("cache_embeddings", True))

    cache_dir = resolve_path(cfg.get("paths", {}).get("cache_dir", "data/cache"))
    out_dir = resolve_path(cfg.get("paths", {}).get("eval_outputs_dir", "eval/outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset %s...", dataset_id)
    ds = load_dataset(dataset_id)
    label_map = _build_label_mapper(ds["train"].features["label"])

    raw_train_labels = np.array([label_map[int(x)] for x in ds["train"]["label"]], dtype=int)
    raw_test_labels = np.array([label_map[int(x)] for x in ds["test"]["label"]], dtype=int)

    train_idx = _stratified_subset_indices(raw_train_labels, max_train, seed)
    test_idx = _stratified_subset_indices(raw_test_labels, max_test, seed)

    detector = CLIPImageDetector(cfg)
    model_tag = f"{detector.model_name}_{detector.pretrained}".replace("/", "-")

    x_train_all, y_train_all = _load_or_extract_split_features(
        detector=detector,
        hf_split=ds["train"],
        indices=train_idx,
        mapped_labels=raw_train_labels,
        cache_path=cache_dir / f"cifake_{model_tag}_train_{len(train_idx)}.npz",
        use_cache=use_cache,
    )
    x_test, y_test = _load_or_extract_split_features(
        detector=detector,
        hf_split=ds["test"],
        indices=test_idx,
        mapped_labels=raw_test_labels,
        cache_path=cache_dir / f"cifake_{model_tag}_test_{len(test_idx)}.npz",
        use_cache=use_cache,
    )

    # Validation split for C regularization tuning (never touching test split)
    val_splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
    tr_sub, val_sub = next(val_splitter.split(x_train_all, y_train_all))

    c_candidates = [0.1, 1.0, 5.0, 10.0]
    best_c = float(cfg.get("image_detector", {}).get("logistic_c", 1.0))
    best_val_auc = -1.0
    val_results: dict[str, dict[str, Any]] = {}

    for c_val in c_candidates:
        detector.logistic_c = c_val
        detector.fit(x_train_all[tr_sub], y_train_all[tr_sub], dataset_name="CIFAKE_val")
        val_probs, _ = detector.predict_from_features(x_train_all[val_sub])
        metrics_c = compute_binary_metrics(y_train_all[val_sub], val_probs)
        val_results[f"C={c_val}"] = metrics_c
        auc = metrics_c["roc_auc"] or 0.0
        if auc > best_val_auc:
            best_val_auc = auc
            best_c = c_val

    logger.info("Selected best C=%.2f on validation split (ROC-AUC=%.4f)", best_c, best_val_auc)

    # Refit final Phase 1 probe on the full selected training set
    detector.logistic_c = best_c
    detector.fit(x_train_all, y_train_all, dataset_name="CIFAKE")
    saved_clf_path = detector.save_classifier()
    logger.info("Saved trained CLIP probe to %s", saved_clf_path)

    # Evaluate on held-out CIFAKE test split
    test_probs, _ = detector.predict_from_features(x_test)
    test_metrics = compute_binary_metrics(y_test, test_probs)

    # End-to-end single-image contract smoke verification using saved artifact
    sample_row = ds["test"][int(test_idx[0])]
    sample_res = detect_image(sample_row["image"], config=cfg)
    sample_true_label = "synthetic" if label_map[int(sample_row["label"])] == 1 else "authentic"

    cm_plot = save_confusion_matrix_plot(
        test_metrics["confusion_matrix"]["matrix"],
        out_dir / "phase1_cifake_confusion_matrix.png",
        title=f"CIFAKE Test Confusion Matrix ({detector.model_name})",
    )
    roc_cal_plot = save_roc_and_calibration_plot(
        y_test,
        test_probs,
        out_dir / "phase1_cifake_roc_calibration.png",
        title_prefix=f"CIFAKE ({detector.model_name})",
    )

    report = {
        "phase": "Phase 1 — CLIP Image Detector Baseline (CIFAKE)",
        "dataset": dataset_id,
        "backbone": f"{detector.model_name} ({detector.pretrained})",
        "device": detector.device,
        "train_samples": int(len(y_train_all)),
        "test_samples": int(len(y_test)),
        "selected_logistic_c": best_c,
        "validation_sweep": val_results,
        "test_metrics": test_metrics,
        "classifier_artifact": str(saved_clf_path),
        "plots": {
            "confusion_matrix": str(cm_plot),
            "roc_and_calibration": str(roc_cal_plot),
        },
        "smoke_check": {
            "true_label": sample_true_label,
            "module_result": sample_res,
        },
    }

    metrics_path = save_metrics_json(report, out_dir / "phase1_cifake_metrics.json")
    logger.info("Saved evaluation report to %s", metrics_path)
    logger.info(
        "CIFAKE Test Results -> Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f | ROC-AUC: %.4f | ECE: %.4f",
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
        test_metrics["roc_auc"],
        test_metrics["ece"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Phase 1 CLIP baseline on CIFAKE.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml override.")
    parser.add_argument("--full", action="store_true", help="Evaluate on full CIFAKE dataset (100k train / 20k test).")
    parser.add_argument("--device", type=str, default=None, help="Override runtime device (cpu, cuda, auto).")
    args = parser.parse_args()

    run_cifake_evaluation(
        config_path=args.config,
        full_dataset=args.full,
        device_override=args.device,
    )


if __name__ == "__main__":
    main()
