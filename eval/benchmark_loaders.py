"""Lightweight benchmark dataset loaders for Phase 8 evaluation.

Supports CPU-friendly stratified sampling across:
- CIFAKE (dragonintelligence/CIFAKE-image-dataset)
- DFBench unseen generators (IntMeGroup/DFBench via HTTP Range zip streaming)
- CASIA v2 image manipulation (KhangTruong/Casia-v2.0 via HF Dataset Viewer API)
- HC3 AI-vs-Human text (Hello-SimpleAI/HC3)
- LIAR2 fact-checking statements (chengxuphd/liar2)
- Fakeddit multimodal posts (ams-99/fakeddit_9k via HTTP Range zip streaming)
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from datasets import load_dataset
from huggingface_hub import hf_hub_download, hf_hub_url
from PIL import Image

logger = logging.getLogger("eval.datasets")


class HTTPRangeFile(io.RawIOBase):
    """Buffered seekable file-like object over HTTP byte-range GETs."""

    def __init__(self, url: str, timeout: float = 25.0, buffer_bytes: int = 524288) -> None:
        self.url = url
        self.timeout = timeout
        self.buffer_bytes = buffer_bytes
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=timeout)
        head.raise_for_status()
        self.final_url = head.url
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self._buf_start = 0
        self._buf = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        want = (self.size - self.pos) if n < 0 else min(n, self.size - self.pos)

        buf_end = self._buf_start + len(self._buf)
        if self._buf_start <= self.pos and (self.pos + want) <= buf_end:
            rel = self.pos - self._buf_start
            self.pos += want
            return self._buf[rel : rel + want]

        fetch_size = max(want, self.buffer_bytes)
        end = min(self.size - 1, self.pos + fetch_size - 1)
        resp = self.session.get(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        self._buf_start = self.pos
        self._buf = resp.content
        out = self._buf[:want]
        self.pos += len(out)
        return out

    def close(self) -> None:
        self.session.close()
        super().close()


@dataclass
class ImageEvalSample:
    image: Image.Image
    label: int
    source: str
    raw_bytes: bytes | None = None


@dataclass
class MultimodalEvalSample:
    image: Image.Image
    caption: str
    label: int
    six_way_label: int
    raw_bytes: bytes | None = None


def load_cifake_test_sample(
    n_samples: int = 240,
    seed: int = 42,
    dataset_id: str = "dragonintelligence/CIFAKE-image-dataset",
) -> list[ImageEvalSample]:
    """Load a balanced sample from the CIFAKE test split (0=REAL, 1=FAKE)."""
    ds = load_dataset(dataset_id, split="test")
    names = [str(n).strip().upper() for n in ds.features["label"].names]
    fake_id = names.index("FAKE")
    real_id = names.index("REAL")

    rng = np.random.default_rng(seed)
    labels = np.array(ds["label"])
    real_idx = rng.choice(np.where(labels == real_id)[0], size=n_samples // 2, replace=False)
    fake_idx = rng.choice(np.where(labels == fake_id)[0], size=n_samples // 2, replace=False)

    samples: list[ImageEvalSample] = []
    for idx in real_idx:
        samples.append(ImageEvalSample(image=ds[int(idx)]["image"].convert("RGB"), label=0, source="CIFAKE_REAL"))
    for idx in fake_idx:
        samples.append(ImageEvalSample(image=ds[int(idx)]["image"].convert("RGB"), label=1, source="CIFAKE_SDv1.4"))
    return samples


def _sample_images_from_hf_zip(
    dataset_id: str,
    zip_filename: str,
    n_images: int,
    label: int,
    source_name: str,
    seed: int,
) -> list[ImageEvalSample]:
    """Read ``n_images`` cleanly from a remote HF zip archive using HTTP Range requests."""
    url = hf_hub_url(dataset_id, zip_filename, repo_type="dataset")
    rng = np.random.default_rng(seed)
    samples: list[ImageEvalSample] = []

    with HTTPRangeFile(url) as rf, zipfile.ZipFile(rf) as zf:
        valid_names = [
            name
            for name in zf.namelist()
            if not name.endswith("/")
            and "__MACOSX" not in name
            and name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        chosen = rng.choice(valid_names, size=min(n_images * 2, len(valid_names)), replace=False)
        chosen_sorted = sorted(chosen.tolist(), key=lambda n: zf.getinfo(str(n)).header_offset)
        for name in chosen_sorted:
            if len(samples) >= n_images:
                break
            try:
                raw = zf.read(str(name))
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = im.convert("RGB")
                    rgb.load()
                samples.append(ImageEvalSample(image=rgb, label=label, source=source_name, raw_bytes=raw))
            except Exception:
                continue
    return samples


def load_dfbench_unseen_sample(
    per_generator: int = 30,
    seed: int = 42,
    dataset_id: str = "IntMeGroup/DFBench",
) -> list[ImageEvalSample]:
    """Load unseen modern generator images + real natural photos from DFBench."""
    generators = [
        ("Flux.1-dev", "ali_flux_dev_000001-040000.zip"),
        ("SD3.5-Large", "sd3_5_large_000001-040000.zip"),
        ("Kandinsky-3", "Kandinsky-3_000001-040000.zip"),
        ("Playground", "Playground_000001-040000.zip"),
        ("Kolors", "Kolors_000001-040000.zip"),
    ]
    samples: list[ImageEvalSample] = []
    for idx, (gen_name, zname) in enumerate(generators):
        logger.info("Sampling %d images from DFBench generator %s...", per_generator, gen_name)
        samples.extend(
            _sample_images_from_hf_zip(
                dataset_id=dataset_id,
                zip_filename=zname,
                n_images=per_generator,
                label=1,
                source_name=gen_name,
                seed=seed + idx + 1,
            )
        )

    n_real = len(samples)
    logger.info("Sampling %d real photos from DFBench Flick8kimg.zip...", n_real)
    samples.extend(
        _sample_images_from_hf_zip(
            dataset_id=dataset_id,
            zip_filename="Flick8kimg.zip",
            n_images=n_real,
            label=0,
            source_name="Flickr8k_REAL",
            seed=seed + 99,
        )
    )
    return samples


def load_casia_v2_sample(
    per_class: int = 80,
    seed: int = 42,
    dataset_id: str = "KhangTruong/Casia-v2.0",
) -> list[ImageEvalSample]:
    """Load balanced authentic vs manipulated images from CASIA v2 via HF Viewer API."""
    rng = np.random.default_rng(seed)
    session = requests.Session()
    samples: list[ImageEvalSample] = []

    def fetch_window(offset: int, length: int) -> list[dict[str, Any]]:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset_id}&config=default&split=cross_test&offset={offset}&length={length}"
        )
        for attempt in range(3):
            try:
                resp = session.get(url, timeout=35)
                resp.raise_for_status()
                return resp.json().get("rows", [])
            except Exception as exc:
                logger.warning("CASIA window fetch attempt %d failed (%s)", attempt + 1, exc)
        return []

    # Authentic CASIA v2 sits in offsets 0..7400; tampered sits in 7600..12400
    auth_offsets = rng.choice(np.arange(0, 7000, 150), size=2, replace=False)
    tamp_offsets = rng.choice(np.arange(7700, 12100, 150), size=2, replace=False)

    auth_rows: list[dict[str, Any]] = []
    for off in auth_offsets:
        auth_rows.extend(fetch_window(int(off), 100))
    tamp_rows: list[dict[str, Any]] = []
    for off in tamp_offsets:
        tamp_rows.extend(fetch_window(int(off), 100))

    rng.shuffle(auth_rows)
    rng.shuffle(tamp_rows)

    def _fetch_one(row: dict[str, Any], want_tampered: bool) -> ImageEvalSample | None:
        try:
            mk_bytes = requests.get(row["row"]["mask"]["src"], timeout=15).content
            mk = np.array(Image.open(io.BytesIO(mk_bytes)))
            is_tampered = bool(mk.max() > 0)
            if is_tampered != want_tampered:
                return None
            im_bytes = requests.get(row["row"]["image"]["src"], timeout=15).content
            with Image.open(io.BytesIO(im_bytes)) as im:
                rgb = im.convert("RGB")
                rgb.load()
            return ImageEvalSample(
                image=rgb,
                label=1 if want_tampered else 0,
                source="CASIAv2_Tampered" if want_tampered else "CASIAv2_Authentic",
                raw_bytes=im_bytes,
            )
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        auth_candidates = list(pool.map(lambda r: _fetch_one(r, False), auth_rows[: per_class * 2]))
        tamp_candidates = list(pool.map(lambda r: _fetch_one(r, True), tamp_rows[: per_class * 2]))

    samples.extend([s for s in auth_candidates if s is not None][:per_class])
    samples.extend([s for s in tamp_candidates if s is not None][:per_class])

    session.close()
    return samples


def load_hc3_sample(
    per_class: int = 150,
    seed: int = 42,
    dataset_id: str = "Hello-SimpleAI/HC3",
) -> tuple[list[str], np.ndarray]:
    """Load balanced Human (0) vs ChatGPT (1) answers from HC3."""
    rng = np.random.default_rng(seed)
    human_texts: list[str] = []
    ai_texts: list[str] = []

    for fname in ("open_qa.jsonl", "finance.jsonl"):
        p = hf_hub_download(dataset_id, fname, repo_type="dataset")
        with open(p, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for ans in row.get("human_answers", [])[:1]:
                    if ans and len(ans.split()) >= 12:
                        human_texts.append(ans.strip())
                for ans in row.get("chatgpt_answers", [])[:1]:
                    if ans and len(ans.split()) >= 12:
                        ai_texts.append(ans.strip())

    h_idx = rng.choice(len(human_texts), size=min(per_class, len(human_texts)), replace=False)
    a_idx = rng.choice(len(ai_texts), size=min(per_class, len(ai_texts)), replace=False)

    texts = [human_texts[int(i)] for i in h_idx] + [ai_texts[int(i)] for i in a_idx]
    labels = np.array([0] * len(h_idx) + [1] * len(a_idx), dtype=int)
    return texts, labels


def load_liar2_sample(
    per_class: int = 100,
    seed: int = 42,
    dataset_id: str = "chengxuphd/liar2",
) -> tuple[list[str], np.ndarray]:
    """Load balanced True (4,5 -> 0) vs False (0,1 -> 1) claims from LIAR2 test.csv."""
    p = hf_hub_download(dataset_id, "test.csv", repo_type="dataset")
    df = pd.read_csv(p).dropna(subset=["statement", "label"])

    true_df = df[df["label"].isin([4, 5])].sample(n=per_class, random_state=seed)
    false_df = df[df["label"].isin([0, 1])].sample(n=per_class, random_state=seed)

    texts = true_df["statement"].astype(str).tolist() + false_df["statement"].astype(str).tolist()
    labels = np.array([0] * len(true_df) + [1] * len(false_df), dtype=int)
    return texts, labels


def load_fakeddit_multimodal(
    n_train: int = 240,
    n_test: int = 240,
    seed: int = 42,
    dataset_id: str = "ams-99/fakeddit_9k",
) -> tuple[list[MultimodalEvalSample], list[MultimodalEvalSample]]:
    """Load balanced Fakeddit multimodal image+caption pairs from train and test splits.

    Binary mapping: ``0`` = True/Authentic (``6_way_label == 0``),
    ``1`` = Inauthentic/Manipulated/Misleading (``6_way_label in {2, 3, 4, 5}``).
    """
    train_csv = pd.read_csv(hf_hub_download(dataset_id, "train_balanced.csv", repo_type="dataset"))
    test_csv = pd.read_csv(hf_hub_download(dataset_id, "test_balanced.csv", repo_type="dataset"))
    zip_local_path = hf_hub_download(dataset_id, "image_cache.zip", repo_type="dataset")

    def sample_df(df: pd.DataFrame, target_n: int, s: int) -> pd.DataFrame:
        df = df.dropna(subset=["text", "image_path", "6_way_label"]).copy()
        auth = df[df["6_way_label"] == 0]
        fake = df[df["6_way_label"].isin([2, 3, 4, 5])]
        half = target_n // 2
        auth_s = auth.sample(n=min(half + 25, len(auth)), random_state=s)
        fake_s = fake.sample(n=min(half + 25, len(fake)), random_state=s)
        return pd.concat([auth_s, fake_s], ignore_index=True)

    tr_df = sample_df(train_csv, n_train, seed)
    te_df = sample_df(test_csv, n_test, seed + 1)

    train_out: list[MultimodalEvalSample] = []
    test_out: list[MultimodalEvalSample] = []

    with zipfile.ZipFile(zip_local_path) as zf:
        zip_map = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}

        def materialize(df: pd.DataFrame, limit_total: int) -> list[MultimodalEvalSample]:
            half_lim = limit_total // 2
            cnt = {0: 0, 1: 0}
            items: list[MultimodalEvalSample] = []
            for _, row in df.iterrows():
                y_bin = 0 if int(row["6_way_label"]) == 0 else 1
                if cnt[y_bin] >= half_lim:
                    continue
                fname = Path(str(row["image_path"])).name
                zname = zip_map.get(fname)
                if not zname:
                    continue
                try:
                    raw = zf.read(zname)
                    with Image.open(io.BytesIO(raw)) as im:
                        rgb = im.convert("RGB")
                        rgb.load()
                    items.append(
                        MultimodalEvalSample(
                            image=rgb,
                            caption=str(row["text"]).strip(),
                            label=y_bin,
                            six_way_label=int(row["6_way_label"]),
                            raw_bytes=raw,
                        )
                    )
                    cnt[y_bin] += 1
                    if cnt[0] >= half_lim and cnt[1] >= half_lim:
                        break
                except Exception:
                    continue
            return items

        train_out = materialize(tr_df, n_train)
        test_out = materialize(te_df, n_test)

    return train_out, test_out
