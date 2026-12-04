"""Multimodal cross-verification module.

Combines four complementary consistency checks and returns ``{score, flags, evidence}``:
1. CLIP image-caption semantic similarity (reusing the cached Phase 1 CLIP model).
2. FAISS near-duplicate reference image lookup over CLIP visual embeddings.
3. Claim extraction (reusing Phase 3 ``ClaimExtractor``).
4. RAG fact-check retrieval over a curated trusted-source knowledge base using
   ``sentence-transformers/all-MiniLM-L6-v2`` + FAISS (plus optional Google Fact
   Check API if configured in ``.env``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import requests
from PIL import Image
from sentence_transformers import SentenceTransformer

from modules.claim_extractor import ClaimExtractor
from modules.config import get_env_var, load_config, resolve_device, resolve_path
from modules.image_detector import CLIPImageDetector, get_image_detector
from modules.llm_client import LLMClient
from modules.schema import ModuleResult, make_module_result

logger = logging.getLogger(__name__)

ImageInput = str | Path | Image.Image

_NEGATION_TOKENS = {"no", "not", "never", "fake", "false", "hoax", "debunked", "fabricated", "neither", "none"}
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")

_RAG_JUDGE_SYSTEM = (
    "You are a factual verification assistant. Given a claim and retrieved "
    "trusted-source evidence passages, determine whether the evidence SUPPORTS, "
    "CONTRADICTS, or is INSUFFICIENT to judge the claim. Note that if an evidence "
    "passage states that a viral claim or image is AI-generated/debunked/false and "
    "the user claim asserts that viral story as real, the stance is CONTRADICTS. "
    'Return valid JSON with exact keys: "stance" ("SUPPORTS" | "CONTRADICTS" | "INSUFFICIENT"), '
    '"rationale" (1 concise sentence), and "cited_id" (string or null).'
)


class KnowledgeBaseRAG:
    """FAISS-backed dense retriever over curated trusted-source passages."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_config()
        cv_cfg = self.config.get("crossverify", {})
        runtime_cfg = self.config.get("runtime", {})

        self.embedding_model_name: str = cv_cfg.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.device: str = resolve_device(runtime_cfg.get("device", "cpu"))
        self.kb_path: Path = resolve_path(
            cv_cfg.get("kb_path", "data/knowledge_base/trusted_facts.json")
        )
        self.index_path: Path = resolve_path(
            cv_cfg.get("faiss_kb_index_path", "data/artifacts/faiss_kb_index.index")
        )
        self.meta_path: Path = resolve_path(
            cv_cfg.get("faiss_kb_meta_path", "data/artifacts/faiss_kb_meta.json")
        )
        self.top_k: int = int(cv_cfg.get("faiss_top_k", 5))

        self._encoder: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._records: list[dict[str, Any]] = []

    def _ensure_encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            logger.info("Loading sentence encoder %s on %s", self.embedding_model_name, self.device)
            self._encoder = SentenceTransformer(self.embedding_model_name, device=self.device)
        return self._encoder

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        encoder = self._ensure_encoder()
        embs = encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embs, dtype=np.float32)

    def _kb_digest(self, raw_bytes: bytes) -> str:
        return hashlib.sha256(raw_bytes).hexdigest()[:16]

    def ensure_index(self) -> None:
        """Load cached KB FAISS index or build it from ``kb_path`` if stale/missing."""
        if self._index is not None and self._records:
            return

        if not self.kb_path.exists():
            self._records = []
            self._index = None
            return

        raw_bytes = self.kb_path.read_bytes()
        digest = self._kb_digest(raw_bytes)
        records = json.loads(raw_bytes.decode("utf-8"))

        if self.index_path.exists() and self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if meta.get("kb_digest") == digest and meta.get("model") == self.embedding_model_name:
                    self._index = faiss.read_index(str(self.index_path))
                    self._records = meta.get("records", records)
                    return
            except Exception as exc:
                logger.warning("Rebuilding stale KB FAISS index (%s)", exc)

        texts = [f"[{r.get('source', 'Source')}] {r['text']}" for r in records]
        embs = self.encode_texts(texts)
        dim = int(embs.shape[1]) if embs.size else 384
        index = faiss.IndexFlatIP(dim)
        if embs.size:
            index.add(embs)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.meta_path.write_text(
            json.dumps(
                {
                    "kb_digest": digest,
                    "model": self.embedding_model_name,
                    "records": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._index = index
        self._records = records

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve top-k trusted-source passages ranked by cosine similarity."""
        self.ensure_index()
        if self._index is None or not self._records or not query.strip():
            return []

        k = min(top_k or self.top_k, len(self._records))
        q_emb = self.encode_texts([query])
        scores, indices = self._index.search(q_emb, k)

        hits: list[dict[str, Any]] = []
        for sim, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._records):
                continue
            rec = dict(self._records[int(idx)])
            rec["similarity"] = round(float(sim), 4)
            hits.append(rec)
        return hits


class ImageReferenceIndex:
    """FAISS near-duplicate image lookup index over L2-normalized CLIP embeddings."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        image_detector: CLIPImageDetector | None = None,
    ) -> None:
        self.config = config or load_config()
        cv_cfg = self.config.get("crossverify", {})
        self.index_path: Path = resolve_path(
            cv_cfg.get("faiss_image_index_path", "data/artifacts/faiss_image_index.index")
        )
        self.meta_path: Path = resolve_path(
            cv_cfg.get("faiss_image_meta_path", "data/artifacts/faiss_image_meta.json")
        )
        self._detector = image_detector or get_image_detector(self.config)
        self._index: faiss.IndexFlatIP | None = None
        self._records: list[dict[str, Any]] = []
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                self._index = faiss.read_index(str(self.index_path))
                self._records = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not load image FAISS index (%s)", exc)
                self._index = None
                self._records = []

    def add_references(self, items: list[dict[str, Any]]) -> int:
        """Index reference images with metadata (``image``, ``id``, ``caption``, ``label``, ``source``)."""
        if not items:
            return 0
        images = [item["image"] for item in items]
        feats = self._detector.extract_features(images).astype(np.float32)
        dim = int(feats.shape[1])

        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
        self._index.add(feats)

        for item in items:
            self._records.append(
                {
                    "id": str(item.get("id", f"img_{len(self._records)}")),
                    "caption": str(item.get("caption", "")),
                    "label": str(item.get("label", "unknown")),
                    "source": str(item.get("source", "reference_archive")),
                }
            )

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self._records, indent=2), encoding="utf-8")
        return len(items)

    def search_embedding(
        self,
        img_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Query the image FAISS index with a single L2-normalized CLIP feature vector."""
        if self._index is None or not self._records or self._index.ntotal == 0:
            return []
        vec = np.asarray(img_embedding, dtype=np.float32).reshape(1, -1)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(vec, k)
        matches: list[dict[str, Any]] = []
        for sim, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._records):
                continue
            entry = dict(self._records[int(idx)])
            entry["similarity"] = round(float(sim), 4)
            matches.append(entry)
        return matches


class CrossVerifier:
    """Multimodal cross-verification orchestrating CLIP, FAISS, claims, and RAG."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        image_detector: CLIPImageDetector | None = None,
        rag: KnowledgeBaseRAG | None = None,
        image_index: ImageReferenceIndex | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.config = config or load_config()
        cv_cfg = self.config.get("crossverify", {})

        self.clip_low: float = float(cv_cfg.get("clip_similarity_low", 0.20))
        self.clip_high: float = float(cv_cfg.get("clip_similarity_high", 0.30))
        self.near_dup_threshold: float = float(cv_cfg.get("near_duplicate_threshold", 0.92))
        self.rag_sim_threshold: float = float(cv_cfg.get("rag_similarity_threshold", 0.45))

        self.detector = image_detector or get_image_detector(self.config)
        self.llm = llm_client or LLMClient(self.config)
        self.claim_extractor = ClaimExtractor(self.config, llm_client=self.llm)
        self.rag = rag or KnowledgeBaseRAG(self.config)
        self.image_index = image_index or ImageReferenceIndex(
            self.config, image_detector=self.detector
        )

    def _clip_mismatch_risk(self, similarity: float) -> float:
        """Convert OpenAI CLIP cosine similarity into [0, 1] mismatch risk."""
        if similarity >= self.clip_high:
            return 0.05
        if similarity >= self.clip_low:
            # Smoothly transition from 0.45 at clip_low to 0.05 at clip_high
            frac = (self.clip_high - similarity) / max(self.clip_high - self.clip_low, 1e-6)
            return float(0.05 + 0.40 * frac)
        # Below clip_low, mismatch risk increases sharply toward 1.0
        extra = (self.clip_low - similarity) / 0.10
        return float(min(1.0, 0.45 + 0.55 * extra))

    @staticmethod
    def _query_factcheck_api(query: str) -> list[dict[str, Any]]:
        """Optionally query Google Fact Check Tools API if key is set in .env."""
        api_key = get_env_var("GOOGLE_FACT_CHECK_API_KEY") or ""
        if not api_key or api_key.startswith("your_"):
            return []
        try:
            resp = requests.get(
                "https://factchecktools.googleapis.com/v1alpha1/claims:search",
                params={"query": query, "key": api_key, "pageSize": 3},
                timeout=4.0,
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
            results: list[dict[str, Any]] = []
            for item in payload.get("claims", [])[:3]:
                reviews = item.get("claimReview", [])
                review = reviews[0] if reviews else {}
                results.append(
                    {
                        "source": review.get("publisher", {}).get("name", "FactCheckAPI"),
                        "text": f"{item.get('text', '')} — Rating: {review.get('textualRating', 'Unknown')}",
                        "verdict": str(review.get("textualRating", "unknown")).lower(),
                        "url": review.get("url"),
                        "similarity": 0.75,
                    }
                )
            return results
        except Exception as exc:
            logger.debug("FactCheck API lookup skipped (%s)", exc)
            return []

    def _judge_claim_against_evidence(
        self,
        claim: str,
        hits: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Determine whether retrieved evidence SUPPORTS, CONTRADICTS, or is INSUFFICIENT."""
        relevant = [h for h in hits if float(h.get("similarity", 0.0)) >= self.rag_sim_threshold]
        if not relevant:
            return {
                "claim": claim,
                "stance": "INSUFFICIENT",
                "rationale": "No trusted knowledge-base passage exceeded similarity threshold.",
                "top_hit": hits[0] if hits else None,
            }

        if self.llm.is_available():
            try:
                passages = "\n".join(
                    f"- [{h.get('id', 'ext')}] ({h.get('source', 'KB')}, verdict={h.get('verdict', 'unknown')}): {h['text']}"
                    for h in relevant[:3]
                )
                prompt = f"Claim: {claim}\n\nRetrieved Evidence:\n{passages}"
                judged = self.llm.generate_json(prompt, system_instruction=_RAG_JUDGE_SYSTEM)
                stance = str(judged.get("stance", "INSUFFICIENT")).upper()
                if stance in {"SUPPORTS", "CONTRADICTS", "INSUFFICIENT"}:
                    return {
                        "claim": claim,
                        "stance": stance,
                        "rationale": str(judged.get("rationale", "")),
                        "top_hit": relevant[0],
                    }
            except Exception as exc:
                logger.debug("LLM stance judgment fell back to rule check (%s)", exc)

        # Deterministic stance heuristic when LLM API is unavailable
        top = relevant[0]
        claim_tokens = set(re.findall(r"[a-z]+", claim.lower()))
        top_verdict = str(top.get("verdict", "unknown")).lower()
        claim_has_debunk_framing = bool(claim_tokens & {"fake", "hoax", "ai-generated", "debunked", "fabricated"})

        if top_verdict in {"debunked", "false", "pants-fire"}:
            if claim_has_debunk_framing:
                stance = "SUPPORTS"
                rationale = f"Claim aligns with debunking record from {top.get('source', 'KB')}."
            else:
                stance = "CONTRADICTS"
                rationale = f"Claim asserts a narrative flagged as debunked by {top.get('source', 'KB')}."
            return {"claim": claim, "stance": stance, "rationale": rationale, "top_hit": top}

        # For verified facts: check negation polarity or conflicting numeric figures
        evidence_tokens = set(re.findall(r"[a-z]+", str(top.get("text", "")).lower()))
        claim_neg = bool(claim_tokens & _NEGATION_TOKENS)
        evid_neg = bool(evidence_tokens & _NEGATION_TOKENS)
        claim_nums = set(_NUMBER_RE.findall(claim))
        evid_nums = set(_NUMBER_RE.findall(str(top.get("text", ""))))

        if claim_neg != evid_neg:
            stance = "CONTRADICTS"
            rationale = f"Negation polarity conflicts with verified fact from {top.get('source', 'KB')}."
        elif claim_nums and evid_nums and claim_nums.isdisjoint(evid_nums):
            stance = "CONTRADICTS"
            rationale = (
                f"Numeric values ({sorted(claim_nums)}) conflict with verified record "
                f"({sorted(evid_nums)}) from {top.get('source', 'KB')}."
            )
        else:
            stance = "SUPPORTS"
            rationale = f"Consistent with verified record from {top.get('source', 'KB')}."

        return {"claim": claim, "stance": stance, "rationale": rationale, "top_hit": top}

    def analyze(self, image: ImageInput, caption: str | None = None) -> ModuleResult:
        """Cross-verify an image and optional caption across CLIP, FAISS, and RAG."""
        t0 = time.perf_counter()
        flags: list[str] = []
        risk_signals: list[tuple[float, float]] = []  # (risk_value, weight)

        # 1) Extract CLIP visual feature once and reuse for near-duplicate + caption match
        img_feat = self.detector.extract_features([image], batch_size=1)
        near_dups = self.image_index.search_embedding(img_feat[0], top_k=3)
        strong_dups = [d for d in near_dups if d["similarity"] >= self.near_dup_threshold]

        cleaned_caption = (caption or "").strip()
        dup_status = "no_match"
        dup_caption_sim: float | None = None

        if strong_dups:
            best_dup = strong_dups[0]
            flags.append("NEAR_DUPLICATE_IMAGE_FOUND")
            dup_label = str(best_dup.get("label", "")).lower()
            if dup_label in {"misinfo", "debunked", "synthetic", "manipulated", "fake"}:
                dup_status = "known_misinfo_match"
                flags.append("KNOWN_MISINFO_IMAGE_MATCH")
                risk_signals.append((0.90, 0.45))
            elif cleaned_caption and best_dup.get("caption"):
                cap_embs = self.rag.encode_texts([cleaned_caption, best_dup["caption"]])
                dup_caption_sim = float(np.dot(cap_embs[0], cap_embs[1]))
                if dup_caption_sim < 0.45:
                    dup_status = "out_of_context_reused"
                    flags.append("OUT_OF_CONTEXT_REUSED_IMAGE")
                    risk_signals.append((0.85, 0.45))
                else:
                    dup_status = "verified_context_match"
                    flags.append("NEAR_DUPLICATE_VERIFIED_MATCH")
                    risk_signals.append((0.05, 0.30))
        else:
            flags.append("NO_NEAR_DUPLICATE_MATCH")

        # 2) CLIP image-caption consistency + 3) Claim extraction + 4) RAG evidence check
        clip_sim: float | None = None
        clip_mismatch_risk: float | None = None
        claims_result: ModuleResult | None = None
        rag_judgments: list[dict[str, Any]] = []

        if not cleaned_caption:
            flags.append("NO_CAPTION_FOR_CROSSVERIFY")
            if not strong_dups:
                risk_signals.append((0.25, 1.0))
        else:
            txt_feat = self.detector.encode_text([cleaned_caption])
            clip_sim = float(np.dot(img_feat[0], txt_feat[0]))
            clip_mismatch_risk = self._clip_mismatch_risk(clip_sim)
            risk_signals.append((clip_mismatch_risk, 0.45))

            if clip_sim < self.clip_low:
                flags.extend(["IMAGE_CAPTION_MISMATCH", "POSSIBLE_OUT_OF_CONTEXT_IMAGE"])
            elif clip_sim >= self.clip_high:
                flags.append("IMAGE_CAPTION_ALIGNED")
            else:
                flags.append("MODERATE_IMAGE_CAPTION_ALIGNMENT")

            claims_result = self.claim_extractor.analyze(cleaned_caption)
            checkworthy = claims_result["evidence"].get("checkworthy_claims", [])
            queries = checkworthy[:3] if checkworthy else [cleaned_caption]

            stances: list[str] = []
            for q in queries:
                kb_hits = self.rag.search(q)
                api_hits = self._query_factcheck_api(q)
                combined_hits = sorted(
                    kb_hits + api_hits,
                    key=lambda h: float(h.get("similarity", 0.0)),
                    reverse=True,
                )
                judged = self._judge_claim_against_evidence(q, combined_hits)
                rag_judgments.append(judged)
                stances.append(judged["stance"])

            if "CONTRADICTS" in stances:
                flags.append("RAG_CLAIM_CONTRADICTED")
                risk_signals.append((0.88, 0.50))
            elif "SUPPORTS" in stances:
                flags.append("RAG_CLAIM_SUPPORTED")
                risk_signals.append((0.10, 0.40))
            else:
                flags.append("INSUFFICIENT_EXTERNAL_EVIDENCE")
                risk_signals.append((0.40, 0.25))

        total_w = sum(w for _, w in risk_signals) or 1.0
        final_score = float(sum(r * w for r, w in risk_signals) / total_w)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        return make_module_result(
            score=final_score,
            flags=flags,
            evidence={
                "clip_similarity": round(clip_sim, 4) if clip_sim is not None else None,
                "clip_mismatch_risk": round(clip_mismatch_risk, 4) if clip_mismatch_risk is not None else None,
                "near_duplicate_status": dup_status,
                "near_duplicate_caption_similarity": round(dup_caption_sim, 4) if dup_caption_sim is not None else None,
                "near_duplicate_matches": near_dups,
                "claims_extracted": claims_result["evidence"].get("claims", []) if claims_result else [],
                "rag_judgments": rag_judgments,
                "kb_size": len(self.rag._records),
                "image_index_size": len(self.image_index._records),
                "analysis_time_ms": elapsed_ms,
            },
        )


_CROSS_VERIFIER_CACHE: dict[str, CrossVerifier] = {}


def get_cross_verifier(config: dict[str, Any] | None = None) -> CrossVerifier:
    """Return a cached ``CrossVerifier`` instance to avoid reloading models."""
    cfg = config or load_config()
    cv_cfg = cfg.get("crossverify", {})
    key = f"{cv_cfg.get('embedding_model', '')}:{cv_cfg.get('kb_path', '')}"
    if key not in _CROSS_VERIFIER_CACHE:
        _CROSS_VERIFIER_CACHE[key] = CrossVerifier(cfg)
    return _CROSS_VERIFIER_CACHE[key]


def cross_verify(
    image: ImageInput,
    caption: str | None = None,
    config: dict[str, Any] | None = None,
) -> ModuleResult:
    """Functional wrapper returning ``{score, flags, evidence}`` for cross-verification."""
    return get_cross_verifier(config).analyze(image, caption)
