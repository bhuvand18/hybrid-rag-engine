"""
Cross-encoder reranking (second stage of retrieval).

Stage 1 (hybrid retriever) is cheap and recall-oriented: it returns ~20 candidates.
Stage 2 (this module) is expensive and precision-oriented: a cross-encoder reads the
query and each candidate TOGETHER and outputs a relevance logit. We re-sort the
candidates by that score and keep the top_n.

The model returns raw logits (unbounded). `confidence` converts the logit to a 0..1
score with a sigmoid, which the UI will show on Day 6.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from typing import Optional

from src.config import load_config
from src.retrieval.hybrid_retriever import RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", top_n: int = 5,
                 batch_size: int = 16, max_length: int = 512, model=None):
        """`model` can be injected (any object with .predict(pairs)) so tests run offline."""
        self.model_name = model_name
        self.top_n = top_n
        self.batch_size = batch_size
        self.max_length = max_length
        if model is not None:
            self.model = model
        else:
            from sentence_transformers import CrossEncoder  # lazy import

            logger.info("Loading reranker %s ...", model_name)
            self.model = CrossEncoder(model_name, max_length=max_length, device="cpu")

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None) -> "CrossEncoderReranker":
        cfg = cfg or load_config()
        r = cfg["reranker"]
        return cls(r["model_name"], r.get("top_n", 5), r.get("batch_size", 16))

    def rerank(self, query: str, chunks: list[RetrievedChunk],
               top_n: Optional[int] = None) -> RetrievalResult:
        """Score every (query, chunk) pair, sort by score, return the best top_n."""
        t0 = time.perf_counter()
        n = top_n or self.top_n
        if not chunks:
            return RetrievalResult([], {"rerank_ms": 0.0, "rerank_candidates": 0})

        pairs = [(query, c.text) for c in chunks]
        scores = self.model.predict(pairs, batch_size=self.batch_size,
                                    show_progress_bar=False)

        scored = []
        for chunk, s in zip(chunks, scores):
            logit = float(s)
            # replace() copies the chunk so the original retrieval result is not mutated
            scored.append(replace(chunk, rerank_score=logit, score=logit))
        scored.sort(key=lambda c: (-c.rerank_score, c.chunk_id))

        elapsed = (time.perf_counter() - t0) * 1e3
        return RetrievalResult(scored[:n], {"rerank_ms": elapsed,
                                            "rerank_candidates": len(chunks)})

    @staticmethod
    def confidence(chunk: RetrievedChunk) -> float:
        """0..1 relevance score from the reranker logit (0.0 if never reranked)."""
        if chunk.rerank_score is None:
            return 0.0
        return sigmoid(chunk.rerank_score)


def retrieve_and_rerank(retriever, reranker: CrossEncoderReranker, query: str,
                        top_n: Optional[int] = None) -> RetrievalResult:
    """Full two-stage pipeline: hybrid retrieval -> cross-encoder rerank."""
    stage1 = retriever.hybrid_search(query)
    stage2 = reranker.rerank(query, stage1.chunks, top_n=top_n)
    latency = dict(stage1.latency_ms)
    latency.update(stage2.latency_ms)
    latency["total_ms"] = stage1.latency_ms.get("total_ms", 0.0) + stage2.latency_ms["rerank_ms"]
    return RetrievalResult(stage2.chunks, latency)