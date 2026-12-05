"""
Hybrid retrieval: ChromaDB dense search + BM25 sparse search, fused with RRF.

Components (each independently testable and replaceable)
--------------------------------------------------------
- Embedder        : bge-small-en-v1.5 via sentence-transformers (query instruction applied
                    to queries only, as the BGE model card specifies).
- DenseStore      : ChromaDB persistent collection, cosine distance, idempotent upserts.
- BM25Index       : rank_bm25 over the same chunks, rebuilt from Chroma on startup so the
                    two indexes can never drift apart.
- reciprocal_rank_fusion : rank-only fusion, no score normalization needed.
- HybridRetriever : orchestrates all of the above and reports per-stage latency.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.config import load_config, resolve_path
from src.ingestion.pdf_processor import Chunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

# Small stopword list: BM25's IDF already down-weights common words, but removing
# them shrinks the index and avoids noisy matches on "the", "of", ...
STOPWORDS = frozenset(
    "a an and are as at be but by for from has have he her his i in is it its of on or "
    "she that the their them they this to was were will with you your we our not can do "
    "does did what which who whom how why when where".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens; keeps identifiers like 'rfc-2119' or 'v1.2' intact."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    score: float = 0.0                 # score of the stage that produced this object
    dense_rank: Optional[int] = None   # 1-indexed rank in dense results (None = absent)
    bm25_rank: Optional[int] = None    # 1-indexed rank in BM25 results (None = absent)
    dense_score: Optional[float] = None  # cosine similarity
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None  # filled on Day 3

    @property
    def source(self) -> str:
        return self.metadata.get("source", "")

    @property
    def page(self) -> int:
        return int(self.metadata.get("page", 0))


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    latency_ms: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #
def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """
    RRF(d) = sum over rankers r of 1 / (k + rank_r(d)), ranks 1-indexed.
    `rankings` is a list of ranked lists of ids (best first). Returns id -> fused score.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:  # defensive: count an id once per list
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


# --------------------------------------------------------------------------- #
# Embedder
# --------------------------------------------------------------------------- #
class Embedder:
    def __init__(self, model_name: str, query_instruction: str = "",
                 batch_size: int = 32, normalize: bool = True):
        from sentence_transformers import SentenceTransformer  # lazy: keeps imports light

        self.model_name = model_name
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        self.normalize = normalize
        logger.info("Loading embedding model %s ...", model_name)
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size,
                                 normalize_embeddings=self.normalize,
                                 show_progress_bar=len(texts) > 64,
                                 convert_to_numpy=True)

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode([self.query_instruction + query],
                                 normalize_embeddings=self.normalize,
                                 convert_to_numpy=True)[0]


# --------------------------------------------------------------------------- #
# Dense store (ChromaDB)
# --------------------------------------------------------------------------- #
class DenseStore:
    def __init__(self, persist_dir: str, collection_name: str):
        import chromadb

        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.collection.count()

    def upsert(self, chunks: list[Chunk], embeddings: np.ndarray, batch: int = 256) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self.collection.upsert(
                ids=[c.chunk_id for c in part],
                documents=[c.text for c in part],
                metadatas=[c.metadata for c in part],
                embeddings=embeddings[i:i + batch].tolist(),
            )

    def query(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        n = self.count()
        if n == 0:
            return []
        res = self.collection.query(query_embeddings=[query_embedding.tolist()],
                                    n_results=min(top_k, n),
                                    include=["documents", "metadatas", "distances"])
        out = []
        for rank, (cid, doc, meta, dist) in enumerate(
                zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                    res["distances"][0]), start=1):
            sim = 1.0 - float(dist)  # cosine distance -> cosine similarity
            out.append(RetrievedChunk(cid, doc, meta, score=sim, dense_rank=rank,
                                      dense_score=sim))
        return out

    def get_all(self) -> tuple[list[str], list[str], list[dict]]:
        data = self.collection.get(include=["documents", "metadatas"])
        return data["ids"], data["documents"], data["metadatas"]

    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def list_sources(self) -> dict[str, int]:
        _, _, metas = self.get_all()
        counts: dict[str, int] = {}
        for m in metas:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return counts

    def reset(self) -> None:
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"})


# --------------------------------------------------------------------------- #
# BM25 index
# --------------------------------------------------------------------------- #
class BM25Index:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metas: list[dict] = []
        self.bm25 = None

    def build(self, ids: list[str], texts: list[str], metas: list[dict]) -> None:
        from rank_bm25 import BM25Okapi

        self.ids, self.texts, self.metas = list(ids), list(texts), list(metas)
        if not self.ids:
            self.bm25 = None
            return
        self.bm25 = BM25Okapi([tokenize(t) or ["_empty_"] for t in self.texts])

    def query(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if self.bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(-scores)[:top_k]
        out = []
        for rank, idx in enumerate(order, start=1):
            if scores[idx] <= 0:  # no term overlap: not a real match
                break
            out.append(RetrievedChunk(self.ids[idx], self.texts[idx], self.metas[idx],
                                      score=float(scores[idx]), bm25_rank=rank,
                                      bm25_score=float(scores[idx])))
        return out


# --------------------------------------------------------------------------- #
# Hybrid retriever
# --------------------------------------------------------------------------- #
class HybridRetriever:
    def __init__(self, embedder: Embedder, store: DenseStore, dense_top_k: int = 20,
                 bm25_top_k: int = 20, rrf_k: int = 60, fused_top_k: int = 20):
        self.embedder = embedder
        self.store = store
        self.bm25 = BM25Index()
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k
        self.fused_top_k = fused_top_k
        self.refresh_bm25()

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None) -> "HybridRetriever":
        cfg = cfg or load_config()
        e, r = cfg["embedding"], cfg["retrieval"]
        embedder = Embedder(e["model_name"], e.get("query_instruction", ""),
                            e.get("batch_size", 32), e.get("normalize", True))
        store = DenseStore(resolve_path(cfg["paths"]["chroma_dir"]), r["collection_name"])
        return cls(embedder, store, r["dense_top_k"], r["bm25_top_k"], r["rrf_k"],
                   r["fused_top_k"])

    # ---- indexing --------------------------------------------------------- #
    def refresh_bm25(self) -> None:
        """Rebuild BM25 from whatever is currently in Chroma (single source of truth)."""
        ids, docs, metas = self.store.get_all()
        self.bm25.build(ids, docs, metas)

    def index_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.upsert(chunks, embeddings)
        self.refresh_bm25()
        return len(chunks)

    def remove_source(self, source: str) -> None:
        self.store.delete_source(source)
        self.refresh_bm25()

    # ---- retrieval -------------------------------------------------------- #
    def dense_search(self, query: str, top_k: Optional[int] = None) -> RetrievalResult:
        """Dense-only retrieval. This is the 'naive RAG' baseline used on Day 5."""
        t0 = time.perf_counter()
        q = self.embedder.embed_query(query)
        t1 = time.perf_counter()
        hits = self.store.query(q, top_k or self.dense_top_k)
        t2 = time.perf_counter()
        return RetrievalResult(hits, {"embed_ms": (t1 - t0) * 1e3,
                                      "dense_ms": (t2 - t1) * 1e3,
                                      "total_ms": (t2 - t0) * 1e3})

    def hybrid_search(self, query: str, top_k: Optional[int] = None) -> RetrievalResult:
        t0 = time.perf_counter()
        q = self.embedder.embed_query(query)
        t1 = time.perf_counter()
        dense_hits = self.store.query(q, self.dense_top_k)
        t2 = time.perf_counter()
        bm25_hits = self.bm25.query(query, self.bm25_top_k)
        t3 = time.perf_counter()

        fused = reciprocal_rank_fusion(
            [[h.chunk_id for h in dense_hits], [h.chunk_id for h in bm25_hits]],
            k=self.rrf_k)

        by_id: dict[str, RetrievedChunk] = {}
        for h in dense_hits:
            by_id[h.chunk_id] = h
        for h in bm25_hits:
            if h.chunk_id in by_id:
                by_id[h.chunk_id].bm25_rank = h.bm25_rank
                by_id[h.chunk_id].bm25_score = h.bm25_score
            else:
                by_id[h.chunk_id] = h

        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        limit = top_k or self.fused_top_k
        results = []
        for cid, rrf in ranked[:limit]:
            item = by_id[cid]
            item.rrf_score = rrf
            item.score = rrf
            results.append(item)
        t4 = time.perf_counter()
        return RetrievalResult(results, {"embed_ms": (t1 - t0) * 1e3,
                                         "dense_ms": (t2 - t1) * 1e3,
                                         "bm25_ms": (t3 - t2) * 1e3,
                                         "fusion_ms": (t4 - t3) * 1e3,
                                         "total_ms": (t4 - t0) * 1e3})