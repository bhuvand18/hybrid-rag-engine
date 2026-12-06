"""
Compare hybrid retrieval with and without cross-encoder reranking.

  python scripts/rerank_demo.py "what is reciprocal rank fusion"
  python scripts/rerank_demo.py "why are cross-encoders slow" --top-n 3
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from src.retrieval.reranker import CrossEncoderReranker, retrieve_and_rerank  # noqa: E402


def show(title: str, chunks, latency: dict, rerank: bool) -> None:
    print(f"\n=== {title} ===")
    print("Latency (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in latency.items()))
    for i, c in enumerate(chunks, start=1):
        line = f"#{i} {c.source} | Page {c.page} | rrf={c.rrf_score if c.rrf_score is None else round(c.rrf_score, 5)}"
        if rerank:
            line += (f" | rerank_logit={c.rerank_score:.3f}"
                     f" | confidence={CrossEncoderReranker.confidence(c):.2%}")
        print(line)
        print("   " + c.text[:160].replace("\n", " ") + ("..." if len(c.text) > 160 else ""))


def main() -> None:
    p = argparse.ArgumentParser(description="Hybrid vs hybrid + rerank demo.")
    p.add_argument("query")
    p.add_argument("--top-n", type=int, default=5)
    args = p.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    cfg = load_config()
    retriever = HybridRetriever.from_config(cfg)
    if retriever.store.count() == 0:
        print("The index is empty. Run: python scripts/ingest_and_search.py ingest data/raw")
        return
    reranker = CrossEncoderReranker.from_config(cfg)

    base = retriever.hybrid_search(args.query, top_k=args.top_n)
    show("Hybrid only (RRF order)", base.chunks, base.latency_ms, rerank=False)

    reranked = retrieve_and_rerank(retriever, reranker, args.query, top_n=args.top_n)
    show("Hybrid + cross-encoder rerank", reranked.chunks, reranked.latency_ms, rerank=True)


if __name__ == "__main__":
    main()