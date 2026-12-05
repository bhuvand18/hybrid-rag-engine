"""
CLI to index PDFs and test retrieval.

  python scripts/ingest_and_search.py ingest data/raw
  python scripts/ingest_and_search.py search "what is reciprocal rank fusion"
  python scripts/ingest_and_search.py search "RRF k constant" --mode dense
  python scripts/ingest_and_search.py stats
  python scripts/ingest_and_search.py reset
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.ingestion.pdf_processor import PDFProcessor  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402


def cmd_ingest(args, retriever: HybridRetriever, cfg: dict) -> None:
    processor = PDFProcessor.from_config(cfg)
    target = Path(args.path)
    pdfs = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
    if not pdfs:
        print(f"No PDFs found in {target}")
        return
    for pdf in pdfs:
        doc = processor.process_file(pdf)
        retriever.remove_source(doc.filename)  # re-ingest replaces old chunks cleanly
        n = retriever.index_chunks(doc.chunks)
        print(f"Indexed {doc.filename}: {doc.total_pages} pages -> {n} chunks")
    print(f"Total chunks in store: {retriever.store.count()}")


def cmd_search(args, retriever: HybridRetriever, cfg: dict) -> None:
    if retriever.store.count() == 0:
        print("The index is empty. Run the ingest command first.")
        return
    fn = retriever.hybrid_search if args.mode == "hybrid" else retriever.dense_search
    res = fn(args.query, top_k=args.top_k)
    print(f"\nMode: {args.mode} | Query: {args.query!r}")
    print("Latency (ms): " + ", ".join(f"{k}={v:.1f}" for k, v in res.latency_ms.items()))
    for i, c in enumerate(res.chunks, start=1):
        print(f"\n#{i} {c.source} | Page {c.page} | Section: {c.metadata.get('section') or '-'}")
        print(f"   dense_rank={c.dense_rank} bm25_rank={c.bm25_rank} "
              f"rrf={c.rrf_score if c.rrf_score is None else round(c.rrf_score, 5)} "
              f"cosine={c.dense_score if c.dense_score is None else round(c.dense_score, 3)}")
        print("   " + c.text[:220].replace("\n", " ") + ("..." if len(c.text) > 220 else ""))


def cmd_stats(args, retriever: HybridRetriever, cfg: dict) -> None:
    print(f"Total chunks: {retriever.store.count()}")
    for src, n in retriever.store.list_sources().items():
        print(f"  {src}: {n} chunks")


def cmd_reset(args, retriever: HybridRetriever, cfg: dict) -> None:
    retriever.store.reset()
    retriever.refresh_bm25()
    print("Index cleared.")


def main() -> None:
    p = argparse.ArgumentParser(description="Index PDFs and test retrieval.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="Index a PDF or a folder of PDFs")
    s.add_argument("path", nargs="?", default="data/raw")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("search", help="Search the index")
    s.add_argument("query")
    s.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")
    s.add_argument("--top-k", type=int, default=5)
    s.set_defaults(fn=cmd_search)

    sub.add_parser("stats", help="Show index contents").set_defaults(fn=cmd_stats)
    sub.add_parser("reset", help="Delete all indexed chunks").set_defaults(fn=cmd_reset)

    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    cfg = load_config()
    retriever = HybridRetriever.from_config(cfg)
    args.fn(args, retriever, cfg)


if __name__ == "__main__":
    main()