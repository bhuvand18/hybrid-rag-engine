"""Generate a small multi-page test PDF (header/footer, headings, two-column page)."""
from __future__ import annotations

import math
from pathlib import Path
try:
    import pymupdf as fitz  # modern import name
except ImportError:  # older PyMuPDF versions
    import fitz  # type: ignore

HEADER = "ACME Research Report 2025 - Confidential"

PAGES = [
    ("1. Introduction", [
        "Retrieval-Augmented Generation (RAG) grounds a large language model in external documents. "
        "Instead of relying only on parametric memory, the system retrieves relevant passages at query "
        "time and conditions the answer on them. This reduces hallucination and allows answers to be "
        "traced back to a source page.",
        "A basic RAG pipeline embeds document chunks, stores them in a vector database, and retrieves "
        "the nearest neighbours of the query embedding. While simple, this approach struggles with "
        "exact identifiers, acronyms, and rare keywords because dense embeddings compress meaning "
        "into a fixed-size vector.",
        "Production systems therefore combine multiple retrieval signals and a second-stage ranker. "
        "They also enforce citation of the source page for every claim and refuse to answer when the "
        "evidence is missing from the indexed documents.",
    ]),
    ("2. Hybrid Retrieval", [
        "Hybrid retrieval combines dense vector search with BM25 sparse keyword search. Dense search "
        "captures semantic similarity such as paraphrases, while BM25 rewards exact term overlap and "
        "is robust for product codes, names, and numbers.",
        "The two ranked lists are merged with Reciprocal Rank Fusion (RRF). Each document receives a "
        "score of 1 divided by (k plus its rank) from every list, and the scores are summed. The "
        "constant k is commonly set to 60, which dampens the influence of top ranks and removes the "
        "need to normalize incompatible score scales.",
        "Because RRF uses only ranks, it is robust and requires no training data. It consistently "
        "improves recall over either retriever alone, especially on queries mixing semantic intent "
        "with specific keywords.",
    ]),
    ("3. Cross-Encoder Reranking", None),  # two-column page, built separately
    ("4. Evaluation", [
        "We evaluate retrieval with Recall at k, which measures whether the gold evidence page appears "
        "among the top k results. Generation quality is measured with a faithfulness score, defined as "
        "the fraction of answer claims supported by the retrieved context.",
        "Latency is reported per stage: retrieval, reranking, and generation. The reranker adds a "
        "measurable cost, but it is applied to a small candidate set so the total remains interactive "
        "on a CPU-only machine.",
        "Results show that hybrid retrieval with cross-encoder reranking outperforms naive dense "
        "retrieval on recall and faithfulness, at the cost of a modest increase in latency.",
    ]),
]

COLUMN_LEFT = [
    "A bi-encoder embeds the query and each document independently, so document vectors can be "
    "precomputed and searched quickly. The price is that the query and document never interact "
    "inside the model, which limits precision on subtle relevance judgments.",
    "A cross-encoder instead reads the query and a candidate passage together in a single forward "
    "pass, letting every query token attend to every passage token.",
]
COLUMN_RIGHT = [
    "Joint encoding makes cross-encoders far more accurate but also far more expensive, because "
    "nothing can be precomputed. Cost grows linearly with the number of candidates scored.",
    "The standard solution is a two-stage design: cheap hybrid retrieval narrows thousands of "
    "chunks to a few dozen candidates, then the cross-encoder reranks only those candidates.",
]


def _para(page: fitz.Page, y: float, text: str, x0: float = 50, width: float = 495,
          size: int = 11) -> float:
    lines = math.ceil(len(text) * size * 0.5 / width) + 1
    height = lines * size * 1.4
    rc = page.insert_textbox(fitz.Rect(x0, y, x0 + width, y + height), text,
                             fontsize=size, fontname="helv")
    if rc < 0:
        raise RuntimeError("Text did not fit in its box; increase the box height.")
    return y + height + 10


def build_sample_pdf(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    total = len(PAGES)
    for i, (heading, paras) in enumerate(PAGES, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 30), HEADER, fontsize=9, fontname="helv")
        page.insert_text((50, 820), f"Page {i} of {total}", fontsize=9, fontname="helv")
        page.insert_text((50, 100), heading, fontsize=18, fontname="hebo")
        y = 120.0
        if paras is not None:
            for p in paras:
                y = _para(page, y, p)
        else:  # two-column layout
            yl = yr = y
            for p in COLUMN_LEFT:
                yl = _para(page, yl, p, x0=50, width=235)
            for p in COLUMN_RIGHT:
                yr = _para(page, yr, p, x0=310, width=235)
    doc.save(str(path))
    doc.close()
    return path


if __name__ == "__main__":
    out = build_sample_pdf(Path("data/raw/sample_report.pdf"))
    print(f"Wrote {out}")