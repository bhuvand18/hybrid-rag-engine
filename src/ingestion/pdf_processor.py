"""
Layout-aware PDF parsing + recursive chunking.

Pipeline
--------
1. Parse every page into text blocks with geometry + font info (PyMuPDF "dict" mode).
2. Detect and remove repeated headers/footers and bare page numbers.
3. Restore reading order (handles two-column layouts).
4. Detect headings via font size / boldness -> `section` metadata.
5. Clean text (ligatures, soft hyphens, de-hyphenation).
6. Recursively chunk PER PAGE so every chunk has an exact page number.

Every chunk carries: source filename, page (1-indexed), chunk_index, section,
doc_id (content hash), total_pages, char_count. Metadata is flat and scalar-only
so it can be stored directly in ChromaDB.
"""
from __future__ import annotations


import argparse
import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
try:
    import pymupdf as fitz  # modern import name
except ImportError:  # older PyMuPDF versions
    import fitz  # type: ignore

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_WS_RE = re.compile(r"[ \t\u00a0\u2009\u202f]+")
_PAGE_NUM_RE = re.compile(r"^(page\s*)?\d+(\s*(/|of)\s*\d+)?$", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Text utilities
# --------------------------------------------------------------------------- #
def clean_text(text: str) -> str:
    """Normalize unicode (fixes ligatures like 'ﬁ'), drop soft hyphens/control chars."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = _CONTROL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def _join_lines(lines: list[str]) -> str:
    """Join wrapped lines of one block, repairing 'retriev-' + 'al' -> 'retrieval'."""
    out = ""
    for ln in lines:
        if not ln:
            continue
        if not out:
            out = ln
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[0].islower():
            out = out[:-1] + ln
        else:
            out += " " + ln
    return out


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class Block:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    bold: bool
    n_lines: int

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class _PageData:
    number: int
    width: float
    height: float
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "text": self.text, "metadata": self.metadata}


@dataclass
class ProcessedDocument:
    filename: str
    doc_id: str
    total_pages: int
    chunks: list[Chunk]
    empty_pages: list[int]
    removed_margin_blocks: int
    body_font_size: float

    def summary(self) -> dict:
        n = len(self.chunks)
        avg = round(sum(len(c.text) for c in self.chunks) / n, 1) if n else 0
        return {
            "filename": self.filename,
            "doc_id": self.doc_id,
            "total_pages": self.total_pages,
            "num_chunks": n,
            "avg_chunk_chars": avg,
            "empty_pages": self.empty_pages,
            "removed_margin_blocks": self.removed_margin_blocks,
            "body_font_size": self.body_font_size,
        }


# --------------------------------------------------------------------------- #
# Recursive chunker
# --------------------------------------------------------------------------- #
class RecursiveChunker:
    """
    Splits text on the coarsest separator first (paragraph -> line -> sentence ->
    clause -> word -> char), recursing only into pieces that are still too big,
    then greedily merges pieces up to `chunk_size` with sentence-aligned overlap.
    Guarantees: every chunk <= chunk_size, and chunks are verbatim substrings of
    the input (so offsets can be recovered for section tracking).
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120,
                 separators: Optional[list[str]] = None):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_SEPARATORS

    def split_text(self, text: str) -> list[str]:
        if not text.strip():
            return []
        return self._merge(self._atomize(text, self.separators))

    def _hard_split(self, text: str) -> list[str]:
        cs = self.chunk_size
        return [text[i:i + cs] for i in range(0, len(text), cs)]

    def _atomize(self, text: str, seps: list[str]) -> list[str]:
        """Break text into pieces that are each <= chunk_size (separators kept)."""
        if len(text) <= self.chunk_size:
            return [text]
        for i, sep in enumerate(seps):
            if sep == "":
                return self._hard_split(text)
            if sep in text:
                rest = seps[i + 1:]
                parts = text.split(sep)
                out: list[str] = []
                for k, part in enumerate(parts):
                    piece = part + (sep if k < len(parts) - 1 else "")
                    if not piece:
                        continue
                    if len(piece) > self.chunk_size:
                        out.extend(self._atomize(piece, rest))
                    else:
                        out.append(piece)
                return out
        return self._hard_split(text)

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        cur_len = 0
        for p in pieces:
            if cur_len + len(p) > self.chunk_size and current:
                chunks.append("".join(current).strip())
                # Keep trailing pieces as overlap for the next chunk.
                while current and (cur_len > self.chunk_overlap
                                   or cur_len + len(p) > self.chunk_size):
                    cur_len -= len(current[0])
                    current.pop(0)
            current.append(p)
            cur_len += len(p)
        if current:
            chunks.append("".join(current).strip())
        return [c for c in chunks if c]


# --------------------------------------------------------------------------- #
# Block extraction + reading order
# --------------------------------------------------------------------------- #
def _extract_blocks(page: "fitz.Page", page_number: int) -> list[Block]:
    blocks: list[Block] = []
    for raw in page.get_text("dict")["blocks"]:
        if raw.get("type") != 0:  # skip images
            continue
        lines: list[str] = []
        size_chars: Counter = Counter()
        bold_chars = 0
        total = 0
        for line in raw.get("lines", []):
            parts = []
            for span in line.get("spans", []):
                t = span["text"]
                parts.append(t)
                n = len(t.strip())
                if n:
                    size_chars[round(span["size"] * 2) / 2] += n
                    if (span["flags"] & 16) or "bold" in span["font"].lower():
                        bold_chars += n
                    total += n
            ltxt = clean_text("".join(parts))
            if ltxt:
                lines.append(ltxt)
        if not lines or total == 0:
            continue
        text = clean_text(_join_lines(lines))
        if not text:
            continue
        x0, y0, x1, y1 = raw["bbox"]
        blocks.append(Block(page_number, x0, y0, x1, y1, text,
                            size_chars.most_common(1)[0][0],
                            bold_chars / total >= 0.6, len(lines)))
    return blocks


def _order_blocks(blocks: list[Block], page_width: float) -> list[Block]:
    """Top-to-bottom order; if the page is two-column, read left column then right,
    with full-width blocks acting as separators between column bands."""
    mid = page_width / 2
    wide = lambda b: b.width >= 0.55 * page_width  # noqa: E731
    narrow = [b for b in blocks if not wide(b)]
    left = [b for b in narrow if b.cx < mid]
    right = [b for b in narrow if b.cx >= mid]
    by_pos = sorted(blocks, key=lambda b: (b.y0, b.x0))
    if not (len(left) >= 2 and len(right) >= 2):
        return by_pos

    ordered: list[Block] = []
    band: list[Block] = []

    def flush() -> None:
        l = sorted([b for b in band if b.cx < mid], key=lambda b: b.y0)
        r = sorted([b for b in band if b.cx >= mid], key=lambda b: b.y0)
        ordered.extend(l + r)
        band.clear()

    for b in by_pos:
        if wide(b):
            flush()
            ordered.append(b)
        else:
            band.append(b)
    flush()
    return ordered


# --------------------------------------------------------------------------- #
# Main processor
# --------------------------------------------------------------------------- #
class PDFProcessor:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120,
                 min_chunk_chars: int = 40, separators: Optional[list[str]] = None,
                 header_margin_ratio: float = 0.08, footer_margin_ratio: float = 0.08,
                 repeat_threshold: float = 0.4, min_pages_for_repeat: int = 3):
        self.chunker = RecursiveChunker(chunk_size, chunk_overlap, separators)
        self.min_chunk_chars = min_chunk_chars
        self.header_margin_ratio = header_margin_ratio
        self.footer_margin_ratio = footer_margin_ratio
        self.repeat_threshold = repeat_threshold
        self.min_pages_for_repeat = min_pages_for_repeat

    @classmethod
    def from_config(cls, cfg: dict) -> "PDFProcessor":
        ing = cfg.get("ingestion", {})
        return cls(
            chunk_size=ing.get("chunk_size", 800),
            chunk_overlap=ing.get("chunk_overlap", 120),
            min_chunk_chars=ing.get("min_chunk_chars", 40),
            separators=ing.get("separators"),
            header_margin_ratio=ing.get("header_margin_ratio", 0.08),
            footer_margin_ratio=ing.get("footer_margin_ratio", 0.08),
            repeat_threshold=ing.get("repeat_threshold", 0.4),
            min_pages_for_repeat=ing.get("min_pages_for_repeat", 3),
        )

    # ---- public API ------------------------------------------------------- #
    def process_file(self, pdf_path: str | Path) -> ProcessedDocument:
        path = Path(pdf_path)
        return self.process_bytes(path.read_bytes(), filename=path.name)

    def process_bytes(self, data: bytes, filename: str) -> ProcessedDocument:
        """Process in-memory bytes (used by the FastAPI upload endpoint on Day 6)."""
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not open '{filename}' as a PDF: {exc}") from exc
        with doc:
            if doc.needs_pass:
                raise ValueError(f"'{filename}' is password-protected.")
            total_pages = doc.page_count
            pages = [
                _PageData(p.number + 1, p.rect.width, p.rect.height,
                          _extract_blocks(p, p.number + 1))
                for p in doc
            ]

        doc_id = hashlib.sha256(data).hexdigest()[:12]
        removed = self._strip_margin_noise(pages)

        weights: Counter = Counter()
        for p in pages:
            for b in p.blocks:
                weights[b.size] += len(b.text)
        body_size = weights.most_common(1)[0][0] if weights else 0.0

        chunks: list[Chunk] = []
        empty_pages: list[int] = []
        current_section = ""

        for p in pages:
            ordered = _order_blocks(p.blocks, p.width)
            page_text, headings = self._assemble_page_text(ordered, body_size)
            if not page_text.strip():
                empty_pages.append(p.number)
                continue

            search_from = 0
            idx = 0
            for piece in self.chunker.split_text(page_text):
                if len(piece) < self.min_chunk_chars:
                    continue
                start = page_text.find(piece, search_from)
                if start == -1:
                    start = search_from
                else:
                    search_from = start
                section = current_section
                for off, title in headings:
                    if off <= start:
                        section = title
                    else:
                        break
                chunks.append(Chunk(
                    chunk_id=f"{doc_id}-p{p.number:04d}-c{idx:03d}",
                    text=piece,
                    metadata={
                        "source": filename,
                        "doc_id": doc_id,
                        "page": p.number,
                        "chunk_index": idx,
                        "section": section,
                        "total_pages": total_pages,
                        "char_count": len(piece),
                    },
                ))
                idx += 1
            if headings:
                current_section = headings[-1][1]

        if not chunks:
            logger.warning("'%s' produced no text chunks (scanned PDF? OCR is not supported).",
                           filename)
        return ProcessedDocument(filename, doc_id, total_pages, chunks, empty_pages,
                                 removed, body_size)

    def process_directory(self, directory: str | Path) -> list[ProcessedDocument]:
        docs = []
        for pdf in sorted(Path(directory).glob("*.pdf")):
            docs.append(self.process_file(pdf))
        return docs

    # ---- internals -------------------------------------------------------- #
    @staticmethod
    def _norm_key(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()

    def _in_margin(self, b: Block, p: _PageData) -> bool:
        return (b.y1 <= p.height * self.header_margin_ratio
                or b.y0 >= p.height * (1 - self.footer_margin_ratio))

    def _strip_margin_noise(self, pages: list[_PageData]) -> int:
        """Remove repeated header/footer text (digits normalized) and bare page numbers."""
        n_pages = len(pages)
        freq: Counter = Counter()
        for p in pages:
            freq.update({self._norm_key(b.text) for b in p.blocks if self._in_margin(b, p)})

        removed = 0
        for p in pages:
            kept = []
            for b in p.blocks:
                if self._in_margin(b, p):
                    repeated = (n_pages >= self.min_pages_for_repeat
                                and freq[self._norm_key(b.text)] / n_pages >= self.repeat_threshold)
                    if repeated or _PAGE_NUM_RE.match(b.text):
                        removed += 1
                        continue
                kept.append(b)
            p.blocks = kept
        return removed

    @staticmethod
    def _is_heading(b: Block, body_size: float) -> bool:
        if body_size <= 0 or len(b.text) > 150 or b.n_lines > 3:
            return False
        if b.size >= body_size * 1.15:
            return True
        return (b.bold and b.size >= body_size * 0.98 and len(b.text) <= 100
                and b.n_lines <= 2 and not b.text.endswith("."))

    def _assemble_page_text(self, blocks: list[Block],
                            body_size: float) -> tuple[str, list[tuple[int, str]]]:
        """Join blocks into page text. A heading is glued to the following block with a
        single newline (not a blank line) so the chunker keeps them together."""
        parts: list[str] = []
        headings: list[tuple[int, str]] = []
        pos = 0
        prev_heading = False
        for i, b in enumerate(blocks):
            sep = "" if i == 0 else ("\n" if prev_heading else "\n\n")
            pos += len(sep)
            is_h = self._is_heading(b, body_size)
            if is_h:
                headings.append((pos, b.text))
            parts.append(sep + b.text)
            pos += len(b.text)
            prev_heading = is_h
        return "".join(parts), headings


# --------------------------------------------------------------------------- #
# CLI:  python -m src.ingestion.pdf_processor <file-or-dir> [--show N] [--json out.json]
# --------------------------------------------------------------------------- #
def main() -> None:
    from src.config import load_config

    parser = argparse.ArgumentParser(description="Parse and chunk PDFs.")
    parser.add_argument("path", help="PDF file or directory of PDFs")
    parser.add_argument("--show", type=int, default=0, help="Print the first N chunks")
    parser.add_argument("--json", type=str, default=None, help="Dump all chunks to a JSON file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    processor = PDFProcessor.from_config(load_config())
    target = Path(args.path)
    docs = processor.process_directory(target) if target.is_dir() else [processor.process_file(target)]

    all_chunks: list[dict] = []
    for d in docs:
        print(json.dumps(d.summary(), indent=2))
        all_chunks.extend(c.to_dict() for c in d.chunks)

    for c in all_chunks[: args.show]:
        m = c["metadata"]
        print(f"\n--- {c['chunk_id']} | {m['source']} | Page {m['page']} | "
              f"Section: {m['section'] or '-'} | {m['char_count']} chars ---")
        print(c["text"])

    if args.json:
        Path(args.json).write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        print(f"\nWrote {len(all_chunks)} chunks to {args.json}")


if __name__ == "__main__":
    main()