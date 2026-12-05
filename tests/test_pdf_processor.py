import re

import pytest

from scripts.make_sample_pdf import build_sample_pdf
from src.ingestion.pdf_processor import PDFProcessor, RecursiveChunker


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    pdf = build_sample_pdf(tmp_path_factory.mktemp("pdf") / "sample_report.pdf")
    return PDFProcessor(chunk_size=500, chunk_overlap=80).process_file(pdf)


def test_chunker_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = RecursiveChunker(chunk_size=200, chunk_overlap=40).split_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    tail = " ".join(chunks[0].split()[-3:])
    assert tail in chunks[1]  # overlap carried into the next chunk


def test_chunker_hard_splits_unbroken_text():
    chunks = RecursiveChunker(chunk_size=100, chunk_overlap=0).split_text("x" * 450)
    assert all(len(c) <= 100 for c in chunks)
    assert sum(len(c) for c in chunks) == 450


def test_filename_and_page_numbers_preserved(processed):
    assert processed.total_pages == 4
    assert processed.chunks
    for c in processed.chunks:
        assert c.metadata["source"] == "sample_report.pdf"
        assert 1 <= c.metadata["page"] <= 4


def test_headers_and_footers_removed(processed):
    for c in processed.chunks:
        assert "ACME Research Report" not in c.text
        assert not re.search(r"Page \d+ of \d+", c.text)


def test_section_metadata_detected(processed):
    page2 = [c for c in processed.chunks if c.metadata["page"] == 2]
    assert page2 and all(c.metadata["section"].startswith("2.") for c in page2[:1])


def test_chunk_ids_unique(processed):
    ids = [c.chunk_id for c in processed.chunks]
    assert len(ids) == len(set(ids))


def test_two_column_reading_order(processed):
    text = " ".join(c.text for c in processed.chunks if c.metadata["page"] == 3)
    # Left column content must be read before right column content.
    assert text.index("A bi-encoder") < text.index("Joint encoding")