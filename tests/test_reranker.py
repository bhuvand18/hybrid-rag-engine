import pytest

from src.retrieval.hybrid_retriever import RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker, sigmoid


class FakeModel:
    """Scores a pair by how many query words appear in the passage (no download needed)."""

    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        out = []
        for q, p in pairs:
            out.append(float(sum(w in p.lower() for w in q.lower().split())))
        return out


def make_chunk(cid: str, text: str, page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(cid, text, {"source": "doc.pdf", "page": page})


def test_rerank_reorders_by_model_score():
    chunks = [make_chunk("a", "cats and dogs"),
              make_chunk("b", "reciprocal rank fusion merges lists"),
              make_chunk("c", "rank only")]
    rr = CrossEncoderReranker(model=FakeModel(), top_n=3)
    res = rr.rerank("reciprocal rank fusion", chunks)
    assert [c.chunk_id for c in res.chunks] == ["b", "c", "a"]


def test_rerank_truncates_to_top_n_and_tracks_latency():
    chunks = [make_chunk(str(i), f"word{i} query") for i in range(10)]
    rr = CrossEncoderReranker(model=FakeModel(), top_n=3)
    res = rr.rerank("query", chunks)
    assert len(res.chunks) == 3
    assert res.latency_ms["rerank_ms"] >= 0
    assert res.latency_ms["rerank_candidates"] == 10


def test_rerank_does_not_mutate_input_chunks():
    chunks = [make_chunk("a", "query text")]
    CrossEncoderReranker(model=FakeModel()).rerank("query", chunks)
    assert chunks[0].rerank_score is None


def test_rerank_empty_input_is_safe():
    res = CrossEncoderReranker(model=FakeModel()).rerank("anything", [])
    assert res.chunks == []


def test_sigmoid_is_stable_and_bounded():
    assert sigmoid(0) == pytest.approx(0.5)
    assert sigmoid(1000) == pytest.approx(1.0)
    assert sigmoid(-1000) == pytest.approx(0.0)


def test_confidence_zero_when_not_reranked():
    assert CrossEncoderReranker.confidence(make_chunk("a", "x")) == 0.0