import pytest

from src.retrieval.hybrid_retriever import BM25Index, reciprocal_rank_fusion, tokenize


def test_rrf_matches_hand_calculation():
    # A: rank1 in list1, rank2 in list2 -> 1/61 + 1/62
    # B: rank2 in list1 only            -> 1/62
    # C: rank1 in list2 only            -> 1/61
    scores = reciprocal_rank_fusion([["A", "B"], ["C", "A"]], k=60)
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["B"] == pytest.approx(1 / 62)
    assert scores["C"] == pytest.approx(1 / 61)


def test_rrf_rewards_agreement_between_rankers():
    scores = reciprocal_rank_fusion([["X", "Y", "Z"], ["Y", "X", "Q"]], k=60)
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert set(ranked[:2]) == {"X", "Y"}  # found by both rankers -> top two


def test_rrf_handles_empty_and_duplicates():
    assert reciprocal_rank_fusion([[], []]) == {}
    scores = reciprocal_rank_fusion([["A", "A"]], k=60)
    assert scores["A"] == pytest.approx(1 / 61)  # duplicate id counted once


def test_rrf_rejects_negative_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["A"]], k=-1)


def test_tokenizer_keeps_identifiers_and_drops_stopwords():
    toks = tokenize("What is the RFC-2119 version v1.2 of BM25?")
    assert "rfc-2119" in toks and "v1.2" in toks and "bm25" in toks
    assert "the" not in toks and "what" not in toks


def test_bm25_ranks_exact_keyword_match_first():
    idx = BM25Index()
    idx.build(["a", "b", "c"],
              ["cats purr and sleep all day", "invoice number INV-4821 was paid",
               "dogs bark at strangers"],
              [{}, {}, {}])
    hits = idx.query("INV-4821", top_k=3)
    assert hits and hits[0].chunk_id == "b"
    assert hits[0].bm25_rank == 1


def test_bm25_returns_nothing_without_term_overlap():
    idx = BM25Index()
    idx.build(["a"], ["cats purr and sleep"], [{}])
    assert idx.query("quantum chromodynamics", top_k=3) == []


def test_bm25_empty_index_is_safe():
    idx = BM25Index()
    idx.build([], [], [])
    assert idx.query("anything", top_k=3) == []