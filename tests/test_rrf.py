"""Unit tests for the Reciprocal Rank Fusion algorithm.

These verify the exact RRF scoring formula from the PRD:

    Score(d) = sum over methods m of  1 / (k_rrf + r_m(d))

where r_m(d) is the 1-based rank of document d in method m.
"""

from app.core.retriever import reciprocal_rank_fusion


def test_rrf_basic_two_methods():
    bm25 = ["a", "b", "c"]
    dense = ["b", "c", "a"]
    scores = reciprocal_rank_fusion([bm25, dense], k=60)

    # 'a': 1/(60+1) + 1/(60+3) = 1/61 + 1/63
    expected_a = 1 / 61 + 1 / 63
    # 'b': 1/(60+2) + 1/(60+1) = 1/62 + 1/61
    expected_b = 1 / 62 + 1 / 61
    # 'c': 1/(60+3) + 1/(60+2) = 1/63 + 1/62
    expected_c = 1 / 63 + 1 / 62

    assert abs(scores["a"] - expected_a) < 1e-12
    assert abs(scores["b"] - expected_b) < 1e-12
    assert abs(scores["c"] - expected_c) < 1e-12


def test_rrf_consensus_ranks_higher():
    """A doc ranked #1 by both methods must beat a doc ranked #1 only once."""
    bm25 = ["shared", "only_bm25"]
    dense = ["shared", "only_dense"]
    scores = reciprocal_rank_fusion([bm25, dense], k=60)

    # shared: 1/61 + 1/61 ; only_bm25: 1/61 + 1/62 ; only_dense: 1/62 + 1/61
    assert scores["shared"] > scores["only_bm25"]
    assert scores["shared"] > scores["only_dense"]


def test_rrf_k_constant_effect():
    """Larger k flattens the score gap between ranks."""
    lists = [["a", "b", "c"]]
    small_k = reciprocal_rank_fusion(lists, k=1)
    large_k = reciprocal_rank_fusion(lists, k=1000)
    gap_small = small_k["a"] - small_k["c"]
    gap_large = large_k["a"] - large_k["c"]
    assert gap_small > gap_large


def test_rrf_unique_to_one_method_still_scored():
    bm25 = ["x", "y"]
    dense = ["y", "z"]  # 'x' and 'z' appear in only one list
    scores = reciprocal_rank_fusion([bm25, dense], k=60)
    assert "x" in scores and "z" in scores
    # 'y' is in both, so it must have the highest score.
    assert scores["y"] == max(scores.values())


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([], k=60) == {}
    assert reciprocal_rank_fusion([[], []], k=60) == {}


def test_rrf_formula_matches_prd_example():
    """Sanity check against a hand-computed value with k_rrf=60."""
    lists = [["d1", "d2"]]
    scores = reciprocal_rank_fusion(lists, k=60)
    # d1 rank 1 -> 1/(60+1) = 0.016393...
    assert abs(scores["d1"] - 1 / 61) < 1e-12
    assert abs(scores["d2"] - 1 / 62) < 1e-12
