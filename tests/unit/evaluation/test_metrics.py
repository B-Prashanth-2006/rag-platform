"""Unit tests for pure retrieval and generation metrics with hand-computed expected values."""

from __future__ import annotations

import math

import pytest

from rag.evaluation.metrics import (
    citation_accuracy,
    citation_coverage,
    hit_rate_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    refusal_accuracy,
    single_refusal_accuracy,
    sort_retrieved_by_score,
)

# ============================================================================
# Retrieval Metrics: Precision@k
# ============================================================================


def test_precision_at_k_hand_computed() -> None:
    # Retrieved: ["a", "b", "c"], Relevant: {"a", "c"}
    # Top 2: ["a", "b"] -> 1 relevant ("a") -> 1 / 2 = 0.5
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, k=2) == 0.5

    # Top 3: ["a", "b", "c"] -> 2 relevant ("a", "c") -> 2 / 3
    assert math.isclose(precision_at_k(["a", "b", "c"], {"a", "c"}, k=3), 2.0 / 3.0)

    # Top 1: ["a"] -> 1 relevant ("a") -> 1 / 1 = 1.0
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, k=1) == 1.0


def test_precision_at_k_edge_cases() -> None:
    # k larger than retrieved: k=5, retrieved=["a", "b", "c"], relevant={"a", "c"}
    # Relevant in top 5: 2 -> 2 / 5 = 0.4
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, k=5) == 0.4

    # No relevant items in ground truth: relevant=set() -> 0.0
    assert precision_at_k(["a", "b", "c"], set(), k=3) == 0.0

    # No retrieved items: retrieved=[] -> 0.0
    assert precision_at_k([], {"a", "b"}, k=3) == 0.0

    # No hits among retrieved: retrieved=["x", "y"], relevant={"a", "b"} -> 0.0
    assert precision_at_k(["x", "y"], {"a", "b"}, k=2) == 0.0

    # k <= 0 raises ValueError
    with pytest.raises(ValueError, match="k must be positive"):
        precision_at_k(["a"], {"a"}, k=0)


# ============================================================================
# Retrieval Metrics: Recall@k
# ============================================================================


def test_recall_at_k_hand_computed() -> None:
    # Retrieved: ["a", "b", "c"], Relevant: {"a", "c", "d"} (3 total relevant)
    # Top 2: ["a", "b"] -> 1 relevant ("a") -> 1 / 3
    assert math.isclose(recall_at_k(["a", "b", "c"], {"a", "c", "d"}, k=2), 1.0 / 3.0)

    # Top 3: ["a", "b", "c"] -> 2 relevant ("a", "c") -> 2 / 3
    assert math.isclose(recall_at_k(["a", "b", "c"], {"a", "c", "d"}, k=3), 2.0 / 3.0)


def test_recall_at_k_edge_cases() -> None:
    # k larger than results: retrieved=["a", "c"], relevant={"a", "c", "d"}, k=10
    # Found 2 out of 3 -> 2 / 3
    assert math.isclose(recall_at_k(["a", "c"], {"a", "c", "d"}, k=10), 2.0 / 3.0)

    # No relevant items in ground truth -> 0.0
    assert recall_at_k(["a", "b"], set(), k=2) == 0.0

    # No retrieved items -> 0.0
    assert recall_at_k([], {"a", "b"}, k=2) == 0.0

    # None found in top k -> 0.0
    assert recall_at_k(["x", "y"], {"a", "b"}, k=2) == 0.0

    # k <= 0 raises ValueError
    with pytest.raises(ValueError, match="k must be positive"):
        recall_at_k(["a"], {"a"}, k=0)


# ============================================================================
# Retrieval Metrics: Hit Rate (Hit@k)
# ============================================================================


def test_hit_rate_at_k_hand_computed() -> None:
    # Retrieved: ["x", "b", "c"], Relevant: {"b"}
    # Top 1: ["x"] -> no hit -> 0.0
    assert hit_rate_at_k(["x", "b", "c"], {"b"}, k=1) == 0.0
    # Top 2: ["x", "b"] -> hit -> 1.0
    assert hit_rate_at_k(["x", "b", "c"], {"b"}, k=2) == 1.0


def test_hit_rate_at_k_edge_cases() -> None:
    # k larger than results: retrieved=["x", "b"], relevant={"b"}, k=10 -> 1.0
    assert hit_rate_at_k(["x", "b"], {"b"}, k=10) == 1.0

    # No relevant items -> 0.0
    assert hit_rate_at_k(["x", "b"], set(), k=2) == 0.0

    # Empty retrieved -> 0.0
    assert hit_rate_at_k([], {"b"}, k=2) == 0.0

    with pytest.raises(ValueError, match="k must be positive"):
        hit_rate_at_k(["a"], {"a"}, k=0)


# ============================================================================
# Retrieval Metrics: Reciprocal Rank & MRR
# ============================================================================


def test_reciprocal_rank_hand_computed() -> None:
    # First relevant at rank 1 -> 1 / 1 = 1.0
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0

    # First relevant at rank 2 ("b") -> 1 / 2 = 0.5
    assert reciprocal_rank(["x", "b", "a"], {"a", "b"}) == 0.5

    # First relevant at rank 3 -> 1 / 3
    assert math.isclose(reciprocal_rank(["x", "y", "z"], {"z"}), 1.0 / 3.0)


def test_reciprocal_rank_cutoff_and_edge_cases() -> None:
    # With k cutoff: rank 2 is relevant, but k=1 -> 0.0
    assert reciprocal_rank(["x", "b"], {"b"}, k=1) == 0.0
    # Rank 2 is relevant, k=2 -> 0.5
    assert reciprocal_rank(["x", "b"], {"b"}, k=2) == 0.5

    # No relevant items -> 0.0
    assert reciprocal_rank(["a", "b"], set()) == 0.0
    # No retrieved items -> 0.0
    assert reciprocal_rank([], {"a"}) == 0.0
    # Not found in retrieved -> 0.0
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_mean_reciprocal_rank_hand_computed() -> None:
    # Query 1: relevant at rank 1 -> RR = 1.0
    # Query 2: relevant at rank 2 -> RR = 0.5
    # Query 3: not found -> RR = 0.0
    # MRR = (1.0 + 0.5 + 0.0) / 3 = 0.5
    rankings = [["a", "b"], ["x", "b"], ["x", "y"]]
    relevants = [{"a"}, {"b"}, {"z"}]
    assert mean_reciprocal_rank(rankings, relevants) == 0.5

    # Empty rankings -> 0.0
    assert mean_reciprocal_rank([], []) == 0.0


# ============================================================================
# Retrieval Metrics: nDCG@k
# ============================================================================


def test_ndcg_at_k_hand_computed() -> None:
    # Retrieved: ["a", "b", "c", "d"], Relevant: {"b", "d"}
    # rank 1: "a" (not rel) -> 0
    # rank 2: "b" (rel)     -> 1 / log2(2 + 1) = 1 / log2(3) ~ 0.63092975357
    # rank 3: "c" (not rel) -> 0
    # rank 4: "d" (rel)     -> 1 / log2(4 + 1) = 1 / log2(5) ~ 0.43067655807
    # DCG@4 = 1/log2(3) + 1/log2(5) ~ 1.06160631164
    #
    # Ideal ranking (2 relevant items at ranks 1 and 2):
    # rank 1: rel -> 1 / log2(2) = 1.0
    # rank 2: rel -> 1 / log2(3) ~ 0.63092975357
    # IDCG@4 = 1.0 + 1/log2(3) ~ 1.63092975357
    #
    # nDCG@4 = DCG@4 / IDCG@4 ~ 1.06160631164 / 1.63092975357 ~ 0.6509209...
    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_ndcg = expected_dcg / expected_idcg

    result = ndcg_at_k(["a", "b", "c", "d"], {"b", "d"}, k=4)
    assert math.isclose(result, expected_ndcg, rel_tol=1e-5)


def test_ndcg_at_k_edge_cases() -> None:
    # Perfect ranking: ["a", "b"], Relevant: {"a", "b"} -> nDCG = 1.0
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, k=2) == 1.0

    # k larger than results: retrieved=["a", "b"], relevant={"b"}, k=5
    # rank 1: "a" (0), rank 2: "b" (1/log2(3))
    # DCG@5 = 1 / log2(3)
    # IDCG@5 = 1 / log2(2) = 1.0
    # nDCG@5 = (1/log2(3)) / 1.0 = 1 / log2(3) ~ 0.63093
    expected = (1.0 / math.log2(3)) / 1.0
    assert math.isclose(ndcg_at_k(["a", "b"], {"b"}, k=5), expected)

    # No relevant items in ground truth: IDCG=0 -> nDCG = 0.0
    assert ndcg_at_k(["a", "b"], set(), k=3) == 0.0

    # No retrieved items -> 0.0
    assert ndcg_at_k([], {"a", "b"}, k=3) == 0.0

    # Zero relevant retrieved -> 0.0
    assert ndcg_at_k(["x", "y"], {"a", "b"}, k=2) == 0.0

    with pytest.raises(ValueError, match="k must be positive"):
        ndcg_at_k(["a"], {"a"}, k=0)


def test_sort_retrieved_by_score_with_ties() -> None:
    # Ties in score should break deterministically by item identifier
    candidates = [("docB", 0.8), ("docA", 0.9), ("docD", 0.8), ("docC", 0.8)]
    # docA is top (0.9). Among 0.8 scores: docB, docC, docD alphabetical tie-break
    sorted_items = sort_retrieved_by_score(candidates)
    assert sorted_items == ["docA", "docB", "docC", "docD"]

    # When scores are all identical, fully sorted by item identifier
    tied = [("z", 1.0), ("m", 1.0), ("a", 1.0)]
    assert sort_retrieved_by_score(tied) == ["a", "m", "z"]


# ============================================================================
# Generation Metrics: Citation Accuracy & Coverage
# ============================================================================


def test_citation_accuracy_hand_computed() -> None:
    # Cited: ["k1", "k2"], Relevant: {"k1", "k3"}
    # 1 out of 2 cited are relevant -> 1 / 2 = 0.5
    assert citation_accuracy(["k1", "k2"], {"k1", "k3"}) == 0.5

    # Perfect citation accuracy: all cited are relevant -> 1.0
    assert citation_accuracy(["k1", "k3"], {"k1", "k3", "k4"}) == 1.0

    # Zero citations made:
    # If no relevant expected either -> 1.0
    assert citation_accuracy([], set()) == 1.0
    # If relevant expected but none cited -> 0.0
    assert citation_accuracy([], {"k1"}) == 0.0

    # Disjoint citations -> 0.0
    assert citation_accuracy(["x", "y"], {"k1", "k2"}) == 0.0


def test_citation_coverage_hand_computed() -> None:
    # Cited: ["k1", "k2"], Relevant: {"k1", "k2", "k3", "k4"}
    # Found 2 out of 4 relevant -> 2 / 4 = 0.5
    assert citation_coverage(["k1", "k2"], {"k1", "k2", "k3", "k4"}) == 0.5

    # All relevant cited -> 1.0
    assert citation_coverage(["k1", "k2", "k3"], {"k1", "k2"}) == 1.0

    # No relevant expected:
    # If none cited -> 1.0
    assert citation_coverage([], set()) == 1.0
    # If cited something when none expected -> 0.0
    assert citation_coverage(["k1"], set()) == 0.0

    # Relevant expected but none cited -> 0.0
    assert citation_coverage([], {"k1", "k2"}) == 0.0


# ============================================================================
# Generation Metrics: Refusal Accuracy
# ============================================================================


def test_refusal_accuracy_hand_computed() -> None:
    # Sample 1: refused=True, answerable=False -> Correct refusal (unanswerable refused)
    # Sample 2: refused=False, answerable=True  -> Correct answer (answerable answered)
    # Sample 3: refused=False, answerable=False -> Incorrect (unanswerable answered)
    # Sample 4: refused=True, answerable=True   -> Incorrect (answerable refused)
    # Accuracy = 2 / 4 = 0.5
    refused = [True, False, False, True]
    answerable = [False, True, False, True]
    assert refusal_accuracy(refused, answerable) == 0.5

    # 100% correct decisions
    assert refusal_accuracy([True, False], [False, True]) == 1.0

    # Empty inputs -> 0.0
    assert refusal_accuracy([], []) == 0.0

    # Mismatched lengths raise ValueError
    with pytest.raises(ValueError, match="Length mismatch"):
        refusal_accuracy([True], [True, False])


def test_single_refusal_accuracy() -> None:
    # Unanswerable refused -> 1.0
    assert single_refusal_accuracy(refused=True, answerable=False) == 1.0
    # Answerable answered -> 1.0
    assert single_refusal_accuracy(refused=False, answerable=True) == 1.0
    # Unanswerable answered -> 0.0
    assert single_refusal_accuracy(refused=False, answerable=False) == 0.0
    # Answerable refused -> 0.0
    assert single_refusal_accuracy(refused=True, answerable=True) == 0.0
