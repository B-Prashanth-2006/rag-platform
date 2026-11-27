"""Pure metric functions for retrieval and generation evaluation."""

from __future__ import annotations

import math
from collections.abc import Collection, Container, Sequence

# ============================================================================
# Retrieval Metrics
# ============================================================================


def precision_at_k(
    retrieved: Sequence[str],
    relevant: Container[str],
    k: int,
) -> float:
    """Compute Precision@k: fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not retrieved:
        return 0.0

    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / float(k)


def recall_at_k(
    retrieved: Sequence[str],
    relevant: Collection[str],
    k: int,
) -> float:
    """Compute Recall@k: fraction of all relevant items retrieved in top-k."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant or not retrieved:
        return 0.0

    top_k = retrieved[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / float(len(relevant))


def hit_rate_at_k(
    retrieved: Sequence[str],
    relevant: Container[str],
    k: int,
) -> float:
    """Compute Hit Rate@k (Hit@k): 1.0 if at least one relevant item is in top-k, else 0.0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not retrieved:
        return 0.0

    top_k = retrieved[:k]
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: Container[str],
    k: int | None = None,
) -> float:
    """Compute Reciprocal Rank: 1 / rank of first relevant item in retrieved (up to k)."""
    if k is not None and k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not retrieved:
        return 0.0

    items = retrieved[:k] if k is not None else retrieved
    for rank, item in enumerate(items, start=1):
        if item in relevant:
            return 1.0 / float(rank)
    return 0.0


def mean_reciprocal_rank(
    rankings: Sequence[Sequence[str]],
    relevants: Sequence[Container[str]],
    k: int | None = None,
) -> float:
    """Compute Mean Reciprocal Rank (MRR) across multiple queries."""
    if not rankings or not relevants:
        return 0.0
    if len(rankings) != len(relevants):
        raise ValueError(
            f"Length mismatch: {len(rankings)} rankings and {len(relevants)} relevant sets"
        )

    total_rr = sum(
        reciprocal_rank(retrieved, relevant, k=k)
        for retrieved, relevant in zip(rankings, relevants, strict=True)
    )
    return total_rr / float(len(rankings))


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Collection[str],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank cutoff k (binary relevance)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant or not retrieved:
        return 0.0

    # DCG@k calculation
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    # IDCG@k calculation (ideal placement of all relevant items)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    if idcg <= 0.0:
        return 0.0

    return dcg / idcg


def sort_retrieved_by_score(candidates: Sequence[tuple[str, float]]) -> list[str]:
    """Sort candidate items by descending score, breaking ties deterministically by item ID."""
    return [item for item, _ in sorted(candidates, key=lambda x: (-x[1], x[0]))]


# ============================================================================
# Generation Metrics
# ============================================================================


def citation_accuracy(
    cited_keys: Sequence[str],
    relevant_keys: Container[str],
) -> float:
    """Compute citation accuracy: fraction of cited passages that are actually relevant.

    If no citations were generated:
    - Returns 1.0 if no relevant passages exist (e.g. valid refusal).
    - Returns 0.0 if relevant passages were expected.
    """
    if not cited_keys:
        return 1.0 if not relevant_keys else 0.0

    valid_citations = sum(1 for key in cited_keys if key in relevant_keys)
    return valid_citations / float(len(cited_keys))


def citation_coverage(
    cited_keys: Sequence[str],
    relevant_keys: Collection[str],
) -> float:
    """Compute citation coverage: fraction of ground-truth relevant passages cited.

    If no relevant passages exist:
    - Returns 1.0 if no citations were generated.
    - Returns 0.0 if spurious citations were generated.
    """
    if not relevant_keys:
        return 1.0 if not cited_keys else 0.0
    if not cited_keys:
        return 0.0

    cited_set = set(cited_keys)
    covered = sum(1 for key in relevant_keys if key in cited_set)
    return covered / float(len(relevant_keys))


def single_refusal_accuracy(refused: bool, answerable: bool) -> float:
    """Return 1.0 if refusal decision is correct, else 0.0."""
    return 1.0 if refused == (not answerable) else 0.0


def refusal_accuracy(
    refused: Sequence[bool],
    answerable: Sequence[bool],
) -> float:
    """Compute refusal accuracy across samples: fraction of correct refusal decisions."""
    if not refused or not answerable:
        return 0.0
    if len(refused) != len(answerable):
        raise ValueError(
            f"Length mismatch: {len(refused)} refusal predictions and "
            f"{len(answerable)} answerable labels"
        )

    correct = sum(single_refusal_accuracy(r, a) for r, a in zip(refused, answerable, strict=True))
    return correct / float(len(refused))
