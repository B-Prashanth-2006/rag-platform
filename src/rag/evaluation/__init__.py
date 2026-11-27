"""Evaluation module for measuring retrieval and generation quality."""

from __future__ import annotations

from rag.domain.entities import EvalSample, GenerationMetrics, RetrievalMetrics
from rag.evaluation.dataset import (
    load_eval_dataset,
    save_eval_dataset,
    validate_eval_dataset,
)
from rag.evaluation.key import chunk_to_key, make_chunk_key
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

__all__ = [
    "EvalSample",
    "GenerationMetrics",
    "RetrievalMetrics",
    "chunk_to_key",
    "citation_accuracy",
    "citation_coverage",
    "hit_rate_at_k",
    "load_eval_dataset",
    "make_chunk_key",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "refusal_accuracy",
    "save_eval_dataset",
    "single_refusal_accuracy",
    "sort_retrieved_by_score",
    "validate_eval_dataset",
]
