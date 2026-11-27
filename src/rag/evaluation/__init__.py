"""Evaluation module for measuring retrieval and generation quality."""

from __future__ import annotations

from rag.domain.entities import EvalSample, GenerationMetrics, RetrievalMetrics
from rag.evaluation.ablation import (
    AblationResult,
    AblationRow,
    generate_default_ablation_grid,
    run_ablation_grid,
)
from rag.evaluation.calibration import CalibrationResult, calibrate_thresholds
from rag.evaluation.dataset import (
    load_eval_dataset,
    save_eval_dataset,
    validate_eval_dataset,
)
from rag.evaluation.gate import BaselineMetrics, check_regression, load_baseline, save_baseline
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
from rag.evaluation.runner import EvaluationConfig, EvaluationResult, EvaluationRunner

__all__ = [
    "AblationResult",
    "AblationRow",
    "BaselineMetrics",
    "CalibrationResult",
    "EvalSample",
    "EvaluationConfig",
    "EvaluationResult",
    "EvaluationRunner",
    "GenerationMetrics",
    "RetrievalMetrics",
    "calibrate_thresholds",
    "check_regression",
    "chunk_to_key",
    "citation_accuracy",
    "citation_coverage",
    "generate_default_ablation_grid",
    "hit_rate_at_k",
    "load_eval_dataset",
    "load_baseline",
    "make_chunk_key",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "refusal_accuracy",
    "run_ablation_grid",
    "save_eval_dataset",
    "save_baseline",
    "single_refusal_accuracy",
    "sort_retrieved_by_score",
    "validate_eval_dataset",
]
