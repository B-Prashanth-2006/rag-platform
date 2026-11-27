"""Ablation grid benchmark for comparing retrieval, chunking, and reranking configurations."""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.domain.entities import EvalSample
from rag.domain.interfaces import Embedder, Reranker, TokenCounter
from rag.evaluation.dataset import load_eval_dataset
from rag.evaluation.runner import EvaluationConfig, EvaluationRunner

logger = logging.getLogger(__name__)


@dataclass
class AblationRow:
    """Evaluation metrics and latencies for a single configuration in the ablation grid."""

    config_name: str
    retrieval_mode: str
    use_reranker: bool
    chunker_strategy: str
    chunk_size: int
    recall_at_5: float
    mrr: float
    ndcg_at_10: float
    p50_latency_ms: float
    p95_latency_ms: float
    faithfulness: float | None = None


@dataclass
class AblationResult:
    """Aggregated output from running the ablation grid."""

    rows: list[AblationRow]
    report_header: dict[str, Any]
    created_at: str

    def to_markdown(self) -> str:
        """Format the ablation table as a Markdown report."""
        lines = [
            "# Ablation Grid Report",
            "",
            "## Environment & Configuration",
            "",
            f"- **Timestamp**: `{self.created_at}`",
            f"- **Embedder**: `{self.report_header.get('embedder_model')}`",
            (
                f"- **Platform**: `{self.report_header.get('platform')}` "
                f"(Python {self.report_header.get('python_version')})"
            ),
            "",
            (
                "| Config | Recall@5 | MRR | nDCG@10 | "
                "p50 Latency (ms) | p95 Latency (ms) | Faithfulness |"
            ),
            "|---|---|---|---|---|---|---|",
        ]

        for r in self.rows:
            faith_str = f"{r.faithfulness:.4f}" if r.faithfulness is not None else "N/A"
            lines.append(
                f"| {r.config_name} | {r.recall_at_5:.4f} | {r.mrr:.4f} | {r.ndcg_at_10:.4f} | "
                f"{r.p50_latency_ms:.2f} | {r.p95_latency_ms:.2f} | {faith_str} |"
            )

        return "\n".join(lines)

    def to_json(self) -> dict[str, Any]:
        """Convert ablation outcome to a serializable dictionary."""
        return {
            "report_header": self.report_header,
            "created_at": self.created_at,
            "rows": [asdict(r) for r in self.rows],
        }


def make_config_name(cfg: EvaluationConfig) -> str:
    """Generate a readable descriptive name for a config in the grid."""
    rerank_suffix = "+reranker" if cfg.use_reranker else ""
    return f"{cfg.retrieval_mode}{rerank_suffix}-{cfg.chunker_strategy}-{cfg.chunk_size}"


def generate_default_ablation_grid() -> list[EvaluationConfig]:
    """Build the canonical fixed ablation grid.

    Grid combinations:
    - Retrieval modes: dense, sparse, hybrid, hybrid + reranker
    - Chunk sizes: 128, 256, 512
    - Chunker: structure vs fixed
    """
    retrieval_modes: list[tuple[str, bool]] = [
        ("dense", False),
        ("sparse", False),
        ("hybrid", False),
        ("hybrid", True),
    ]
    chunk_sizes = [128, 256, 512]
    chunker_strategies = ["structure", "fixed"]

    configs: list[EvaluationConfig] = []
    for mode, rerank in retrieval_modes:
        for strat in chunker_strategies:
            for size in chunk_sizes:
                configs.append(
                    EvaluationConfig(
                        retrieval_mode=mode,
                        use_reranker=rerank,
                        chunker_strategy=strat,
                        chunk_size=size,
                        chunk_overlap=max(size // 10, 10),
                        k=10,
                    )
                )

    return configs


def run_ablation_grid(
    corpus: Mapping[str, str | bytes] | Path | str,
    dataset: Sequence[EvalSample] | Path | str,
    configs: Sequence[EvaluationConfig] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    token_counter: TokenCounter | None = None,
    output_dir: Path | str | None = "eval/reports",
    report_name: str | None = None,
) -> AblationResult:
    """Execute the ablation grid benchmarks across configurations."""
    samples: Sequence[EvalSample] = (
        load_eval_dataset(dataset) if isinstance(dataset, (Path, str)) else dataset
    )

    grid = list(configs) if configs is not None else generate_default_ablation_grid()
    rows: list[AblationRow] = []

    for cfg in grid:
        runner = EvaluationRunner(
            config=cfg,
            embedder=embedder,
            reranker=reranker,
            token_counter=token_counter,
        )
        runner.index_corpus(corpus)
        result = runner.run(samples)

        cfg_name = make_config_name(cfg)
        rec5 = result.retrieval_metrics.recall_at_k.get(5, 0.0)
        mrr = result.retrieval_metrics.mrr
        ndcg10 = result.retrieval_metrics.ndcg_at_k.get(10, 0.0)

        tot_lat = result.latencies_ms.get("total", {})
        p50 = tot_lat.get("p50", 0.0)
        p95 = tot_lat.get("p95", 0.0)

        faith = None
        if result.generation_metrics and result.generation_metrics.faithfulness is not None:
            faith = result.generation_metrics.faithfulness

        rows.append(
            AblationRow(
                config_name=cfg_name,
                retrieval_mode=cfg.retrieval_mode,
                use_reranker=cfg.use_reranker,
                chunker_strategy=cfg.chunker_strategy,
                chunk_size=cfg.chunk_size,
                recall_at_5=rec5,
                mrr=mrr,
                ndcg_at_10=ndcg10,
                p50_latency_ms=p50,
                p95_latency_ms=p95,
                faithfulness=faith,
            )
        )

    embedder_name = embedder.info.name if embedder else "default"
    header = {
        "embedder_model": embedder_name,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "num_configs": len(rows),
    }

    ablation_result = AblationResult(
        rows=rows,
        report_header=header,
        created_at=datetime.now(tz=UTC).isoformat(),
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        base = report_name or f"ablation_{int(time.time())}"
        (out_p / f"{base}.json").write_text(
            json.dumps(ablation_result.to_json(), indent=2), encoding="utf-8"
        )
        (out_p / f"{base}.md").write_text(ablation_result.to_markdown(), encoding="utf-8")

    return ablation_result
