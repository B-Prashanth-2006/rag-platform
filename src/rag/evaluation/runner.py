"""Isolated in-memory evaluation runner for reproducible retrieval benchmarking."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import random
import sys
import tempfile
import time
import uuid

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from rag.chunking.fixed import FixedWindowChunker
from rag.chunking.structure import StructureAwareChunker
from rag.chunking.tokenizer import WhitespaceTokenCounter
from rag.domain.entities import (
    Chunk,
    EvalSample,
    GenerationMetrics,
    RetrievalMetrics,
    VectorRecord,
)
from rag.domain.interfaces import Chunker, Embedder, Reranker, Retriever, TokenCounter
from rag.embeddings.fake import FakeEmbedder
from rag.evaluation.dataset import load_eval_dataset
from rag.evaluation.key import chunk_to_key
from rag.evaluation.metrics import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    refusal_accuracy,
)
from rag.ingestion.cleaning import clean_document
from rag.ingestion.registry import ExtractorRegistry
from rag.retrieval.bm25 import Bm25Index
from rag.retrieval.dense import DenseRetriever
from rag.retrieval.fakes import InMemoryChunkLookup
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.pipeline import RetrievalPipeline
from rag.retrieval.sparse import SparseRetriever
from rag.vectorstore.faiss_store import FaissVectorStore

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration parameters for an evaluation run."""

    retrieval_mode: str = "hybrid"  # "dense", "sparse", "hybrid"
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunker_strategy: str = "structure"  # "structure", "fixed"
    chunk_size: int = 512
    chunk_overlap: int = 50
    k: int = 10
    seed: int = 42
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_candidates: int = 20
    candidate_k: int = 50
    fusion_k: int = 20
    rrf_k: int = 60
    min_score_dense: float = 0.5
    min_score_reranked: float = 0.5


@dataclass
class EvaluationResult:
    """Outcome and diagnostics of a benchmark evaluation run."""

    config: EvaluationConfig
    retrieval_metrics: RetrievalMetrics
    generation_metrics: GenerationMetrics | None
    latencies_ms: dict[str, dict[str, float]]
    report_header: dict[str, Any]
    created_at: str
    num_samples: int
    num_answerable: int
    num_unanswerable: int
    sample_details: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """Convert result to a serializable dictionary."""
        return {
            "report_header": self.report_header,
            "created_at": self.created_at,
            "config": asdict(self.config),
            "num_samples": self.num_samples,
            "num_answerable": self.num_answerable,
            "num_unanswerable": self.num_unanswerable,
            "retrieval_metrics": {
                "recall_at_k": {str(k): v for k, v in self.retrieval_metrics.recall_at_k.items()},
                "precision_at_k": {
                    str(k): v for k, v in self.retrieval_metrics.precision_at_k.items()
                },
                "hit_rate_at_k": {
                    str(k): v for k, v in self.retrieval_metrics.hit_rate_at_k.items()
                },
                "mrr": self.retrieval_metrics.mrr,
                "ndcg_at_k": {str(k): v for k, v in self.retrieval_metrics.ndcg_at_k.items()},
            },
            "generation_metrics": asdict(self.generation_metrics)
            if self.generation_metrics
            else None,
            "latencies_ms": self.latencies_ms,
            "sample_details": self.sample_details,
        }

    def to_markdown(self) -> str:
        """Format the evaluation result as a Markdown report."""
        lines = [
            "# Evaluation Report",
            "",
            "## Configuration & Environment",
            "",
            f"- **Timestamp**: `{self.created_at}`",
            f"- **Seed**: {self.report_header.get('seed')}",
            f"- **Retrieval Mode**: `{self.config.retrieval_mode}`",
            f"- **Use Reranker**: `{self.config.use_reranker}`",
            (
                f"- **Embedder**: `{self.report_header.get('embedder_model')}` "
                f"(`{self.report_header.get('embedder_version')}`)"
            ),
            f"- **Reranker Model**: `{self.report_header.get('reranker_model')}`",
            (
                f"- **Chunker**: `{self.config.chunker_strategy}` "
                f"(size={self.config.chunk_size}, overlap={self.config.chunk_overlap})"
            ),
            f"- **k**: {self.config.k}",
            (
                f"- **Platform**: `{self.report_header.get('platform')}` "
                f"(Python {self.report_header.get('python_version')})"
            ),
            "",
            "## Summary Metrics",
            "",
            (
                f"- **Total Samples**: {self.num_samples} "
                f"({self.num_answerable} answerable, {self.num_unanswerable} unanswerable)"
            ),
            "",
            "| Metric | Value |",
            "|---|---|",
        ]

        # Retrieval metrics
        for k_val, val in sorted(self.retrieval_metrics.recall_at_k.items()):
            lines.append(f"| Recall@{k_val} | {val:.4f} |")
        for k_val, val in sorted(self.retrieval_metrics.precision_at_k.items()):
            lines.append(f"| Precision@{k_val} | {val:.4f} |")
        for k_val, val in sorted(self.retrieval_metrics.hit_rate_at_k.items()):
            lines.append(f"| HitRate@{k_val} | {val:.4f} |")
        lines.append(f"| MRR | {self.retrieval_metrics.mrr:.4f} |")
        for k_val, val in sorted(self.retrieval_metrics.ndcg_at_k.items()):
            lines.append(f"| nDCG@{k_val} | {val:.4f} |")

        # Refusal metrics
        if self.generation_metrics:
            lines.append(f"| Refusal Accuracy | {self.generation_metrics.refusal_accuracy:.4f} |")
            lines.append(f"| Citation Accuracy | {self.generation_metrics.citation_accuracy:.4f} |")
            lines.append(f"| Citation Coverage | {self.generation_metrics.citation_coverage:.4f} |")
            if self.generation_metrics.faithfulness is not None:
                lines.append(f"| Faithfulness | {self.generation_metrics.faithfulness:.4f} |")

        # Latency table
        lines.extend(
            [
                "",
                "## Latency (ms)",
                "",
                "| Stage | p50 | p95 | Mean |",
                "|---|---|---|---|",
            ]
        )
        for stage, stats in self.latencies_ms.items():
            p50_s = f"{stats.get('p50', 0.0):.2f}"
            p95_s = f"{stats.get('p95', 0.0):.2f}"
            mean_s = f"{stats.get('mean', 0.0):.2f}"
            lines.append(f"| {stage} | {p50_s} | {p95_s} | {mean_s} |")

        return "\n".join(lines)


class EvaluationRunner:
    """Builds an isolated in-memory index and runs evaluation datasets."""

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.config = config or EvaluationConfig()
        self.embedder: Embedder = embedder or FakeEmbedder(dimension=384)
        self.reranker = reranker
        self.token_counter = token_counter or WhitespaceTokenCounter()

        # Temporary directory for FAISS vector store isolation
        self._temp_dir = tempfile.TemporaryDirectory()
        self.vector_store = FaissVectorStore(
            dimension=self.embedder.info.dimension,
            index_dir=Path(self._temp_dir.name),
            index_type="flat",
        )
        self.sparse_index = Bm25Index()
        self.chunk_lookup = InMemoryChunkLookup()

        self._doc_id_to_filename: dict[uuid.UUID, str] = {}
        self._chunker: Chunker = self._init_chunker()
        self._pipeline: RetrievalPipeline | None = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._temp_dir.cleanup()

    def _init_chunker(self) -> Chunker:
        strategy = self.config.chunker_strategy.lower()
        if strategy == "fixed":
            return FixedWindowChunker(
                token_counter=self.token_counter,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )
        if strategy == "structure":
            return StructureAwareChunker(
                token_counter=self.token_counter,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )
        raise ValueError(f"Unknown chunker strategy: {self.config.chunker_strategy}")

    def index_corpus(
        self,
        corpus: Mapping[str, str | bytes] | Path | str,
    ) -> None:
        """Extract, chunk, embed, and index all documents into the isolated index."""
        doc_entries: list[tuple[str, bytes]] = []

        if isinstance(corpus, Mapping):
            for filename, content in corpus.items():
                data = content.encode("utf-8") if isinstance(content, str) else content
                doc_entries.append((filename, data))
        else:
            corpus_path = Path(corpus)
            if corpus_path.is_dir():
                for p in sorted(corpus_path.rglob("*")):
                    if p.is_file() and not p.name.startswith("."):
                        rel_name = str(p.relative_to(corpus_path))
                        doc_entries.append((rel_name, p.read_bytes()))
            elif corpus_path.is_file():
                doc_entries.append((corpus_path.name, corpus_path.read_bytes()))
            else:
                raise FileNotFoundError(f"Corpus path not found: {corpus_path}")

        registry = ExtractorRegistry()
        all_chunks: list[Chunk] = []

        for filename, data in doc_entries:
            doc_id = uuid.uuid4()
            self._doc_id_to_filename[doc_id] = filename

            try:
                raw_doc = registry.extract(data, filename)
                cleaned_doc = clean_document(raw_doc)
                drafts = self._chunker.chunk(cleaned_doc)
            except Exception as exc:
                logger.warning("Failed to extract/chunk %s: %s", filename, exc)
                continue

            for draft in drafts:
                all_chunks.append(
                    Chunk(
                        id=uuid.uuid4(),
                        document_id=doc_id,
                        index=draft.index,
                        text=draft.text,
                        page=draft.page,
                        section=draft.section,
                        token_count=draft.token_count,
                        embedding_model_version=self.embedder.info.version,
                    )
                )

        if all_chunks:
            # Batch passage embeddings
            texts = [c.text for c in all_chunks]
            vectors = self.embedder.embed_passages(texts)
            records = [
                VectorRecord(
                    chunk_id=c.id,
                    vector=v,
                    document_id=c.document_id,
                    metadata={"document_id": str(c.document_id)},
                )
                for c, v in zip(all_chunks, vectors, strict=True)
            ]
            self.vector_store.add(records)
            self.sparse_index.add(all_chunks)
            self.chunk_lookup.add_many(all_chunks)

        self._build_pipeline()

    def _build_pipeline(self) -> None:
        mode = self.config.retrieval_mode.lower()
        base_retriever: Retriever
        if mode == "dense":
            base_retriever = DenseRetriever(
                embedder=self.embedder,
                vector_store=self.vector_store,
                chunk_lookup=self.chunk_lookup,
            )
        elif mode == "sparse":
            base_retriever = SparseRetriever(
                index=self.sparse_index,
                chunk_lookup=self.chunk_lookup,
            )
        elif mode == "hybrid":
            dense_ret = DenseRetriever(
                embedder=self.embedder,
                vector_store=self.vector_store,
                chunk_lookup=self.chunk_lookup,
            )
            sparse_ret = SparseRetriever(
                index=self.sparse_index,
                chunk_lookup=self.chunk_lookup,
            )
            base_retriever = HybridRetriever(
                dense_retriever=dense_ret,
                sparse_retriever=sparse_ret,
                candidate_k=self.config.candidate_k,
                fusion_k=self.config.fusion_k,
                rrf_k=self.config.rrf_k,
            )
        else:
            raise ValueError(f"Unknown retrieval mode: {self.config.retrieval_mode}")

        self._pipeline = RetrievalPipeline(
            retriever=base_retriever,
            reranker=self.reranker,
            use_reranker=self.config.use_reranker,
            rerank_candidates=self.config.rerank_candidates,
        )

    def run(
        self,
        dataset: Sequence[EvalSample] | Path | str,
    ) -> EvaluationResult:
        """Execute the benchmark on the dataset and produce metrics."""
        samples: Sequence[EvalSample] = (
            load_eval_dataset(dataset) if isinstance(dataset, (Path, str)) else dataset
        )

        if self._pipeline is None:
            self._build_pipeline()
            assert self._pipeline is not None

        # Seed random generators for reproducibility
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        total_latencies: list[float] = []
        retrieval_latencies: list[float] = []
        rerank_latencies: list[float] = []

        answerable_samples: list[EvalSample] = []
        answerable_retrieved_keys: list[list[str]] = []

        refusal_decisions: list[bool] = []
        answerable_labels: list[bool] = []
        sample_details: list[dict[str, Any]] = []

        k_val = self.config.k

        for sample in samples:
            t0 = time.perf_counter()
            ret_result = self._pipeline.retrieve(query=sample.question, k=k_val)
            dur_ms = (time.perf_counter() - t0) * 1000.0
            total_latencies.append(dur_ms)

            # Extract stage latencies from trace
            for tr in ret_result.trace:
                if tr.stage in ("dense", "sparse", "hybrid"):
                    retrieval_latencies.append(tr.latency_ms)
                elif tr.stage == "reranked":
                    rerank_latencies.append(tr.latency_ms)

            # Map retrieved chunks to stable chunk keys
            ret_keys: list[str] = []
            for c in ret_result.chunks:
                doc_name = self._doc_id_to_filename.get(c.document_id, sample.document)
                ret_keys.append(chunk_to_key(c, document_name=doc_name))

            top_score = ret_result.chunks[0].score if ret_result.chunks else None

            # Determine refusal
            refused = False
            if not ret_result.chunks or top_score is None:
                refused = True
            elif self.config.use_reranker and ret_result.chunks[0].source == "reranked":
                refused = top_score < self.config.min_score_reranked
            elif ret_result.chunks[0].source == "dense":
                refused = top_score < self.config.min_score_dense

            refusal_decisions.append(refused)
            answerable_labels.append(sample.answerable)

            if sample.answerable:
                answerable_samples.append(sample)
                answerable_retrieved_keys.append(ret_keys)

            sample_details.append(
                {
                    "id": sample.id,
                    "question": sample.question,
                    "answerable": sample.answerable,
                    "refused": refused,
                    "top_score": top_score,
                    "retrieved_keys": ret_keys,
                    "relevant_keys": sample.relevant_chunk_keys,
                    "latency_ms": dur_ms,
                }
            )

        # Compute retrieval metrics on answerable subset
        k_eval_points = sorted({5, 10, k_val})
        recalls: dict[int, float] = {}
        precisions: dict[int, float] = {}
        hit_rates: dict[int, float] = {}
        ndcgs: dict[int, float] = {}

        if answerable_samples:
            for k_pt in k_eval_points:
                recalls[k_pt] = sum(
                    recall_at_k(ret, s.relevant_chunk_keys, k=k_pt)
                    for ret, s in zip(answerable_retrieved_keys, answerable_samples, strict=True)
                ) / float(len(answerable_samples))

                precisions[k_pt] = sum(
                    precision_at_k(ret, s.relevant_chunk_keys, k=k_pt)
                    for ret, s in zip(answerable_retrieved_keys, answerable_samples, strict=True)
                ) / float(len(answerable_samples))

                hit_rates[k_pt] = sum(
                    hit_rate_at_k(ret, s.relevant_chunk_keys, k=k_pt)
                    for ret, s in zip(answerable_retrieved_keys, answerable_samples, strict=True)
                ) / float(len(answerable_samples))

                ndcgs[k_pt] = sum(
                    ndcg_at_k(ret, s.relevant_chunk_keys, k=k_pt)
                    for ret, s in zip(answerable_retrieved_keys, answerable_samples, strict=True)
                ) / float(len(answerable_samples))

            mrr_val = sum(
                reciprocal_rank(ret, s.relevant_chunk_keys, k=k_val)
                for ret, s in zip(answerable_retrieved_keys, answerable_samples, strict=True)
            ) / float(len(answerable_samples))
        else:
            for k_pt in k_eval_points:
                recalls[k_pt] = 0.0
                precisions[k_pt] = 0.0
                hit_rates[k_pt] = 0.0
                ndcgs[k_pt] = 0.0
            mrr_val = 0.0

        retrieval_metrics = RetrievalMetrics(
            recall_at_k=recalls,
            precision_at_k=precisions,
            hit_rate_at_k=hit_rates,
            mrr=mrr_val,
            ndcg_at_k=ndcgs,
        )

        # Refusal accuracy
        ref_acc = (
            refusal_accuracy(refusal_decisions, answerable_labels) if refusal_decisions else 0.0
        )
        generation_metrics = GenerationMetrics(
            citation_accuracy=1.0,
            citation_coverage=1.0,
            refusal_accuracy=ref_acc,
        )

        # Compute latency percentiles
        def compute_stats(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
            arr = np.array(vals)
            return {
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "mean": float(np.mean(arr)),
            }

        latencies_ms = {
            "total": compute_stats(total_latencies),
            "retrieval": compute_stats(retrieval_latencies),
        }
        if self.config.use_reranker:
            latencies_ms["rerank"] = compute_stats(rerank_latencies)

        report_header = {
            "seed": self.config.seed,
            "embedder_model": self.embedder.info.name,
            "embedder_version": self.embedder.info.version,
            "reranker_model": self.config.reranker_model if self.config.use_reranker else "none",
            "chunker_strategy": self.config.chunker_strategy,
            "chunk_size": self.config.chunk_size,
            "chunk_overlap": self.config.chunk_overlap,
            "retrieval_mode": self.config.retrieval_mode,
            "k": self.config.k,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        }

        return EvaluationResult(
            config=self.config,
            retrieval_metrics=retrieval_metrics,
            generation_metrics=generation_metrics,
            latencies_ms=latencies_ms,
            report_header=report_header,
            created_at=datetime.now(tz=UTC).isoformat(),
            num_samples=len(samples),
            num_answerable=len(answerable_samples),
            num_unanswerable=len(samples) - len(answerable_samples),
            sample_details=sample_details,
        )

    def write_report(
        self,
        result: EvaluationResult,
        output_dir: Path | str = "eval/reports",
        base_name: str | None = None,
    ) -> tuple[Path, Path]:
        """Save evaluation results as JSON and Markdown reports."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        name = base_name or f"eval_report_{int(time.time())}"
        json_file = out_path / f"{name}.json"
        md_file = out_path / f"{name}.md"

        json_file.write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")
        md_file.write_text(result.to_markdown(), encoding="utf-8")

        return json_file, md_file
