# ADR 0005: macOS Apple Silicon OpenMP Workaround

## Context

On macOS Apple Silicon (`arm64`), both `torch` and `faiss-cpu` bundle their own `libomp.dylib` OpenMP runtime libraries. When both packages are imported into the same Python process (for example, running unit tests, evaluation sweeps, or indexing with Hugging Face embeddings and FAISS), macOS can abort the process with `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized` or suffer severe thread contention across multiple OpenMP thread pools.

## Decision

Set the following environment defaults prior to importing `torch`, `faiss`, or `numpy` in test and CLI/evaluation entrypoints (`tests/conftest.py`, `src/rag/evaluation/runner.py`, and scripts under `scripts/`):

```python
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
```

## Consequences

- **Pros:** Prevents `libomp.dylib` initialization aborts and OpenMP oversubscription when running `pytest`, evaluation scripts, and benchmarks natively on macOS Apple Silicon. Using `setdefault` preserves any explicit operator overrides.
- **Cons:** `KMP_DUPLICATE_LIB_OK=TRUE` suppresses a real duplicate-runtime warning rather than unifying the underlying shared library builds, and `OMP_NUM_THREADS=1` limits OpenMP multi-threading for CPU FAISS calls within a single process. Linux CPU Docker containers do not share the macOS `libomp.dylib` conflict, where these defaults remain harmless.
