# Evaluation

This directory holds evaluation datasets, fixture corpora, and reports for the RAG platform.

## Directory Layout

```
eval/
├── baseline.json          # Committed baseline metrics (Recall@5, MRR)
├── README.md              # This file
├── datasets/
│   ├── sample.jsonl       # Small verified dataset for CI regression gate
│   └── *_unverified.jsonl # Auto-generated candidates (not for CI use)
├── fixtures/
│   └── corpus/            # Small committed corpus for CI (3 plain-text docs)
└── reports/               # Run reports written by scripts/run_eval.py
```

---

## Dataset Format

Every row in a `.jsonl` dataset file must contain:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Stable unique ID for the sample |
| `question` | string | Evaluation question |
| `reference_answer` | string | Gold reference answer |
| `relevant_chunk_keys` | list[str] | Stable chunk keys (`filename:page:sha256[:16]`) |
| `document` | string | Source document filename |
| `answerable` | bool | `false` for unanswerable questions |
| `verified` | bool | `true` only for human-reviewed rows |

> [!IMPORTANT]
> At least **10 % of questions** must be unanswerable (`answerable: false`).
> Unanswerable questions are **excluded** from retrieval metrics (Recall, MRR, nDCG)
> but included in refusal-accuracy evaluation.

---

## Generating Candidate Questions

Use `scripts/build_eval_dataset.py` to produce an `_unverified.jsonl` file from a corpus:

```bash
# With a real LLM (requires Ollama or OpenAI configured in .env)
uv run python scripts/build_eval_dataset.py \
    --corpus eval/fixtures/corpus \
    --output eval/datasets/my_corpus_unverified.jsonl

# Without LLM — deterministic fake for tests and CI
uv run python scripts/build_eval_dataset.py \
    --corpus eval/fixtures/corpus \
    --output eval/datasets/fixture_unverified.jsonl \
    --fake-llm
```

### Available flags

| Flag | Default | Description |
|------|---------|-------------|
| `--corpus` | `eval/fixtures/corpus` | Directory of plain-text corpus files |
| `--output` | `eval/datasets/fixture_unverified.jsonl` | Output JSONL path |
| `--fake-llm` | off | Use deterministic fake LLM (no network) |
| `--num-questions` | one per chunk | Max answerable questions to generate |
| `--chunk-size` | 256 | Chunk size in tokens |
| `--chunk-overlap` | 32 | Overlap in tokens |
| `--unanswerable-ratio` | 0.15 | Target fraction of unanswerable rows |

---

## Manual Verification Step

> [!WARNING]
> **Auto-generated questions must be manually verified before use in the regression gate.**
> Never commit `_unverified.jsonl` rows directly to `sample.jsonl`.

**Verification procedure:**

1. **Open** `eval/datasets/<name>_unverified.jsonl` in any editor.
2. **For each row**, check:
   - The `question` is factual and answerable from the referenced chunk.
   - The `reference_answer` is accurate and contained in the chunk text.
   - The `relevant_chunk_keys` point to the correct chunk (re-compute with
     `make_chunk_key(filename, page, text)` if unsure).
   - Unanswerable rows (`answerable: false`) have empty `relevant_chunk_keys`.
3. **Copy** verified rows into `eval/datasets/<name>_verified.jsonl`, changing
   `"verified": false` to `"verified": true`.
4. **Target at least 50 verified questions** in the final verified dataset, and
   **maintain** the ≥ 10 % unanswerable ratio in the final file.
5. **Commit** only the `_verified.jsonl` file (and update `sample.jsonl` for CI if
   replacing the fixture dataset).

---

## Regression Gate

`eval/baseline.json` stores the **accepted** Recall@5 and MRR values:

```json
{
  "recall_at_5": 1.0,
  "mrr": 1.0,
  "config_note": "fixture corpus, FakeEmbedder, hybrid, k=5, seed=42"
}
```

Run the gate locally:

```bash
make eval-check
# or with a custom tolerance:
uv run python scripts/eval_check.py --tolerance 0.05
```

The gate **fails** (exit code 1) when any metric drops more than `tolerance` (default **0.03**)
below its baseline value.

### Updating the baseline

When a configuration change intentionally improves metrics, regenerate the baseline:

1. Run the full evaluation and inspect the report under `eval/reports/`.
2. Update `eval/baseline.json` with the new accepted values.
3. Commit the updated baseline alongside the config change.

> [!CAUTION]
> **Never lower the baseline to paper over a regression.**
> Only raise (or confirm) metric values after verifying the change is intentional.

---

## CI Eval Job

`.github/workflows/eval.yml` runs `make eval-check` on every push and pull-request
to `main`.  It uses the fixture corpus and `FakeEmbedder` — no network access,
no model downloads, no Docker required.
