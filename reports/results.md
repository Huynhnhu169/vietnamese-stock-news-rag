# Results

The current numbers are preliminary and use a small manually created evaluation set in `reports/eval_samples.csv`. They are useful for smoke testing the rebuilt pipeline, not for final model claims.

The original notebook contained exploratory ROUGE and latency values, but they are not reported here as final results because the evaluation protocol needs to be reproducible from a clean evaluation set.

## Preliminary Retrieval Evaluation

| Metric | Value | Notes |
|---|---:|---|
| Samples | 8 | Small manually created evaluation file |
| Top K | 3 | From `configs/default.yaml` |
| Recall@K | 1.0000 | Expected source URL retrieved within top 3 |
| Precision@K | 0.3333 | One expected URL per question, top 3 retrieved contexts |
| MRR | 0.8750 | Ranking quality for expected source URL |

## Preliminary Latency Evaluation

Measured locally with the rebuilt evaluator, which initializes `RAGPipeline` once and reports pipeline setup separately from per-query latency.

| Metric | Retrieval-only | Full RAG |
|---|---:|---:|
| Questions | 8 | 8 |
| Pipeline init seconds | 11.2289 | 11.2533 |
| Retriever build seconds | 9.5433 | 9.7109 |
| Generator init seconds | 1.6856 | 1.5423 |
| Retrieval search avg seconds/query | 0.1192 | 0.1079 |
| Retrieval search p50 seconds/query | 0.0497 | 0.0650 |
| Retrieval search p95 seconds/query | 0.4155 | 0.2495 |
| Generation avg seconds/query | N/A | 6.9311 |
| Generation p50 seconds/query | N/A | 5.7222 |
| Generation p95 seconds/query | N/A | 12.3662 |
| Total query avg seconds/query | 0.1192 | 7.0392 |
| Total query p50 seconds/query | 0.0497 | 5.7827 |
| Total query p95 seconds/query | 0.4155 | 12.4454 |

## Gemini Latency Probe

Standalone Gemini probe without retrieval:

| Metric | Value |
|---|---:|
| Model | gemini-3.5-flash |
| Prompt characters | 39 |
| Approximate prompt tokens | 10 |
| Generation seconds | 6.5663 |
| Output length | 644 |

## Streamlit UI Note

The Streamlit demo uses the reusable `RAGPipeline` runtime through `st.cache_resource`, so pipeline initialization, retriever construction, and LaBSE loading are cached instead of repeated for every question. The UI displays pipeline initialization time separately from per-query retrieval and generation latency.
## Important Latency Note

The previous full-RAG latency measurement is invalid because it rebuilt the retriever and reloaded LaBSE for each question. New latency reports separate one-time `pipeline_init_seconds`, `retriever_build_seconds`, and `generator_init_seconds` from per-query retrieval and generation time.

Retrieval latency is the main stable local benchmark. Full-RAG latency depends on the external Gemini API, network conditions, model availability, and quota.

## Planned Evaluation

| Metric | Purpose | Status |
|---|---|---|
| Recall@K | Whether the expected source URL is retrieved | Preliminary |
| Precision@K | Fraction of retrieved contexts matching expected source | Preliminary |
| MRR | Ranking quality for expected source URL | Preliminary |
| ROUGE | Auxiliary comparison against reference answers | TODO: requires candidate answers |
| Retrieval latency | Retrieval-only response time | Preliminary |
| Full RAG latency | Retrieval plus Gemini generation time | Preliminary, API-dependent |

## Notes

- ROUGE should be treated as auxiliary for RAG QA.
- Full crawled article text and generated embeddings are excluded from GitHub.
- Users must provide their own Gemini API key in `.env`.