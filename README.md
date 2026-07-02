# Vietnamese Stock News RAG Assistant

A clean, reproducible Vietnamese stock-news Retrieval-Augmented Generation prototype. The assistant crawls Vietnamese stock market news from VnExpress URLs, preprocesses Vietnamese text, builds embeddings with `sentence-transformers/LaBSE`, retrieves relevant context with FAISS, BM25, or hybrid retrieval, and generates answers with Gemini when a user provides their own API key.

## Problem Statement

Vietnamese stock news is scattered across daily articles. This project explores whether a lightweight RAG pipeline can answer Vietnamese questions about recently crawled stock-market news while showing the retrieved source URLs.

This is a prototype for NLP/RAG/LLM application portfolio work, not financial advice.

## Dataset and Source Notes

The repository includes only `data/sample_urls.txt`, a small list of public article URLs. Full crawled article text is not committed to GitHub. Local crawl outputs are written to ignored folders such as `data/raw/`, `data/processed/`, and `outputs/`.

Users should check website terms and use polite crawl delays before collecting data.

## RAG Pipeline

1. `src/crawler.py` reads VnExpress article URLs and writes local JSONL crawl output.
2. `src/preprocess.py` cleans Vietnamese text and tokenizes with `underthesea` when available.
3. `src/embeddings.py` chunks documents and builds LaBSE embeddings.
4. `src/retriever.py` supports BM25, FAISS dense retrieval, and hybrid retrieval.
5. `src/generator.py` calls Gemini using `GOOGLE_API_KEY` or `GEMINI_API_KEY` from the environment.
6. `src/rag_pipeline.py` provides a reusable `RAGPipeline` runtime that initializes the retriever and generator once.

## Retrieval Methods

- **FAISS**: dense retrieval over LaBSE embeddings.
- **BM25**: sparse lexical retrieval with `rank-bm25` and a lightweight fallback.
- **Hybrid**: combines normalized FAISS and BM25 scores.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment Variables

Copy the example environment file and add your own Gemini key:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Then edit `.env`:

```text
GOOGLE_API_KEY=your_google_gemini_api_key_here
# or
GEMINI_API_KEY=your_google_gemini_api_key_here
```

Never commit `.env` to GitHub.

## Data Preparation

Crawl the sample URLs:

```bash
python -m src.crawler --config configs/default.yaml
```

Preprocess crawled articles:

```bash
python -m src.preprocess --config configs/default.yaml
```

Build chunks and embeddings:

```bash
python -m src.embeddings --config configs/default.yaml
```

## Usage

Ask a question:

```bash
python -m src.rag_pipeline --config configs/default.yaml --question "VN-Index hôm nay biến động như thế nào?"
```

Run retrieval-only mode without calling Gemini:

```bash
python -m src.rag_pipeline --config configs/default.yaml --question "VN-Index hôm nay biến động như thế nào?" --retrieval-only
```

Run the Streamlit demo app:

```bash
streamlit run app.py
```

If no Gemini key is available, the project runs in retrieval-only mode and returns retrieved sources instead of a generated answer. The default model and generation settings are configured in `configs/default.yaml`; change `generation.model_name` if your API key has access to a different Gemini model.

## Streamlit Demo UI

Run the portfolio demo app from the project root:

```bash
streamlit run app.py
```

The UI shows:

- Question input with example Vietnamese stock-news questions.
- Retrieval-only mode or full RAG mode with Gemini.
- Retrieved source cards with rank, title, URL, retrieval score, and optional context snippets.
- Latency breakdown with pipeline initialization shown separately from per-query retrieval and generation time.
- System status for `.env`, Gemini key availability, processed documents, and embeddings.
- Lightweight session-state chat history.

Full RAG requires your own Gemini API key in `.env` and locally generated data/embeddings. Raw crawled article data, processed documents, embeddings, vector indexes, outputs, and API keys are excluded from GitHub.

## Evaluation

Create a CSV such as `reports/eval_samples.csv` with columns:

```text
question,reference_answer,expected_source_url,candidate_answer
```

Run retrieval evaluation:

```bash
python evaluation/retrieval_eval.py --config configs/default.yaml --input reports/eval_samples.csv
```

Run auxiliary ROUGE evaluation after adding `candidate_answer` values:

```bash
python evaluation/rouge_eval.py --input reports/eval_samples.csv
```

Run retrieval-only latency evaluation:

```bash
python evaluation/latency_eval.py --config configs/default.yaml --input reports/eval_samples.csv
```

Run full-RAG latency evaluation:

```bash
python evaluation/latency_eval.py --config configs/default.yaml --input reports/eval_samples.csv --full-rag
```

Probe Gemini latency without retrieval:

```bash
python evaluation/gemini_latency_probe.py --config configs/default.yaml --prompt "VN-Index hôm nay biến động như thế nào?"
```

Latency reports separate one-time pipeline initialization from per-query retrieval and generation time. Retrieval latency is the main stable local benchmark. Full-RAG latency depends on the external Gemini API, network conditions, model availability, and quota.


## Troubleshooting

If the app or embedding pipeline fails with:

```text
ModuleNotFoundError: No module named 'torchvision'
```

install the missing PyTorch vision package in the active environment:

```bash
python -m pip install torchvision
```

This can happen because `sentence-transformers` depends on `transformers`, and newer `transformers` releases include optional vision modules such as ZoeDepth. Even though this project uses text embeddings, the package import path may still require `torchvision` in some environments.

## Results

Final results are preliminary. The old notebook's exploratory ROUGE scores are not presented as final results because the rebuilt repository needs a clean, reproducible evaluation set.

See [reports/results.md](reports/results.md).

## Project Structure

```text
vietnamese-stock-news-rag/
  README.md
  LICENSE
  requirements.txt
  .env.example
  .gitignore
  configs/default.yaml
  src/
  evaluation/
  app.py
  data/
  notebooks/
  reports/
  assets/
```

## Limitations

- The project depends on crawlable public pages and may break if page structure changes.
- Gemini generation requires the user's own API key and may be slow or unavailable depending on external API conditions.
- ROUGE is only an auxiliary metric for RAG answers.
- The default sample URL list is small and intended for reproducibility, not comprehensive market coverage.
- This project is not financial advice.

## Future Work

- Add a larger manually reviewed evaluation set.
- Add reranking with a cross-encoder.
- Add a Streamlit or Gradio UI as an optional extra.
- Add citation formatting and answer confidence checks.
- Add scheduled crawling with deduplication.
