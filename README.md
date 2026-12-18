# Invest Telangana Global Summit 2026: RAG Q&A

A Retrieval-Augmented Generation app that answers questions about the
**Invest Telangana Global Summit 2026 Report** (PDF), with page citations,
supporting chunks, and layered guardrails. Built with LangChain, Chroma,
OpenAI, and Streamlit.

## How it works

```
INGESTION (run once)
PDF -> PyMuPDF (tables as markdown, page metadata)
    -> fixed-size chunks with overlap (chunk_id, page, start_index)
    -> OpenAI embeddings -> Chroma (persistent, on disk)

QUERY (per question)
question -> input guardrails (validation, injection check, PII redaction)
         -> Dense search (Chroma) ----+
                                      +-> Reciprocal Rank Fusion (dedupe by chunk_id)
         -> BM25 keyword search ------+
         -> cross-encoder rerank -> top N chunks
         -> relevance threshold (below it: skip the LLM, return "not found")
         -> LLM answer with [p. N] citations
         -> output guardrails (citation, leak, URL, and number checks)
         -> Streamlit UI: answer + cited pages + supporting chunks
```

## Project structure

```
.
├── app.py                 # Streamlit chat UI
├── rag/
│   ├── ingestion.py       # load_pdf: PDF -> one Document per page
│   ├── chunking.py        # chunk_docs: fixed-size chunks with overlap
│   ├── embeddings.py      # OpenAI embedding model
│   ├── store.py     # build / load the Chroma index
│   ├── retrival.py        # dense + BM25 + RRF + cross-encoder rerank
│   ├── generation.py      # hardened prompt, LLM call, citation checks
│   ├── guardrails.py      # input, retrieval, and output guardrails
│   └── pipeline.py        # ties the stages together: ask(question)
├── data/                  # put the PDF here (not committed)
├── storage/               # Chroma index (generated, not committed)
├── .env.example
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
2. Put the report in `data/` as
   `Invest Telangana Global Summit 2026 Report.pdf`.

## Run

**1. Build the index (once, or whenever the PDF or chunk settings change):**

```bash
python -m rag.vectorstore
```

This parses the PDF, chunks it, embeds the chunks, and writes the Chroma
index to `storage/chroma`. Chunk size and overlap are set in the `__main__`
block of `rag/vectorstore.py` (the defaults live in `rag/chunking.py`).

**2. Start the app:**

```bash
streamlit run app.py
```

The first launch downloads the reranker model (about 1.1 GB) from Hugging
Face. After that it loads from the local cache.

## Configuration

All settings come from environment variables (`.env` is loaded automatically;
variables already set in your shell take precedence).

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none (required) | OpenAI key for embeddings and the LLM |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `LLM_MODEL` | `gpt-6-luna` | Chat model |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for the chat model |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker (`BAAI/bge-reranker-base` gives better ranking) |
| `CHROMA_DIR` | `storage/chroma` | Where the index is stored |
| `MIN_RELEVANCE` | `0.05` | Minimum reranker score; below it the LLM is skipped |

> `MIN_RELEVANCE` is calibrated for `bge-reranker-base` (scores 0 to 1). If you
> switch rerankers, check the score range before relying on this threshold.

## Design choices

- **Fixed-size chunking with overlap** (`RecursiveCharacterTextSplitter`).
  It splits per page, so every chunk keeps its page number for citations.
  Tables are extracted as markdown so rows stay together.
- **Hybrid retrieval.** Dense search finds meaning ("most investment" matches
  "led with ~₹4.3 lakh crore"). BM25 finds exact terms (names, numbers,
  acronyms). Reciprocal Rank Fusion merges the two ranked lists.
- **Cross-encoder reranking.** Scores each (question, chunk) pair together, which is
  more accurate than embedding similarity alone.
- **Chroma persistence.** The app opens the saved index at startup, so
  nothing is re-embedded. BM25 is rebuilt in memory from the stored chunks.

## Security and guardrails

| Stage | Protection |
|---|---|
| Secrets | No keys in code or the repo; everything from environment variables; `.env` is git-ignored |
| Input | Length limit, control and invisible character stripping, delimiter-tag stripping, prompt-injection patterns, PII redaction (email, phone, card, ID numbers), per-session rate limit |
| Prompt | Context and question are fenced in tags and treated as data; the prompt forbids following instructions inside them, revealing itself, or answering from outside knowledge |
| Retrieval | Relevance threshold: off-topic questions return "not found" without calling the LLM |
| Output | Citations to pages that were not retrieved are removed; answers containing keys, URLs, or prompt text are blocked; figures that do not appear in the retrieved chunks trigger a visible warning |
| Errors | Users see generic messages; details go to server logs |
| UI | User text and chunk text are rendered as plain text, never as markup |

No guardrail is perfect. Pattern-based injection detection can be bypassed by
rephrasing, so the design also relies on the model having no tools and no
secrets in its context, and on output validation.

