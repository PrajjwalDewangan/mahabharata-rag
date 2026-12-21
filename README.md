# Mahabharata RAG

A grounded retrieval-augmented generation (RAG) explorer over the full 18-parva Kisari Mohan Ganguli (KMG) English translation of the Mahabharata (~13,827 passages), with hybrid search, real-time streaming, clickable inline citations, and a full-section reader.

**Live demo:** [https://mahabharata-rag-three.vercel.app](https://mahabharata-rag-three.vercel.app)

---

## Architecture Evolution: v1 vs. v2

The project was originally built as a monolithic PyTorch + ChromaDB Docker container on Hugging Face Spaces and later re-architected into a lightweight, serverless-ready system with a >95% reduction in memory footprint and sub-second cold starts.

| Component | v1 Architecture (Hugging Face Spaces) | v2 Architecture (Vercel Serverless) | Engineering Rationale |
|---|---|---|---|
| **Runtime Footprint** | ~1.5–2.5 GB RAM · ~4 GB Docker image (PyTorch + 2 local models) | **~90 MB RAM** · ~35 MB compact index data (zero PyTorch) | Enables fast serverless cold starts (<1s) and eliminates heavy container builds |
| **Dense Vector Search** | Local ChromaDB persisted via Git LFS (~170 MB) | **In-process `int8` NumPy matrix** (`10.18 MB`) + HF Inference API query embedding | Per-row symmetric `int8` quantization retains **99.60% Top-5 overlap** vs. `float32` (max cosine error `0.00175`), searches 13,827 vectors in ~34 ms, and removes Git LFS / external DB dependencies |
| **Lexical Search** | In-memory `rank_bm25` (`text.lower().split()`, ~150 MB RAM, ~3s startup) | **SQLite FTS5** (`mahabharata_fts.db`, `24.6 MB`, `porter unicode61`) | Fixes punctuation tokenization bugs, adds Porter stemming, `<5 ms` startup, `<5 MB` RAM, and powers structured Parva/Section lookups |
| **Reranking** | Local `ms-marco-MiniLM-L-6-v2` Cross-Encoder | **Zero-PyTorch Groq listwise reranker** (with optional Jina/Cohere API support) | Jointly ranks top-15 RRF candidates into top-5 without PyTorch overhead |
| **Multi-Turn & Sessions** | Single global `generator.history` singleton; raw follow-up queries sent to retriever | **Stateless API** (`localStorage` per browser) + **history-aware query rewriting** | Prevents cross-user session leakage and resolves pronouns/references before retrieval |
| **Context & Metadata** | Fixed top-5 chunks only | **Jaccard near-duplicate filter**, **top-2 neighbor chunk expansion**, and **18-Parva structured summary table** | Prevents cut-off scenes and solves enumeration queries (e.g., listing all 18 Parvas) |
| **Generation & Delivery** | Blocking `llama-3.1-8b-instant`, single user-role prompt | **SSE streaming `openai/gpt-oss-120b`** (fallback chain: `gpt-oss-20b` → `qwen3.8-27b`), proper `system`/`user`/`assistant` roles | Higher faithfulness, automatic rate-limit resilience, and instant perceived latency |
| **Frontend** | Single static HTML file (no markdown, sources hidden on mobile) | **Vite + React + TypeScript + Tailwind CSS + shadcn/ui** (compiled to `ui/dist/`) | Light/dark themes, safe Markdown rendering, clickable citations, Full Section Reader modal, Parva filter, and mobile Sources sheet |

---

## System Architecture (v2)

```mermaid
flowchart TD
    UI["React + Tailwind + shadcn/ui (ui/dist)<br/>Per-browser history · Parva filter · Section Reader"]
    API["FastAPI Stateless Backend (api/main.py)<br/>POST /chat/stream (SSE) · /parvas · /section"]
    QE["1. History-Aware Query Rewriter (Groq gpt-oss-20b)<br/>Standalone query + 2 KMG epithet variants + Parva summary flag"]

    subgraph Parallel["2. Concurrent Hybrid Search (asyncio.gather)"]
        FTS["SQLite FTS5 (24.6 MB)<br/>Porter stemming · AND-first BM25"]
        DENSE["In-Process int8 Dense Search (10.18 MB)<br/>HF query embed -> batched NumPy dot product"]
    end

    RRF["3. Reciprocal Rank Fusion (k=60) + Jaccard Dedup (>0.78)"]
    RR["4. Listwise Rerank (top 15 -> 5) + Neighbor Expansion + Parva Table"]
    GEN["5. Grounded Streaming Generation (Groq gpt-oss-120b)<br/>Fallbacks: gpt-oss-20b -> qwen3.8-27b · inline citations"]

    UI --> API --> QE
    QE --> FTS & DENSE
    FTS & DENSE --> RRF --> RR --> GEN
    GEN -->|"SSE: status -> sources -> tokens -> done"| UI
```

---

## Pipeline Overview

### 1. Ingestion & Compact Indexing (`ingestion/`)
- Parses raw per-parva KMG text files (`parse.py`, `clean.py`, `chunk.py`) into **13,827 passages** (40–300 words, split at sentence boundaries).
- `build_fts.py` builds `data/mahabharata_fts.db` (24.6 MB): external-content SQLite FTS5 table with `porter unicode61` tokenization, indexed `chunks` table for neighbor/section lookups, and a precomputed `parvas` summary table.
- `build_vectors.py` extracts all 13,827 `all-mpnet-base-v2` (768-dim) embeddings into per-row symmetric `int8` matrices (`data/embeddings_int8.npy` + `data/embeddings_scales.npy`, 10.18 MB total).

### 2. Async Hybrid Retrieval (`retrieval/retriever.py`)
- **History-aware query rewriting & expansion:** Rewrites follow-up questions into standalone queries and generates 2 KMG-aware search variants (character epithets like Arjuna/Dhananjaya/Partha, Bhima/Vrikodara, Karna/Radheya, and archaic phrasing).
- **Concurrent search & RRF:** Runs SQLite FTS5 (AND-first, OR-backfill) and batched `int8` NumPy cosine similarity concurrently via `asyncio.gather`, then fuses ranked lists using Reciprocal Rank Fusion (`k = 60`) with Jaccard near-duplicate filtering (`> 0.78`).
- **Reranking & context enrichment:** Reranks the top 15 candidates down to 5 using a fast Groq listwise reranker (or optional Jina/Cohere API), expands short top-2 hits with adjacent chunks (`chunk_index ± 1`), and injects structured 18-Parva metadata for structural queries.

### 3. Generation & API (`generation/generator.py`, `api/main.py`)
- Stateless FastAPI endpoints: `POST /chat/stream` (SSE), `POST /chat`, `GET /parvas`, `GET /section/{parva_number}/{section_number}`, `GET /section-by-name`, and `GET /health`.
- Strict grounding system prompt with proper `system`/`user`/`assistant` roles, inline `[Parva Name, Section X]` citations, explicit refusal on insufficient context, and automatic HTTP `429` model fallback.

### 4. Frontend (`frontend/` → `ui/dist/`)
- Built with Vite, React, TypeScript, Tailwind CSS, and shadcn/ui (Radix Dialog & Select primitives, Lucide icons).
- Features Parchment Light & Obsidian Dark themes, safe React Markdown rendering (no `dangerouslySetInnerHTML`), clickable citation badges opening a Full Section Reader modal with highlighted passages and Previous/Next section navigation, an 18-Parva filter, expanded query pills, and a mobile Sources slide-over sheet.

---

## Evaluation (`evaluation/`)

Two custom evaluation harnesses (`eval_retrieval.py`, `eval_generation.py`) run against a curated 19-query test set spanning factual events, character deaths, descriptive, motivational, encyclopedic, and ambiguous queries:

- **Retrieval (Recall@5):** Multi-query epithet expansion improved Recall@5 from **55.6% → 66.7%**.
- **Generation (LLM-as-judge, temperature 0, 1–5 scale):**
  - Avg. Faithfulness: **4.06 / 5**
  - Avg. Answer Relevance: **4.11 / 5**

---

## Deployment

Required environment variables (see `.env.example`):
- `GROQ_API_KEY` — Groq API key ([console.groq.com](https://console.groq.com))
- `HF_TOKEN` — Hugging Face token with *Make calls to Inference Providers* enabled ([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)) *(if omitted, gracefully falls back to SQLite FTS5 lexical search)*

### Vercel
1. Import the repository at [vercel.com/new](https://vercel.com/new) and select the FastAPI app root (`/`). Uses `vercel.json` + `api/index.py` to serve both the API and `ui/dist/`.
2. Set `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_FAST_MODEL`, and `HF_TOKEN` in Project Settings → Environment Variables.
3. Deploy.

### Render (Docker Blueprint)
1. In [dashboard.render.com](https://dashboard.render.com), select **New → Blueprint** and connect this repository (uses `render.yaml` + `Dockerfile`).
2. Provide `GROQ_API_KEY` and `HF_TOKEN` when prompted and apply.

---

## Local Development

```bash
# Backend
python -m venv .venv
.venv\Scripts\activate   # or: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add GROQ_API_KEY and HF_TOKEN
uvicorn api.main:app --reload --port 8000
```

```bash
# Frontend (optional — only needed when editing React/Tailwind UI)
cd frontend
npm install
npm run build   # compiles into ../ui/dist/
```

Open [http://localhost:8000](http://localhost:8000).

## Tech Stack
Python · FastAPI · SQLite FTS5 · NumPy (`int8` quantized vectors) · Hugging Face Inference API · Groq (`openai/gpt-oss-120b` / `20b`) · React · TypeScript · Tailwind CSS · shadcn/ui · Vite · Docker · Vercel
