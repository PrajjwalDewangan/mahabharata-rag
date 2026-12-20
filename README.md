# Mahabharata RAG

A retrieval-augmented generation (RAG) explorer over the full 18-parva Kisari Mohan Ganguli (KMG) English translation of the Mahabharata — grounded strictly in the source text with clickable inline citations and a full-section reader.

**Live demo:** [https://mahabharata-rag-three.vercel.app](https://mahabharata-rag-three.vercel.app)

## What's New in v2 ($0/month, Zero Credit Card, Zero External DB)
- **Zero-PyTorch, Zero-External-DB, ~90 MB RAM:** Replaced PyTorch + Sentence-Transformers + ChromaDB + in-memory BM25 (~2 GB RAM, ~4 GB Docker) with:
  - **SQLite FTS5** (`data/mahabharata_fts.db`, 24.6 MB) for Porter-stemmed BM25 lexical search, structured 18-Parva metadata, and full-section reading.
  - **In-process int8 NumPy vector index** (`data/embeddings_int8.npy`, 10.2 MB) extracted from your existing 13,827 `all-mpnet-base-v2` embeddings — **99.6% top-5 fidelity vs float32**, **~5 ms cosine search**, **no Qdrant/Pinecone/Supabase or credit card needed!**
- **Stateless per-user sessions:** Conversation history is stored per browser in `localStorage` and sent per request — no shared global history across users.
- **History-aware retrieval & KMG query expansion:** Follow-up questions are rewritten into standalone queries with character epithets and KMG phrasing before hybrid search.
- **Stronger RAG quality:** Upgraded default model to `openai/gpt-oss-120b` (with automatic `openai/gpt-oss-20b` fallback), Groq fast listwise reranking, near-duplicate filtering, adjacent-chunk context expansion, and structured 18-Parva lookup.
- **Upgraded UI:** Real-time SSE token streaming, Markdown rendering, **clickable citations**, a **Full Section Reader modal**, Parva filter dropdown, and a mobile Sources drawer.

## Free ($0/month, No Credit Card) Deployment Guide

You only need **2 free keys** (no payment method required for either):
1. `GROQ_API_KEY` — free at [console.groq.com](https://console.groq.com)
2. `HF_TOKEN` — free read-only token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) *(used only to embed the 1-line user query; without it, the app still works in FTS5-only mode)*

### Option A — Vercel Free (Recommended: instant wake, no 15-min sleep, no credit card)
1. Push this repo to GitHub.
2. Import the repo at [vercel.com/new](https://vercel.com/new) (uses `vercel.json` + `api/index.py` automatically).
3. Add `GROQ_API_KEY` and `HF_TOKEN` in Vercel Project Settings → Environment Variables.
4. Click **Deploy**.

### Option B — Render Free (Docker Blueprint, no credit card)
1. Push this repo to GitHub.
2. At [dashboard.render.com](https://dashboard.render.com), click **New → Blueprint** and select this repo (reads `render.yaml` + `Dockerfile`).
3. Fill in `GROQ_API_KEY` and `HF_TOKEN`.
4. Click **Apply**.

## Local Development

```bash
pip install -r requirements.txt
cp .env.example .env
# Add GROQ_API_KEY and HF_TOKEN to .env
uvicorn api.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000).
