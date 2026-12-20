"""
Lightweight, zero-PyTorch, zero-external-DB async hybrid retriever for Mahabharata RAG.

Combines:
  1. SQLite FTS5 (Porter-stemmed BM25 lexical search + structured Parva/Section lookup)
  2. In-process int8 quantized NumPy dense search (10.18 MB, 13,827 x 768 all-mpnet-base-v2
     vectors, 99.6% top-5 fidelity vs float32, ~5 ms search) + HF Inference API query embedding
  3. History-aware query contextualization + epithet/KMG-style multi-query expansion (Groq)
  4. Reciprocal Rank Fusion (RRF) + near-duplicate filtering
  5. Zero-PyTorch reranking (Jina / Cohere if configured, else Groq fast listwise reranker)
  6. Adjacent chunk context expansion from SQLite for complete narrative scenes
"""

import asyncio
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_DB_PATH = ROOT / "data" / "mahabharata_fts.db"
DEFAULT_VECTORS_PATH = ROOT / "data" / "embeddings_int8.npy"
DEFAULT_SCALES_PATH = ROOT / "data" / "embeddings_scales.npy"

HF_TOKEN = os.getenv("HF_TOKEN", "") or os.getenv("HUGGINGFACE_API_KEY", "")
HF_EMBED_MODEL = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")
HF_EMBED_URL = (
    f"https://router.huggingface.co/hf-inference/models/{HF_EMBED_MODEL}"
    "/pipeline/feature-extraction"
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

JINA_API_KEY = os.getenv("JINA_API_KEY", "")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")

DENSE_TOP_K = 20
FTS_TOP_K = 20
RRF_TOP_K = 15
FINAL_TOP_N = 5
RRF_K = 60

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "did", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "him", "his",
    "how", "i", "in", "into", "is", "it", "its", "me", "my", "of", "on",
    "or", "she", "that", "the", "their", "them", "they", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "whom", "why", "with",
    "about", "tell", "explain", "describe", "mahabharata",
}

QUERY_EXPANSION_PROMPT = """You are a search query optimizer for the Kisari Mohan Ganguli (KMG) English translation of the Mahabharata.

Conversation history (most recent last):
{history}

Current user question:
{query}

Produce ONLY valid JSON with these exact keys:
{{
  "standalone_query": "<rewrite the user's question so it is self-contained using conversation history if it has pronouns/follow-ups; otherwise keep it essentially as-is>",
  "search_queries": [
    "<variant 1: use character epithets/alternate names if certain (e.g., Arjuna=Dhananjaya/Partha/Phalguna, Bhima=Vrikodara/Bhimasena, Krishna=Vasudeva/Keshava, Karna=Radheya/Suta's son, Duryodhana=Suyodhana, Bhishma=Ganga's son, Draupadi=Panchali/Yajnaseni, Yudhishthira=Ajatasatru/Dharmaraja)>",
    "<variant 2: use KMG archaic phrasing (e.g. 'slain', 'slaughter', 'fell down', 'cast off body', 'ascended to heaven', 'dice match', 'vow')>"
  ],
  "needs_parva_summary": <true ONLY if the user asks to list all parvas, count parvas/sections, or asks about the overall structure/length of the epic; otherwise false>
}}

Rules:
- Never mix up characters or invent parva/section numbers not in the question.
- Keep each query concise (under 15 words).
- Output ONLY raw JSON, no markdown fences or explanation."""

LISTWISE_RERANK_PROMPT = """You are a strict relevance reranker for passages from the Mahabharata (KMG translation).

Question: {query}

Below are {n} candidate passages indexed 0 to {last_idx}.
Select the {top_n} passage indices that MOST DIRECTLY answer or provide primary evidence for the question.
Prioritize passages that actually narrate the event/answer asked about (not mere passing mentions or unrelated battles).

Candidates:
{candidates}

Respond with ONLY valid JSON of the form {{"indices": [3, 0, 7, 1, 5]}} ordered from most relevant to least relevant."""


def _clean_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _jaccard(a: str, b: str) -> float:
    sa = set(_clean_tokens(a))
    sb = set(_clean_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _strip_json_fences(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


class MahabharataRetriever:
    """Async hybrid retriever backed by SQLite FTS5 + in-process int8 NumPy vectors."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        vectors_path: str | Path = DEFAULT_VECTORS_PATH,
        scales_path: str | Path = DEFAULT_SCALES_PATH,
    ):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"SQLite FTS5 database not found at {self.db_path}. "
                "Run: python ingestion/build_fts.py"
            )

        self.conn = sqlite3.connect(
            f"file:{self.db_path}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        self.conn.row_factory = sqlite3.Row

        # Load compact int8 vector index (~10.2 MB RAM)
        self.embeddings_int8: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        self.parva_by_id: np.ndarray | None = None

        vpath = Path(vectors_path)
        spath = Path(scales_path)
        if vpath.exists() and spath.exists():
            self.embeddings_int8 = np.load(vpath)
            self.scales = np.load(spath).astype(np.float32)
            rows = self.conn.execute(
                "SELECT id, parva_name FROM chunks ORDER BY id ASC"
            ).fetchall()
            self.parva_by_id = np.array([r["parva_name"] for r in rows], dtype=object)

        self.dense_enabled = bool(
            self.embeddings_int8 is not None and (os.getenv("HF_TOKEN") or HF_TOKEN)
        )
        self._http: httpx.AsyncClient | None = None

        mode = (
            "Hybrid (in-process int8 vectors + SQLite FTS5)"
            if self.dense_enabled
            else "SQLite FTS5 only (set HF_TOKEN to enable dense vector search)"
        )
        print(f"Retriever ready — mode: {mode}")

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=20.0)
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
        self.conn.close()

    # ── Structured Metadata & Full Section Reader ─────────────────────────────

    def list_parvas(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT parva_number, parva_name, section_count, chunk_count, word_count
            FROM parvas
            ORDER BY parva_number ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def format_parva_summary(self) -> str:
        parvas = self.list_parvas()
        total_sections = sum(p["section_count"] for p in parvas)
        total_chunks = sum(p["chunk_count"] for p in parvas)
        lines = [
            f"The Mahabharata (KMG translation) consists of {len(parvas)} major Parvas "
            f"({total_sections:,} sections, {total_chunks:,} indexed passages):"
        ]
        for p in parvas:
            lines.append(
                f"{p['parva_number']}. {p['parva_name']} — {p['section_count']} sections"
            )
        return "\n".join(lines)

    def get_section(self, parva_number: int, section_number: int) -> dict[str, Any] | None:
        rows = self.conn.execute(
            """
            SELECT id, parva_number, parva_name, section_number, section_heading, chunk_index, text
            FROM chunks
            WHERE parva_number = ? AND section_number = ?
            ORDER BY chunk_index ASC
            """,
            (parva_number, section_number),
        ).fetchall()
        if not rows:
            return None
        first = rows[0]
        return {
            "parva_number": first["parva_number"],
            "parva_name": first["parva_name"],
            "section_number": first["section_number"],
            "section_heading": first["section_heading"],
            "chunks": [
                {"chunk_index": r["chunk_index"], "text": r["text"]}
                for r in rows
            ],
            "full_text": "\n\n".join(r["text"] for r in rows),
        }

    def get_section_by_name(self, parva_name: str, section_number: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT parva_number FROM parvas WHERE LOWER(parva_name) = LOWER(?) LIMIT 1",
            (parva_name.strip(),),
        ).fetchone()
        if not row:
            row = self.conn.execute(
                "SELECT parva_number FROM parvas WHERE LOWER(parva_name) LIKE LOWER(?) LIMIT 1",
                (f"%{parva_name.strip()}%",),
            ).fetchone()
        if not row:
            return None
        return self.get_section(row["parva_number"], section_number)

    def expand_with_neighbors(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach neighboring chunk text (chunk_index ± 1) for top-2 short passages."""
        expanded = []
        for idx, c in enumerate(chunks):
            c_copy = dict(c)
            if idx < 2 and len(c["text"].split()) < 180:
                neighbors = self.conn.execute(
                    """
                    SELECT chunk_index, text
                    FROM chunks
                    WHERE parva_number = ? AND section_number = ?
                      AND chunk_index BETWEEN ? AND ?
                    ORDER BY chunk_index ASC
                    """,
                    (
                        c["parva_number"],
                        c["section_number"],
                        max(0, c["chunk_index"] - 1),
                        c["chunk_index"] + 1,
                    ),
                ).fetchall()
                combined = (
                    "\n".join(n["text"] for n in neighbors)
                    if len(neighbors) > 1
                    else c["text"]
                )
                c_copy["context_text"] = combined[:1800]
            else:
                c_copy["context_text"] = c["text"][:1400]
            expanded.append(c_copy)
        return expanded

    # ── SQLite FTS5 Lexical Search ────────────────────────────────────────────

    def _build_fts_queries(self, query: str) -> tuple[str, str]:
        tokens = [t for t in _clean_tokens(query) if len(t) > 1 and t not in STOPWORDS]
        if not tokens:
            tokens = [t for t in _clean_tokens(query) if len(t) > 0]
        if not tokens:
            return "", ""

        safe = [f'"{t}"' for t in tokens[:12]]
        and_q = " AND ".join(safe) if len(safe) >= 2 else safe[0]
        or_q = " OR ".join(safe)
        return and_q, or_q

    def _run_fts_sql(
        self, fts_expr: str, top_k: int, parva_filter: str | None = None
    ) -> list[dict[str, Any]]:
        if not fts_expr:
            return []
        try:
            if parva_filter:
                rows = self.conn.execute(
                    """
                    SELECT c.id, c.parva_number, c.parva_name, c.section_number,
                           c.section_heading, c.chunk_index, c.text,
                           bm25(chunks_fts, 1.0, 0.3, 0.5) AS rank_score
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ? AND c.parva_name = ?
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (fts_expr, parva_filter, top_k),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    """
                    SELECT c.id, c.parva_number, c.parva_name, c.section_number,
                           c.section_heading, c.chunk_index, c.text,
                           bm25(chunks_fts, 1.0, 0.3, 0.5) AS rank_score
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (fts_expr, top_k),
                ).fetchall()
        except sqlite3.OperationalError:
            return []

        return [
            {
                "id": r["id"],
                "text": r["text"],
                "score": float(-r["rank_score"]),
                "parva_number": r["parva_number"],
                "parva_name": r["parva_name"],
                "section_number": r["section_number"],
                "section_heading": r["section_heading"],
                "chunk_index": r["chunk_index"],
                "retriever": "fts5",
            }
            for r in rows
        ]

    def fts_search(
        self, query: str, top_k: int = FTS_TOP_K, parva_filter: str | None = None
    ) -> list[dict[str, Any]]:
        and_q, or_q = self._build_fts_queries(query)
        if not or_q:
            return []

        and_hits = self._run_fts_sql(and_q, top_k=top_k, parva_filter=parva_filter)
        if len(and_hits) >= top_k:
            return and_hits[:top_k]

        or_hits = self._run_fts_sql(or_q, top_k=top_k, parva_filter=parva_filter)
        seen = {(h["parva_number"], h["section_number"], h["chunk_index"]) for h in and_hits}
        combined = list(and_hits)
        for h in or_hits:
            k = (h["parva_number"], h["section_number"], h["chunk_index"])
            if k not in seen:
                seen.add(k)
                combined.append(h)
                if len(combined) >= top_k:
                    break
        return combined

    # ── In-Process int8 Dense Vector Search + HF Query Embedding ──────────────

    async def embed_query(self, text: str) -> np.ndarray | None:
        token = os.getenv("HF_TOKEN", "") or HF_TOKEN
        if not token:
            return None
        try:
            resp = await self._client().post(
                HF_EMBED_URL,
                headers={"Authorization": f"Bearer {token}"},
                json={"inputs": text, "options": {"wait_for_model": True}},
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data:
                vec = np.array(data[0] if isinstance(data[0], list) else data, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                return vec / norm if norm > 0 else vec
        except Exception as e:
            print(f"  [dense] HF embedding call failed: {e}")
        return None

    def _score_vectors_sync(
        self, q_vec: np.ndarray, top_k: int, parva_filter: str | None = None
    ) -> list[dict[str, Any]]:
        assert self.embeddings_int8 is not None and self.scales is not None
        n = len(self.embeddings_int8)
        scores = np.empty(n, dtype=np.float32)

        # Batched dot product keeps temporary float32 memory under ~12 MB
        batch = 4096
        for start in range(0, n, batch):
            end = min(start + batch, n)
            scores[start:end] = (
                self.embeddings_int8[start:end].astype(np.float32) @ q_vec
            ) * self.scales[start:end]

        if parva_filter and self.parva_by_id is not None:
            mask = self.parva_by_id == parva_filter
            scores = np.where(mask, scores, -2.0)

        k = min(top_k, n)
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        top_ids = [int(i) for i in top_idx if scores[i] > -1.5]
        if not top_ids:
            return []

        placeholders = ",".join("?" for _ in top_ids)
        rows = self.conn.execute(
            f"""
            SELECT id, parva_number, parva_name, section_number,
                   section_heading, chunk_index, text
            FROM chunks
            WHERE id IN ({placeholders})
            """,
            top_ids,
        ).fetchall()
        row_map = {r["id"]: r for r in rows}

        hits = []
        for idx in top_ids:
            r = row_map.get(idx)
            if not r:
                continue
            hits.append(
                {
                    "id": r["id"],
                    "text": r["text"],
                    "score": float(scores[idx]),
                    "parva_number": r["parva_number"],
                    "parva_name": r["parva_name"],
                    "section_number": r["section_number"],
                    "section_heading": r["section_heading"],
                    "chunk_index": r["chunk_index"],
                    "retriever": "dense",
                }
            )
        return hits

    async def dense_search(
        self, query: str, top_k: int = DENSE_TOP_K, parva_filter: str | None = None
    ) -> list[dict[str, Any]]:
        if not self.dense_enabled:
            return []
        q_vec = await self.embed_query(query)
        if q_vec is None:
            return []
        return await asyncio.to_thread(self._score_vectors_sync, q_vec, top_k, parva_filter)

    # ── History-Aware Query Expansion ─────────────────────────────────────────

    async def expand_query(
        self, query: str, history: list[dict[str, str]] | None = None
    ) -> dict[str, Any]:
        q_low = query.lower()
        heuristic_summary = bool(
            "parva" in q_low
            and any(w in q_low for w in ("list", "all 18", "eighteen", "how many", "names of", "order of", "structure"))
        )
        default = {
            "standalone_query": query,
            "search_queries": [],
            "needs_parva_summary": heuristic_summary,
        }
        api_key = os.getenv("GROQ_API_KEY", "") or GROQ_API_KEY
        if not api_key:
            return default

        if history:
            hist_lines = []
            for turn in history[-3:]:
                hist_lines.append(f"User: {turn.get('user', '')}")
                hist_lines.append(f"Assistant: {turn.get('assistant', '')[:300]}")
            hist_text = "\n".join(hist_lines)
        else:
            hist_text = "(none)"

        payload = {
            "model": GROQ_FAST_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": QUERY_EXPANSION_PROMPT.format(
                        history=hist_text, query=query
                    ),
                }
            ],
            "max_tokens": 500,
            "temperature": 0.2,
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        }

        try:
            resp = await self._client().post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=15.0,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"].get("content") or ""
            parsed = json.loads(_strip_json_fences(raw))
            standalone = str(parsed.get("standalone_query") or query).strip()
            variants = [
                str(q).strip()
                for q in parsed.get("search_queries", [])
                if str(q).strip()
            ][:2]
            needs_summary = bool(parsed.get("needs_parva_summary", False)) or heuristic_summary
            return {
                "standalone_query": standalone,
                "search_queries": variants,
                "needs_parva_summary": needs_summary,
            }
        except Exception as e:
            print(f"  [query-expand] Fallback to raw query ({e})")
            return default

    # ── RRF Merge & Deduplication ─────────────────────────────────────────────

    def rrf_merge_multi(
        self, ranked_lists: list[list[dict[str, Any]]], top_k: int = RRF_TOP_K
    ) -> list[dict[str, Any]]:
        doc_scores: dict[tuple, dict[str, Any]] = {}

        def _key(hit: dict[str, Any]) -> tuple:
            return (hit["parva_number"], hit["section_number"], hit["chunk_index"])

        for ranked_list in ranked_lists:
            for rank, hit in enumerate(ranked_list, start=1):
                k = _key(hit)
                if k not in doc_scores:
                    doc_scores[k] = {"rrf_score": 0.0, "hit": hit}
                doc_scores[k]["rrf_score"] += 1.0 / (RRF_K + rank)

        sorted_docs = sorted(
            doc_scores.values(), key=lambda x: x["rrf_score"], reverse=True
        )

        merged: list[dict[str, Any]] = []
        for entry in sorted_docs:
            hit = entry["hit"].copy()
            if any(_jaccard(hit["text"], existing["text"]) > 0.78 for existing in merged):
                continue
            hit["rrf_score"] = round(entry["rrf_score"], 6)
            hit["retriever"] = "hybrid" if self.dense_enabled else "fts5"
            merged.append(hit)
            if len(merged) >= top_k:
                break

        return merged

    # ── Zero-PyTorch Reranking ────────────────────────────────────────────────

    async def rerank(
        self, query: str, candidates: list[dict[str, Any]], top_n: int = FINAL_TOP_N
    ) -> list[dict[str, Any]]:
        if len(candidates) <= top_n:
            return candidates

        if JINA_API_KEY:
            try:
                resp = await self._client().post(
                    "https://api.jina.ai/v1/rerank",
                    headers={
                        "Authorization": f"Bearer {JINA_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "jina-reranker-v2-base-multilingual",
                        "query": query,
                        "documents": [c["text"] for c in candidates],
                        "top_n": top_n,
                    },
                    timeout=12.0,
                )
                resp.raise_for_status()
                results = resp.json().get("results", [])
                reranked = []
                for item in results:
                    c = candidates[item["index"]].copy()
                    c["rerank_score"] = float(item["relevance_score"])
                    reranked.append(c)
                if reranked:
                    return reranked[:top_n]
            except Exception as e:
                print(f"  [rerank] Jina failed, falling back: {e}")

        if COHERE_API_KEY:
            try:
                resp = await self._client().post(
                    "https://api.cohere.com/v2/rerank",
                    headers={
                        "Authorization": f"Bearer {COHERE_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "rerank-v3.5",
                        "query": query,
                        "documents": [c["text"] for c in candidates],
                        "top_n": top_n,
                    },
                    timeout=12.0,
                )
                resp.raise_for_status()
                results = resp.json().get("results", [])
                reranked = []
                for item in results:
                    c = candidates[item["index"]].copy()
                    c["rerank_score"] = float(item["relevance_score"])
                    reranked.append(c)
                if reranked:
                    return reranked[:top_n]
            except Exception as e:
                print(f"  [rerank] Cohere failed, falling back: {e}")

        api_key = os.getenv("GROQ_API_KEY", "") or GROQ_API_KEY
        if not api_key:
            return candidates[:top_n]

        cand_lines = []
        for i, c in enumerate(candidates):
            snippet = c["text"][:220].replace("\n", " ")
            cand_lines.append(
                f"[{i}] ({c['parva_name']}, Sec {c['section_number']}) {snippet}"
            )

        prompt = LISTWISE_RERANK_PROMPT.format(
            query=query,
            n=len(candidates),
            last_idx=len(candidates) - 1,
            top_n=top_n,
            candidates="\n".join(cand_lines),
        )

        try:
            resp = await self._client().post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_FAST_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 450,
                    "temperature": 0.0,
                    "reasoning_effort": "low",
                    "response_format": {"type": "json_object"},
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"].get("content") or ""
            parsed = json.loads(_strip_json_fences(raw))
            indices = parsed.get("indices", parsed) if isinstance(parsed, dict) else parsed
            if isinstance(indices, list):
                seen = set()
                reranked = []
                for rank_pos, idx in enumerate(indices):
                    if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                        seen.add(idx)
                        c = candidates[idx].copy()
                        c["rerank_score"] = round(1.0 - rank_pos * 0.1, 2)
                        reranked.append(c)
                for i, c in enumerate(candidates):
                    if len(reranked) >= top_n:
                        break
                    if i not in seen:
                        reranked.append(c)
                return reranked[:top_n]
        except Exception as e:
            print(f"  [rerank] Groq listwise rerank fallback ({e})")

        return candidates[:top_n]

    # ── Main Retrieval Entrypoint ─────────────────────────────────────────────

    async def retrieve(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        parva_filter: str | None = None,
        final_top_n: int = FINAL_TOP_N,
        multi_query: bool = True,
        use_reranker: bool = True,
        expand_neighbors: bool = True,
    ) -> dict[str, Any]:
        if multi_query:
            expanded = await self.expand_query(query, history=history)
        else:
            expanded = {
                "standalone_query": query,
                "search_queries": [],
                "needs_parva_summary": False,
            }

        standalone = expanded["standalone_query"]
        all_queries = [standalone] + [
            q for q in expanded["search_queries"] if q.lower() != standalone.lower()
        ]

        tasks = []
        for q in all_queries:
            tasks.append(asyncio.to_thread(self.fts_search, q, FTS_TOP_K, parva_filter))
            if self.dense_enabled:
                tasks.append(self.dense_search(q, DENSE_TOP_K, parva_filter))

        ranked_lists = await asyncio.gather(*tasks)
        non_empty = [rl for rl in ranked_lists if rl]

        merged = self.rrf_merge_multi(non_empty, top_k=RRF_TOP_K)

        if use_reranker and len(merged) > final_top_n:
            top_chunks = await self.rerank(standalone, merged, top_n=final_top_n)
        else:
            top_chunks = merged[:final_top_n]

        if expand_neighbors:
            top_chunks = self.expand_with_neighbors(top_chunks)

        parva_summary = (
            self.format_parva_summary() if expanded["needs_parva_summary"] else None
        )

        return {
            "chunks": top_chunks,
            "standalone_query": standalone,
            "search_queries": all_queries,
            "parva_summary": parva_summary,
        }
