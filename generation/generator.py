"""
Stateless, async-first RAG generator for Mahabharata RAG.

Improvements over v1:
- Stateless per-request conversation history (safe for concurrent users)
- Proper system / user / assistant message roles for stronger grounding
- Upgraded default Groq model: llama-3.3-70b-versatile (with 8B rate-limit fallback)
- Real-time async SSE token streaming (chat_stream) + non-streaming (chat)
- Injects structured Parva summary when user asks enumeration/structural questions
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.retriever import DEFAULT_DB_PATH, MahabharataRetriever

ENVIRONMENT = os.getenv("ENVIRONMENT", "production").lower()
IS_LOCAL = ENVIRONMENT == "local"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODELS = [
    os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"),
    "qwen/qwen3.8-27b",
]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

MAX_NEW_TOKENS = 1200
TEMPERATURE = 0.1
MAX_HISTORY = 4

SYSTEM_PROMPT = """You are a scholarly, articulate guide to the Mahabharata, answering questions strictly from the provided passages of the Kisari Mohan Ganguli (KMG) English translation.

Rules you must follow:
1. Answer ONLY from the provided passages (and structured Parva summary if provided). Never use outside knowledge.
2. Cite every factual claim inline using the exact format: [Parva Name, Section X]
3. Be careful with who acts upon whom in battle or dialogue — never invert killer and victim or attribute one character's actions to another.
4. If the provided passages do not contain enough information to answer the question, state clearly:
   "The provided passages do not contain enough information to answer this fully."
   and briefly note what the retrieved passages *do* mention if helpful.
5. Keep answers well-structured and concise. Use short paragraphs or bullet points where appropriate.
6. Never fabricate or paraphrase quotes as direct quotes. Direct quotes must be verbatim from the passages (1-2 sentences max).
7. Respect conversation history for follow-up questions."""


def build_messages(
    query: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, str]] | None = None,
    parva_summary: str | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        for turn in history[-MAX_HISTORY:]:
            u = (turn.get("user") or "").strip()
            a = (turn.get("assistant") or "").strip()
            if u:
                messages.append({"role": "user", "content": u})
            if a:
                messages.append({"role": "assistant", "content": a})

    passages = []
    for i, chunk in enumerate(chunks, 1):
        header = (
            f"[Source {i}] {chunk['parva_name']}, Section {chunk['section_number']}"
        )
        body = chunk.get("context_text") or chunk["text"]
        passages.append(f"{header}\n{body}")

    context_sections = []
    if parva_summary:
        context_sections.append(f"--- Structured Epic Metadata ---\n{parva_summary}")
    context_sections.append(
        "--- Retrieved Passages (KMG Translation) ---\n"
        + ("\n\n".join(passages) if passages else "(No passages retrieved.)")
    )
    context_sections.append(f"--- Question ---\n{query}")
    context_sections.append(
        "Answer clearly with inline [Parva Name, Section X] citations:"
    )

    messages.append({"role": "user", "content": "\n\n".join(context_sections)})
    return messages


def format_source_items(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    items = []
    for chunk in chunks:
        key = (chunk["parva_number"], chunk["section_number"])
        if key not in seen:
            seen.add(key)
            raw_text = chunk["text"].strip()
            preview = raw_text[:240] + ("…" if len(raw_text) > 240 else "")
            items.append(
                {
                    "parva_number": chunk["parva_number"],
                    "parva_name": chunk["parva_name"],
                    "section_number": chunk["section_number"],
                    "section_heading": chunk.get("section_heading", ""),
                    "chunk_index": chunk["chunk_index"],
                    "preview": preview,
                    "full_chunk": raw_text,
                    "retriever": chunk.get("retriever", "hybrid"),
                }
            )
    return items


class MahabharataGenerator:
    """Stateless async RAG generator."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH):
        self.retriever = MahabharataRetriever(db_path=db_path)
        self._http: httpx.AsyncClient | None = None

        env_label = "Ollama" if IS_LOCAL else "Groq"
        model = OLLAMA_MODEL if IS_LOCAL else GROQ_MODEL
        print(f"Generator ready — LLM backend: {env_label} ({model})")

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=60.0)
        return self._http

    async def aclose(self) -> None:
        await self.retriever.aclose()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    # ── Non-streaming LLM calls ───────────────────────────────────────────────

    async def _call_groq(self, messages: list[dict[str, str]]) -> str:
        api_key = os.getenv("GROQ_API_KEY", "") or GROQ_API_KEY
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        models_to_try = [GROQ_MODEL] + [m for m in GROQ_FALLBACK_MODELS if m != GROQ_MODEL]
        for idx, model in enumerate(models_to_try):
            payload = {
                "model": model,
                "messages": messages,
                "max_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": 0.9,
            }
            if "gpt-oss" in model:
                payload["reasoning_effort"] = "low"
            resp = await self._client().post(GROQ_URL, headers=headers, json=payload)
            if resp.status_code == 429 and idx < len(models_to_try) - 1:
                print(f"  [groq] Rate-limited on {model}, falling back to {models_to_try[idx + 1]}")
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        raise RuntimeError("Groq API failed on all configured models.")

    async def _call_ollama(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": 0.9,
            },
        }
        try:
            resp = await self._client().post(OLLAMA_URL, json=payload, timeout=120.0)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except httpx.ConnectError:
            raise RuntimeError("Cannot connect to Ollama. Make sure `ollama serve` is running.")

    # ── Streaming LLM calls ───────────────────────────────────────────────────

    async def _stream_groq(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        api_key = os.getenv("GROQ_API_KEY", "") or GROQ_API_KEY
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        models_to_try = [GROQ_MODEL] + [m for m in GROQ_FALLBACK_MODELS if m != GROQ_MODEL]
        for idx, model in enumerate(models_to_try):
            payload = {
                "model": model,
                "messages": messages,
                "max_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": 0.9,
                "stream": True,
            }
            if "gpt-oss" in model:
                payload["reasoning_effort"] = "low"
            async with self._client().stream(
                "POST", GROQ_URL, headers=headers, json=payload
            ) as resp:
                if resp.status_code == 429 and idx < len(models_to_try) - 1:
                    print(f"  [groq-stream] Rate-limited on {model}, falling back to {models_to_try[idx + 1]}")
                    continue
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"Groq API error {resp.status_code}: {body.decode('utf-8', 'ignore')[:300]}"
                    )

                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {}).get("content")
                        if delta:
                            yield delta
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
                return

    async def _stream_ollama(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "options": {
                "num_predict": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": 0.9,
            },
        }
        async with self._client().stream("POST", OLLAMA_URL, json=payload, timeout=120.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break

    # ── Public API ────────────────────────────────────────────────────────────

    async def chat(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        parva_filter: str | None = None,
    ) -> dict[str, Any]:
        ret = await self.retriever.retrieve(
            query=query,
            history=history,
            parva_filter=parva_filter,
            multi_query=True,
        )
        chunks = ret["chunks"]
        messages = build_messages(
            query=query,
            chunks=chunks,
            history=history,
            parva_summary=ret["parva_summary"],
        )
        answer = (
            await self._call_ollama(messages)
            if IS_LOCAL
            else await self._call_groq(messages)
        )
        return {
            "answer": answer,
            "sources": format_source_items(chunks),
            "chunks": chunks,
            "standalone_query": ret["standalone_query"],
            "search_queries": ret["search_queries"],
        }

    async def chat_stream(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        parva_filter: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "status", "message": "Analyzing question & searching 13,827 passages…"}

        ret = await self.retriever.retrieve(
            query=query,
            history=history,
            parva_filter=parva_filter,
            multi_query=True,
        )
        chunks = ret["chunks"]
        sources = format_source_items(chunks)

        yield {
            "type": "sources",
            "sources": sources,
            "standalone_query": ret["standalone_query"],
            "search_queries": ret["search_queries"],
        }

        messages = build_messages(
            query=query,
            chunks=chunks,
            history=history,
            parva_summary=ret["parva_summary"],
        )

        token_iter = (
            self._stream_ollama(messages)
            if IS_LOCAL
            else self._stream_groq(messages)
        )
        async for token in token_iter:
            yield {"type": "token", "text": token}

        yield {"type": "done"}
