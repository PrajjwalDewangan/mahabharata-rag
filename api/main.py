import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from generation.generator import GROQ_MODEL, MahabharataGenerator

generator: MahabharataGenerator | None = None


def _get_generator() -> MahabharataGenerator:
    global generator
    if generator is None:
        generator = MahabharataGenerator(
            db_path=ROOT / "data" / "mahabharata_fts.db",
        )
    return generator


@asynccontextmanager
async def lifespan(app: FastAPI):
    _get_generator()
    yield
    if generator is not None:
        await generator.aclose()


app = FastAPI(
    title="Mahabharata RAG API",
    description="Serverless-ready hybrid RAG chatbot over the KMG English translation",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UI_DIST = ROOT / "ui" / "dist"
if (UI_DIST / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(UI_DIST / "assets")),
        name="assets",
    )

app.mount(
    "/static",
    StaticFiles(directory=str(ROOT / "ui")),
    name="static",
)


# ── Schemas ───────────────────────────────────────────────────────────────────

class HistoryTurn(BaseModel):
    user: str
    assistant: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list)
    parva_filter: str | None = None


class SourceItem(BaseModel):
    parva_number: int
    parva_name: str
    section_number: int
    section_heading: str
    chunk_index: int
    preview: str
    full_chunk: str
    retriever: str = "hybrid"


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    standalone_query: str
    history_length: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui():
    built = UI_DIST / "index.html"
    if built.exists():
        return FileResponse(str(built))
    return FileResponse(str(ROOT / "ui" / "index.html"))


@app.get("/health")
async def health():
    gen = _get_generator()
    return {
        "status": "ok",
        "version": "2.0.0",
        "environment": os.getenv("ENVIRONMENT", "production"),
        "model": os.getenv("GROQ_MODEL", GROQ_MODEL),
        "retrieval_mode": "hybrid (int8 vectors + FTS5)" if gen.retriever.dense_enabled else "fts5",
        "parvas": len(gen.retriever.list_parvas()),
    }


@app.get("/parvas")
async def list_parvas():
    gen = _get_generator()
    return {"parvas": gen.retriever.list_parvas()}


@app.get("/section/{parva_number}/{section_number}")
async def get_section(parva_number: int, section_number: int):
    gen = _get_generator()
    sec = gen.retriever.get_section(parva_number, section_number)
    if not sec:
        raise HTTPException(status_code=404, detail="Section not found.")
    return sec


@app.get("/section-by-name")
async def get_section_by_name(
    parva: str = Query(..., min_length=2),
    section: int = Query(..., ge=1),
):
    gen = _get_generator()
    sec = gen.retriever.get_section_by_name(parva, section)
    if not sec:
        raise HTTPException(status_code=404, detail="Section not found.")
    return sec


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    gen = _get_generator()
    history_dicts = [t.model_dump() for t in request.history[-4:]]
    parva = request.parva_filter.strip() if request.parva_filter else None

    try:
        result = await gen.chat(
            query=query,
            history=history_dicts,
            parva_filter=parva or None,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return ChatResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        standalone_query=result["standalone_query"],
        history_length=min(len(history_dicts) + 1, 4),
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    gen = _get_generator()
    history_dicts = [t.model_dump() for t in request.history[-4:]]
    parva = request.parva_filter.strip() if request.parva_filter else None

    async def event_stream():
        try:
            async for event in gen.chat_stream(
                query=query,
                history=history_dicts,
                parva_filter=parva or None,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as e:
            err_payload = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/reset")
async def reset():
    # Session state is now managed per-client; endpoint kept for backwards compatibility.
    return {"status": "ok", "message": "Client session reset."}
