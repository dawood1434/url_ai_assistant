import asyncio
import time
from collections import defaultdict, deque
from pathlib import Path

import groq
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import settings
from .extractor import extract
from .fetcher import FetchError, fetch
from .indexer import build_index
from .qa import answer_stream, count_tokens
from .sessions import Session, sessions

app = FastAPI(title="URL AI Assistant")
STATIC = Path(__file__).resolve().parent.parent / "static"
_hits: dict[str, deque] = defaultdict(deque)

@app.middleware("http")
async def error_response(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception:
        return JSONResponse({"detail": "Internal error."}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "ok"}


def rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    q, now = _hits[ip], time.monotonic()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= settings.rate_limit_per_min:
        raise HTTPException(429, "Too many requests. Wait a minute and try again.")
    q.append(now)


class ProcessIn(BaseModel):
    url: str


class ChatIn(BaseModel):
    session_id: str
    question: str
    
@app.post("/api/process")
async def process(body: ProcessIn, request: Request):
    rate_limit(request)
    try:
        final_url, ctype, raw = await fetch(body.url.strip())
        doc = extract(final_url, ctype, raw)
    except (FetchError, ValueError) as e:
        raise HTTPException(400, str(e))

    tokens = count_tokens(doc.page_content)
    store = await asyncio.to_thread(build_index, doc)
    sid = sessions.create(
        Session(final_url, doc.metadata["title"], doc.page_content, tokens, store)
    )
    return {"session_id": sid, "title": doc.metadata["title"], "tokens": tokens, "mode": "rag"}
@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    rate_limit(request)
    s = sessions.get(body.session_id)
    if not s:
        raise HTTPException(404, "Session expired. Process the URL again.")
    q = body.question.strip()
    if not q or len(q) > settings.max_question_chars:
        raise HTTPException(400, f"Question must be 1-{settings.max_question_chars} characters.")
    return StreamingResponse(
        answer_stream(s, q),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
    
    
@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")

@app.get("/debug/chunks")
async def debug_chunks():
    s = sessions.latest()
    if not s or s.store is None:
        return {"message": "No chunked page yet. Process a big URL first."}
    data = s.store.get(include=["documents", "embeddings"])
    return {
        "total_chunks": len(data["ids"]),
        "chunks": [
            {"text": t, "embedding_first_8_numbers": [float(x) for x in e[:8]]}
            for t, e in zip(data["documents"], data["embeddings"])
        ],
    }
