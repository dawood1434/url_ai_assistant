import asyncio
import time
import json
from collections import defaultdict, deque
from pathlib import Path

import groq
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .crawler import start_page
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
def _line(obj) -> str:
    return json.dumps(obj) + "\n"


def _stream(gen):
    return StreamingResponse(gen, media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.post("/api/process")
async def process(body: ProcessIn, request: Request):
    rate_limit(request)
    start = body.url.strip()

    async def events():
        try:
            yield _line({"type": "status", "text": "Reading the page…"})
            result = await start_page(start)
            yield _line({"type": "status", "text": "Indexing…"})
            docs = result["docs"]
            store = await asyncio.to_thread(build_index, docs)
            sid = sessions.create(Session(
                url=result["url"], title=docs[0].metadata["title"], store=store,
                host=result["host"], prefix=result["prefix"],
                visited=result["visited"], candidates=result["candidates"],
            ))
            yield _line({"type": "done", "session_id": sid, "title": docs[0].metadata["title"],
                         "pages": [d.metadata["title"] for d in docs]})
        except (FetchError, ValueError) as e:
            yield _line({"type": "error", "text": str(e)})
        except Exception:
            yield _line({"type": "error", "text": "Something went wrong while reading the page."})

    return _stream(events())

@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    rate_limit(request)
    s = sessions.get(body.session_id)
    if not s:
        raise HTTPException(404, "Session expired. Process the URL again.")
    q = body.question.strip()
    if not q or len(q) > settings.max_question_chars:
        raise HTTPException(400, f"Question must be 1-{settings.max_question_chars} characters.")

    async def events():
        async for ev in answer_stream(s, q):
            yield _line(ev)

    return _stream(events())    
    
@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
