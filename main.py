"""Audio Anomaly Vector Engine - HTTP API.   Run:  uvicorn main:app   (or: python main.py)"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import asyncpg
from celery.result import AsyncResult
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import (
    AuthenticationError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import AfterValidator, BaseModel, Field, StringConstraints
from redis.exceptions import RedisError

from engine import __version__, db
from engine.answer import TRANSLATE_TOKENS, Answerer, cited
from engine.config import settings
from engine.embed import embedder, reranker
from engine.lang import NAMES, llm_tokens
from engine.pipeline import refresh_vectors
from engine.queue import INGEST, celery_app, check_queue
from engine.search import SURE, link, search, whole_recording
from engine.soundsearch import find_sounds, heard, unsure
from engine.sources import watch_url, youtube_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("engine.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(db.migrate)
    app.state.db = await db.pool()
    app.state.answerer = Answerer()
    await asyncio.gather(asyncio.to_thread(embedder), asyncio.to_thread(reranker))   # first request is fast too
    await asyncio.to_thread(refresh_vectors)
    if not app.state.answerer.ready:
        log.warning("LLM_API_KEY is not set: /ask-video will return the matching passages without a written answer")
    yield
    await app.state.answerer.close()
    await app.state.db.close()


app = FastAPI(title="Audio Anomaly Vector Engine", version=__version__, lifespan=lifespan)


@app.exception_handler(asyncpg.PostgresConnectionError)
@app.exception_handler(RedisError)
@app.exception_handler(OSError)
async def unavailable(_: Request, exc: Exception) -> JSONResponse:
    log.error("dependency unavailable: %r", exc)
    return JSONResponse({"detail": "A backing service is unavailable, try again shortly."}, status_code=503)


def pool(request: Request) -> asyncpg.Pool:
    return request.app.state.db


Pool = Annotated[asyncpg.Pool, Depends(pool)]
QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
TopK = Annotated[int, Field(ge=1, le=20)]


def known_language(code: str | None) -> str | None:
    if code is not None and code not in NAMES:
        raise ValueError(f"unknown language code; use one of {', '.join(NAMES)}")
    return code


Language = Annotated[str | None, AfterValidator(known_language)]


class YouTubeRequest(BaseModel):
    url: str = Field(max_length=2048)
    force: bool = Field(False, description="Index again even if this video is already stored")
    language: Language = Field(None, description="Spoken language, such as hi or pa. Detected automatically if left out")


class SearchRequest(BaseModel):
    query: QueryText
    video_id: str | None = Field(None, description="Only search this video")
    top_k: TopK = 5
    rerank: bool = Field(True, description="Read the top 15 candidates with a cross-encoder: better order, slower")


class AskRequest(SearchRequest):
    stream: bool = Field(False, description="Send the answer as server-sent events while it is written")


class TranslateRequest(BaseModel):
    lines: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]] = Field(
        min_length=1, max_length=60, description="Transcript lines in order")


class SoundRequest(BaseModel):
    query: QueryText
    video_id: str | None = None
    top_k: TopK = 5


async def video_or_404(p: asyncpg.Pool, video_id: str) -> asyncpg.Record:
    row = await p.fetchrow("SELECT * FROM videos WHERE id = $1", video_id)
    if row is None:
        raise HTTPException(404, "No such video. Index it first.")
    return row


# ---------------------------------------------------------------- service
@app.get("/health")
async def health(p: Pool):
    """Is the API up, and can it reach the database?"""
    await p.fetchval("SELECT 1")
    return {"status": "operational", "service": "Audio Anomaly Vector Engine", "version": __version__}


@app.get("/stats")
async def stats(p: Pool):
    row = await p.fetchrow("""
        SELECT (SELECT count(*) FROM videos WHERE status = 'ready') AS videos,
               (SELECT count(*) FROM chunks) AS total_chunks_in_db,
               (SELECT count(*) FROM anomalies) AS anomalies,
               (SELECT coalesce(sum(duration_s), 0) / 3600 FROM videos WHERE status = 'ready') AS hours_of_audio""")
    return {**row, "hours_of_audio": round(row["hours_of_audio"], 2)}


# ---------------------------------------------------------------- ingestion
def enqueue(video_id: str, url: str | None, title: str, path: str | None, force: bool,
            language: str | None) -> JSONResponse:
    check_queue()
    task = celery_app.send_task(INGEST, args=[video_id, url, title, path, force, language])
    return JSONResponse(status_code=202, headers={"Location": f"/tasks/{task.id}"}, content={
        "status": "processing", "task_id": task.id, "video_id": video_id, "status_url": f"/tasks/{task.id}"})


async def already_indexed(p: asyncpg.Pool, video_id: str, force: bool) -> bool:
    return not force and await p.fetchval("SELECT status = 'ready' FROM videos WHERE id = $1", video_id) is True


@app.post("/process-youtube", status_code=202)
async def process_youtube(body: YouTubeRequest, p: Pool):
    """Queue a YouTube video. Returns at once; follow `status_url`. Text is searchable while it is still running."""
    try:
        vid = youtube_id(body.url)
    except ValueError as e:
        raise HTTPException(422, "Send a link to one YouTube video, for example "
                                 "https://www.youtube.com/watch?v=<id>") from e
    if await already_indexed(p, vid, body.force):
        return JSONResponse({"status": "ready", "video_id": vid, "message": "Already indexed."})
    return await asyncio.to_thread(enqueue, vid, watch_url(vid), "", None, body.force, body.language)


def _store(upload: UploadFile) -> tuple[str, Path]:
    limit, size, digest = settings().max_upload_mb << 20, 0, hashlib.sha256()
    folder = settings().data_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        try:
            while block := upload.file.read(1 << 20):
                size += len(block)
                if size > limit:
                    raise HTTPException(413, f"File is larger than {settings().max_upload_mb} MB")
                digest.update(block)
                f.write(block)
            if not size:
                raise HTTPException(422, "The file is empty")
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    vid = f"file-{digest.hexdigest()[:16]}"           # same content, same ID: uploads de-duplicate themselves
    return vid, Path(shutil.move(f.name, folder / f"{Path(f.name).name}.{vid}"))


@app.post("/process-file", status_code=202)
async def process_file(p: Pool, file: Annotated[UploadFile, File()], force: bool = False, language: Language = None):
    """Queue your own recording (any audio or video format ffmpeg reads)."""
    vid, path = await asyncio.to_thread(_store, file)
    if await already_indexed(p, vid, force):
        path.unlink(missing_ok=True)
        return JSONResponse({"status": "ready", "video_id": vid, "message": "Already indexed."})
    try:
        return await asyncio.to_thread(enqueue, vid, None, (file.filename or vid)[:200], str(path), force, language)
    except BaseException:
        path.unlink(missing_ok=True)                  # nobody will ever pick it up
        raise


@app.get("/tasks/{task_id}")
async def task_status(task_id: str):
    """PENDING (queued or unknown), PROGRESS with stage and percent, SUCCESS with a summary, or FAILURE."""
    def read() -> dict:
        r = AsyncResult(task_id, app=celery_app)
        out: dict = {"task_id": task_id, "state": r.state}
        if r.state == "PROGRESS":
            out.update(r.info)
        elif r.state == "SUCCESS":
            out["result"] = r.result
        elif r.state in ("FAILURE", "RETRY"):
            out["error"] = str(r.result)
        return out
    return await asyncio.to_thread(read)


@app.get("/videos")
async def list_videos(p: Pool, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    rows = await p.fetch("SELECT id, title, url, language, duration_s, status, error, created_at FROM videos "
                         "ORDER BY created_at DESC LIMIT $1", limit)
    return {"videos": [dict(r) for r in rows]}


@app.delete("/videos/{video_id}", status_code=204)
async def delete_video(video_id: str, p: Pool):
    async with p.acquire() as con, con.transaction():
        await con.execute("SELECT forget_terms($1)", video_id)
        if await con.execute("DELETE FROM videos WHERE id = $1", video_id) == "DELETE 0":
            raise HTTPException(404, "No such video")


# ---------------------------------------------------------------- what was said
@app.post("/search-video")
async def search_video(body: SearchRequest, p: Pool):
    """Find passages by meaning and by exact words, each with the second it starts."""
    if body.video_id:
        await video_or_404(p, body.video_id)
    hits, ms = await search(p, body.query, video_id=body.video_id, top_k=body.top_k, rerank=body.rerank)
    return {"query": body.query, "matches": [h.public() for h in hits], "timings_ms": ms}


def _llm_problem(e: Exception) -> tuple[int, str]:
    if isinstance(e, RateLimitError):
        return 429, "The language model's rate limit is used up. Wait a minute and ask again."
    if isinstance(e, AuthenticationError | PermissionDeniedError):
        return 502, "The language model refused the key. Check LLM_API_KEY."
    return 502, "The language model could not be reached."


@app.post("/ask-video")
async def ask_video(body: AskRequest, request: Request, p: Pool):
    """Answer from the recordings only, with numbered sources that link to the exact moment.

    With `video_id`, questions about the whole recording ("what is it about?", "how does it end?") are answered from
    passages spread over all of it; `mode` in the reply says which way was used.
    """
    if body.video_id:
        await video_or_404(p, body.video_id)
    hits, ms = await search(p, body.query, video_id=body.video_id, top_k=body.top_k, rerank=body.rerank)
    if not hits:
        return {"query": body.query, "answer": "No speech has been indexed here yet.", "sources": [], "sources_used": 0,
                "timings_ms": ms}
    total, sounds = None, []
    if body.video_id:
        sounds = await heard(p, body.video_id)
        if (hits[0].relevance or 0) < SURE:
            hits, total = await whole_recording(p, body.query, body.video_id, hits)
    sources = [{"n": n, **h.public()} for n, h in enumerate(hits, 1)]
    base = {"query": body.query, "mode": "passages" if total is None else "whole recording", "timings_ms": ms}
    answerer: Answerer = request.app.state.answerer
    if not answerer.ready:
        best = sorted(sources, key=lambda x: -x["score"])[:body.top_k]
        return {**base, "answer": None, "sources": best, "sources_used": len(best),
                "note": "Set LLM_API_KEY to get a written answer. These passages match best."}
    events = [_event(r) for r in await p.fetch(
        "SELECT * FROM anomalies WHERE video_id = ANY($1) ORDER BY q_value, start_s LIMIT 100",
        list({h.video_id for h in hits}))]
    pieces = answerer.stream(body.query, hits, events, sounds, total)

    if body.stream:
        async def sse():
            def msg(event: str, data) -> str:
                return f"event: {event}\ndata: {json.dumps(data)}\n\n"
            yield msg("sources", sources)
            text = ""
            try:
                async for piece in pieces:
                    text += piece
                    yield msg("token", piece)
                yield msg("done", {"cited": cited(text, len(hits)), "mode": base["mode"], "timings_ms": ms})
            except Exception as e:                                       # headers are gone: report in-stream
                log.exception("LLM stream failed")
                yield msg("error", _llm_problem(e)[1])
        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    try:
        text = "".join([piece async for piece in pieces])
    except Exception as e:
        log.exception("LLM call failed")
        code, why = _llm_problem(e)
        raise HTTPException(code, why) from e
    used = cited(text, len(hits))
    if total is not None:                                                # an overview reads many passages: list the cited ones
        sources = [x for x in sources if x["n"] in used]
    return {**base, "answer": text, "cited": used, "sources": sources, "sources_used": len(sources)}


@app.post("/translate")
async def translate(body: TranslateRequest, request: Request):
    """English for transcript lines in any language, one for one, so that times still fit."""
    answerer: Answerer = request.app.state.answerer
    if not answerer.ready:
        raise HTTPException(503, "Set LLM_API_KEY to translate.")
    if sum(map(llm_tokens, body.lines)) > TRANSLATE_TOKENS:
        raise HTTPException(413, "Too much text at once. Send fewer lines.")
    try:
        return {"language": "en", "lines": await answerer.to_english(body.lines)}
    except ValueError as e:
        raise HTTPException(502, "The language model mixed up the lines. Try again.") from e
    except OpenAIError as e:
        log.exception("translation failed")
        code, why = _llm_problem(e)
        raise HTTPException(code, why) from e


# ---------------------------------------------------------------- what was heard, and what does not belong
def _event(r: asyncpg.Record) -> dict:
    return {"video_id": r["video_id"], "start": round(r["start_s"], 1), "end": round(r["end_s"], 1),
            "channel": r["channel"], "label": r["label"], "p_value": r["p_value"], "q_value": r["q_value"],
            "details": json.loads(r["details"])}


@app.get("/videos/{video_id}/anomalies")
async def anomalies(video_id: str, p: Pool):
    """Moments that do not belong in this recording, most certain first."""
    v = await video_or_404(p, video_id)
    rows = await p.fetch("SELECT * FROM anomalies WHERE video_id = $1 ORDER BY q_value, p_value, start_s", video_id)
    return {"video_id": video_id, "status": v["status"], "target_false_alarm_share": settings().fdr,
            "anomalies": [{**_event(r), "link": link(v["url"], r["start_s"])} for r in rows]}


@app.post("/search-sound")
async def search_sound(body: SoundRequest, request: Request, p: Pool):
    """Find moments by how they sound: "glass breaking", "crowd laughing", "phone ringing", in any language."""
    if body.video_id:
        await video_or_404(p, body.video_id)
    english = None
    if await asyncio.to_thread(unsure, body.query):
        english = await request.app.state.answerer.english_sound(body.query)
    found = await find_sounds(p, english or body.query, body.video_id, body.top_k)
    return {"query": body.query, **({"understood_as": english} if english else {}), **found}


# ---------------------------------------------------------------- the website (last, so that it never hides an API route)
WEB = Path(__file__).with_name("web")
if WEB.is_dir():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000)
