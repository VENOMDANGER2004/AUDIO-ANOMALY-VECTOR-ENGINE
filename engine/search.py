"""Search over what was said: vectors + BM25, fused in one SQL round trip, then reranked."""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass

import asyncpg
import numpy as np
from pgvector import HalfVector

from .embed import embedder, reranker

CANDIDATES = 50          # taken from each of the two searches
RERANK = 15              # fused candidates the cross-encoder reads
SURE = 0.9               # a best match below this means the question is not about one particular passage
OVERVIEW_CHARS = 14_000  # about 3,500 tokens: fits free LLM plans that allow 8,000 tokens a minute


def _sql(filtered: bool) -> str:
    dense_where = "WHERE video_id = $5" if filtered else ""
    lex_where = "WHERE p.chunk_id IN (SELECT id FROM chunks WHERE video_id = $5)" if filtered else ""
    return f"""
    WITH dense AS (
        SELECT id, row_number() OVER (ORDER BY dist) AS r FROM (
            SELECT id, embedding <=> $1 AS dist FROM chunks {dense_where}
            ORDER BY embedding <=> $1 LIMIT {CANDIDATES}) x
    ), q AS MATERIALIZED (
        SELECT t.id, ln(1 + (greatest($4::float8, t.df) - t.df + 0.5) / (t.df + 0.5)) AS idf
        FROM unnest(tsvector_to_array(to_tsvector('english', $2))) u(term) JOIN terms t USING (term)
        WHERE t.df > 0
    ), lexical AS (
        SELECT id, row_number() OVER (ORDER BY s DESC, id) AS r FROM (
            SELECT p.chunk_id AS id, sum(p.weight * q.idf) AS s
            FROM q JOIN postings p ON p.term_id = q.id {lex_where}
            GROUP BY p.chunk_id ORDER BY s DESC, p.chunk_id LIMIT {CANDIDATES}) y
    ), fused AS (
        SELECT id, sum(1.0 / (60 + r)) AS s
        FROM (SELECT * FROM dense UNION ALL SELECT * FROM lexical) u
        GROUP BY id ORDER BY s DESC, id LIMIT $3
    )
    SELECT c.id, c.video_id, v.title, v.url, c.start_s, c.end_s, c.body, c.marks,
           1 - (c.embedding <=> $1) AS similarity
    FROM fused f JOIN chunks c USING (id) JOIN videos v ON v.id = c.video_id
    ORDER BY f.s DESC, c.id"""


_ALL, _ONE_VIDEO = _sql(False), _sql(True)
_total = (0.0, 0.0)      # (expires at, number of chunks): only used to weigh how rare a word is


@dataclass(slots=True)
class Hit:
    id: int
    video_id: str
    title: str
    url: str | None
    start: float
    end: float
    text: str
    similarity: float
    moment: float = 0.0                      # start of the sentence that matches best
    quote: str = ""
    relevance: float | None = None

    def public(self) -> dict:
        d = asdict(self)
        d.pop("id")
        d.update(start=round(self.start, 1), end=round(self.end, 1), moment=round(self.moment, 1),
                 link=link(self.url, self.moment),
                 score=round(d.pop("similarity"), 4))
        d.pop("url")
        if self.relevance is not None:
            d["relevance"] = round(self.relevance, 4)
        return d


def link(url: str | None, start: float) -> str | None:
    """A link that opens the video at the right second."""
    if not url:
        return None
    return f"{url}{'&' if '?' in url else '?'}t={max(0, int(start))}s"


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


def pinpoint(hit: Hit, query: str, marks: list) -> None:
    """Pick the sentence that shares most words with the query; without any overlap keep the passage start."""
    hit.moment, want = hit.start, _stems(query)
    if not marks:
        return
    cuts = [int(o) for o, _ in marks] + [len(hit.text) + 1]
    sents = [hit.text[a: b - 1] for a, b in zip(cuts, cuts[1:], strict=False)]
    overlap = [len(want & _stems(x)) for x in sents]
    best = max(range(len(sents)), key=lambda i: (overlap[i], -i))
    hit.quote = sents[best]
    if overlap[best]:
        hit.moment = float(marks[best][1])


async def _chunk_count(con: asyncpg.Connection) -> float:
    global _total
    now = time.monotonic()
    if now >= _total[0]:
        _total = (now + 60, float(await con.fetchval("SELECT count(*) FROM chunks")))
    return _total[1]


async def search(pool: asyncpg.Pool, query: str, *, video_id: str | None = None, top_k: int = 5,
                 rerank: bool = True) -> tuple[list[Hit], dict[str, float]]:
    t0 = time.perf_counter()
    vec = await asyncio.to_thread(embedder().query, query)          # model work never blocks the event loop
    t1 = time.perf_counter()
    limit = max(top_k, RERANK) if rerank else top_k
    async with pool.acquire() as con:
        args = [HalfVector(np.asarray(vec)), query, limit, await _chunk_count(con)]
        rows = await con.fetch(_ONE_VIDEO, *args, video_id) if video_id else await con.fetch(_ALL, *args)
    hits = [Hit(r["id"], r["video_id"], r["title"], r["url"], r["start_s"], r["end_s"], r["body"], r["similarity"])
            for r in rows]
    t2 = time.perf_counter()
    if rerank and len(hits) > 1:
        logits = await asyncio.to_thread(reranker().score, query, [h.text for h in hits])
        for h, x in zip(hits, logits, strict=True):
            h.relevance = float(1 / (1 + np.exp(-x)))
        hits.sort(key=lambda h: -h.relevance)
    t3 = time.perf_counter()
    ms = {"embed": t1 - t0, "database": t2 - t1, "rerank": t3 - t2, "total": t3 - t0}
    marks = {r["id"]: json.loads(r["marks"]) for r in rows}
    for h in hits[:top_k]:
        pinpoint(h, query, marks[h.id])
    return hits[:top_k], {k: round(1000 * v, 1) for k, v in ms.items()}


async def whole_recording(pool: asyncpg.Pool, query: str, video_id: str, hits: list[Hit]) -> tuple[list[Hit], int]:
    """Passages spread evenly over one recording, with its start, its end and the best matches, in time order.

    Five best matches cannot answer "what is this about?" or "how does it end?": nothing in the text resembles
    the question. Also returns how many passages the recording has, so the reader knows if some are missing.
    """
    vec = await asyncio.to_thread(embedder().query, query)
    rows = await pool.fetch("""
        SELECT c.id, c.video_id, v.title, v.url, c.start_s, c.end_s, c.body, c.marks, 1 - (c.embedding <=> $1) AS sim
        FROM chunks c JOIN videos v ON v.id = c.video_id WHERE c.video_id = $2 ORDER BY c.seq""",
                            HalfVector(np.asarray(vec)), video_id)
    best = {h.id for h in hits}
    keep = {i for i, r in enumerate(rows) if r["id"] in best}
    room = OVERVIEW_CHARS - sum(len(rows[i]["body"]) for i in keep)
    n = int(room / max(1.0, np.mean([len(r["body"]) for r in rows]))) if rows else 0
    keep |= set(range(len(rows))) if n >= len(rows) else {round(i) for i in np.linspace(0, len(rows) - 1, max(2, n))}
    out = []
    for i in sorted(keep):
        r = rows[i]
        h = Hit(r["id"], r["video_id"], r["title"], r["url"], r["start_s"], r["end_s"], r["body"], r["sim"])
        pinpoint(h, query, json.loads(r["marks"]))
        out.append(h)
    return out, len(rows)
