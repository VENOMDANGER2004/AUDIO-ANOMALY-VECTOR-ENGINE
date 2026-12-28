"""Search over what was said: vectors + BM25, combined in one SQL round trip, then reranked.

The two are combined by score, not by rank. Rank fusion gives the best keyword match a full vote even when it shares
only stray words with the question, which buries right answers in other languages (bench/languages.py).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass

import asyncpg
import numpy as np
from pgvector import HalfVector

from .embed import embedder, reranker
from .lang import llm_tokens, stemmer, tokens

CANDIDATES = 50          # taken from each of the two searches
RERANK = 15              # fused candidates the cross-encoder reads
KEYWORDS = 0.12          # most that matching words can add to a passage's similarity
COVERAGE = 0.5           # below this share of the question's rare words, the bonus shrinks: stray words prove little
SURE = 0.9               # a best match below this means the question is not about one particular passage
OVERVIEW_TOKENS = 4_500  # fits free LLM plans that allow 8,000 tokens a minute


def _sql(filtered: bool) -> str:
    dense_where = "WHERE video_id = $6" if filtered else ""
    lex_where = "WHERE p.chunk_id IN (SELECT id FROM chunks WHERE video_id = $6)" if filtered else ""
    return f"""
    WITH dense AS (
        SELECT id FROM chunks {dense_where} ORDER BY embedding <=> $1 LIMIT {CANDIDATES}
    ), words AS MATERIALIZED (                    -- each query word with its rarity; id is null if nobody ever said it
        SELECT w.tok, t.id, ln(1 + (greatest($4::float8, t.df) - coalesce(t.df, 0) + 0.5) / (coalesce(t.df, 0) + 0.5)) AS idf
        FROM query_words($5::text[], $2::text[]) w LEFT JOIN terms t ON t.term = w.lexeme AND t.df > 0
    ), q AS MATERIALIZED (
        SELECT id, max(idf) AS idf FROM words WHERE id IS NOT NULL GROUP BY id
    ), whole AS (                                 -- what a passage with every query word would have
        SELECT sum(i) AS idf FROM (SELECT min(idf) AS i FROM words GROUP BY tok) x
    ), lexical AS (
        SELECT p.chunk_id AS id, sum(p.weight * q.idf) AS bm25, sum(q.idf) AS found
        FROM q JOIN postings p ON p.term_id = q.id {lex_where}
        GROUP BY p.chunk_id ORDER BY bm25 DESC, p.chunk_id LIMIT {CANDIDATES}
    ), scored AS (
        SELECT c.id, 1 - (c.embedding <=> $1) AS similarity,
               coalesce({KEYWORDS} * l.bm25 / (2.2 * w.idf) * least(1, l.found / ({COVERAGE} * w.idf)), 0) AS bonus
        FROM (SELECT id FROM dense UNION SELECT id FROM lexical) u JOIN chunks c USING (id)
             LEFT JOIN lexical l USING (id) CROSS JOIN whole w
    )
    SELECT c.id, c.video_id, v.title, v.url, v.language, c.start_s, c.end_s, c.body, c.marks, s.similarity
    FROM (SELECT * FROM scored ORDER BY similarity + bonus DESC, id LIMIT $3) s
         JOIN chunks c USING (id) JOIN videos v ON v.id = c.video_id
    ORDER BY s.similarity + s.bonus DESC, c.id"""


_ALL, _ONE_VIDEO = _sql(False), _sql(True)
_corpus = (0.0, 0.0, ["simple"])     # (expires at, number of passages, stemmers in use)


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
    language: str = "en"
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
    return {w[:5] for w in tokens(text) if len(w) > 3 or not w.isascii()}


def _sentences(hit: Hit, marks: list) -> list[str]:
    cuts = [int(o) for o, _ in marks] + [len(hit.text) + 1]
    return [hit.text[a: b - 1] for a, b in zip(cuts, cuts[1:], strict=False)]


def pinpoint(hit: Hit, query: str, marks: list) -> bool:
    """Pick the sentence that shares most words with the query. False if none shares any: then keep the passage start."""
    hit.moment, want = hit.start, _stems(query)
    if not marks:
        return True
    sents = _sentences(hit, marks)
    overlap = [len(want & _stems(x)) for x in sents]
    best = max(range(len(sents)), key=lambda i: (overlap[i], -i))
    hit.quote = sents[best]
    if overlap[best]:
        hit.moment = float(marks[best][1])
    return bool(overlap[best]) or len(sents) == 1


def pinpoint_by_meaning(hits: list[tuple[Hit, list]], query: str) -> None:
    """The same for passages without a word in common, such as an English question about a Hindi video."""
    sents = [(h, marks, i, x) for h, marks in hits for i, x in enumerate(_sentences(h, marks))]
    if not sents:
        return
    sim = embedder().encode([x for *_, x in sents]) @ embedder().query(query)
    best: dict[int, float] = {}
    for (h, marks, i, x), s in zip(sents, sim, strict=True):
        if s > best.get(h.id, -1.0):
            best[h.id], h.quote, h.moment = float(s), x, float(marks[i][1])


async def _corpus_facts(con: asyncpg.Connection) -> tuple[float, list[str]]:
    """How many passages there are (to weigh how rare a word is) and which languages need stemming. Kept for 30 s."""
    global _corpus
    now = time.monotonic()
    if now >= _corpus[0]:
        n = float(await con.fetchval("SELECT count(*) FROM chunks"))
        langs = [r[0] for r in await con.fetch("SELECT DISTINCT language FROM videos")]
        _corpus = (now + 30, n, sorted({"simple", *map(stemmer, langs)}))
    return _corpus[1], _corpus[2]


async def search(pool: asyncpg.Pool, query: str, *, video_id: str | None = None, top_k: int = 5,
                 rerank: bool = True) -> tuple[list[Hit], dict[str, float]]:
    t0 = time.perf_counter()
    vec = await asyncio.to_thread(embedder().query, query)          # model work never blocks the event loop
    t1 = time.perf_counter()
    limit = max(top_k, RERANK) if rerank else top_k
    async with pool.acquire() as con:
        n, stemmers = await _corpus_facts(con)
        args = [HalfVector(np.asarray(vec)), tokens(query), limit, n, stemmers]
        rows = await con.fetch(_ONE_VIDEO, *args, video_id) if video_id else await con.fetch(_ALL, *args)
    hits = [Hit(r["id"], r["video_id"], r["title"], r["url"], r["start_s"], r["end_s"], r["body"], r["similarity"],
                r["language"]) for r in rows]
    t2 = time.perf_counter()
    # The reranker only knows English. For anything else the fused order is better than its guess.
    if rerank and len(hits) > 1 and query.isascii() and all(h.language == "en" for h in hits):
        logits = await asyncio.to_thread(reranker().score, query, [h.text for h in hits])
        for h, x in zip(hits, logits, strict=True):
            h.relevance = float(1 / (1 + np.exp(-x)))
        hits.sort(key=lambda h: -h.relevance)
    t3 = time.perf_counter()
    marks = {r["id"]: json.loads(r["marks"]) for r in rows}
    if lost := [(h, marks[h.id]) for h in hits[:top_k] if not pinpoint(h, query, marks[h.id])]:
        await asyncio.to_thread(pinpoint_by_meaning, lost, query)
    t4 = time.perf_counter()
    ms = {"embed": t1 - t0, "database": t2 - t1, "rerank": t3 - t2, "moment": t4 - t3, "total": t4 - t0}
    return hits[:top_k], {k: round(1000 * v, 1) for k, v in ms.items()}


async def whole_recording(pool: asyncpg.Pool, query: str, video_id: str, hits: list[Hit]) -> tuple[list[Hit], int]:
    """Passages spread evenly over one recording, with its start, its end and the best matches, in time order.

    Five best matches cannot answer "what is this about?" or "how does it end?": nothing in the text resembles
    the question. Also returns how many passages the recording has, so the reader knows if some are missing.
    """
    vec = await asyncio.to_thread(embedder().query, query)
    rows = await pool.fetch("""
        SELECT c.id, c.video_id, v.title, v.url, v.language, c.start_s, c.end_s, c.body, c.marks, 1 - (c.embedding <=> $1) AS sim
        FROM chunks c JOIN videos v ON v.id = c.video_id WHERE c.video_id = $2 ORDER BY c.seq""",
                            HalfVector(np.asarray(vec)), video_id)
    best, cost = {h.id for h in hits}, [llm_tokens(r["body"]) for r in rows]
    keep = {i for i, r in enumerate(rows) if r["id"] in best}
    for i in sorted(range(len(rows)), key=lambda i: -rows[i]["sim"]):           # up to half: closest to the question
        if sum(cost[j] for j in keep) + cost[i] > OVERVIEW_TOKENS / 2:
            break
        keep.add(i)
    n = int((OVERVIEW_TOKENS - sum(cost[i] for i in keep)) / max(1.0, np.mean(cost))) if rows else 0
    if sum(cost) <= OVERVIEW_TOKENS:
        keep = set(range(len(rows)))
    elif rows:                                                                  # the rest: evenly from start to end
        keep |= {round(i) for i in np.linspace(0, len(rows) - 1, max(2, n))}
    out, lost = [], []
    for i in sorted(keep):
        r = rows[i]
        h = Hit(r["id"], r["video_id"], r["title"], r["url"], r["start_s"], r["end_s"], r["body"], r["sim"], r["language"])
        if not pinpoint(h, query, marks := json.loads(r["marks"])):
            lost.append((h, marks))
        out.append(h)
    lost.sort(key=lambda x: -x[0].similarity)
    await asyncio.to_thread(pinpoint_by_meaning, lost[:8], query)               # the likeliest sources; it takes time
    return out, len(rows)
