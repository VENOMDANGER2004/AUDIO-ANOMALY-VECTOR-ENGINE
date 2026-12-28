"""Search by sound: map a description to AudioSet classes, then rank moments by how strongly they contain them."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from functools import lru_cache

import asyncpg
import numpy as np
from pgvector import HalfVector

from .audio import WIN_S
from .embed import embedder
from .search import link
from .sound import labels

TOP_LABELS = 4


@lru_cache(maxsize=1)
def _label_vectors() -> np.ndarray:
    return embedder().encode([f"the sound of {x.lower()}" for x in labels()])


def label_weights(query: str) -> np.ndarray:
    """Non-negative weights over the 527 classes, summing to 1."""
    sim = _label_vectors() @ embedder().query(f"the sound of {query.lower()}")
    best = np.argsort(-sim)[:TOP_LABELS]
    w = np.zeros(len(sim), np.float32)
    w[best] = np.exp((sim[best] - sim[best[0]]) / 0.03)          # close matches share, distant ones fade out
    return w / w.sum()


def _join(rows: Iterable[Mapping], top_k: int) -> list[dict]:
    """Windows that touch or overlap are one moment, scored by its best window."""
    moments: list[dict] = []
    for r in sorted(rows, key=lambda r: (r["video_id"], r["start_s"])):
        last = moments[-1] if moments else None
        if last and last["video_id"] == r["video_id"] and r["start_s"] <= last["end"]:
            last["end"] = r["start_s"] + WIN_S
            last["score"] = max(last["score"], round(r["score"], 4))
        else:
            moments.append({"video_id": r["video_id"], "title": r["title"], "url": r["url"], "start": r["start_s"],
                            "end": r["start_s"] + WIN_S, "score": round(r["score"], 4)})
    return sorted(moments, key=lambda m: -m["score"])[:top_k]


async def find_sounds(pool: asyncpg.Pool, query: str, video_id: str | None, top_k: int) -> dict:
    w = await asyncio.to_thread(label_weights, query)
    where = "WHERE s.video_id = $3" if video_id else ""
    args = [HalfVector(w), top_k * 20] + ([video_id] if video_id else [])
    rows = await pool.fetch(f"""
        SELECT s.video_id, s.start_s, -(s.probs <#> $1) AS score, v.title, v.url
        FROM sounds s JOIN videos v ON v.id = s.video_id {where}
        ORDER BY s.probs <#> $1 LIMIT $2""", *args)
    moments = _join(rows, top_k)
    for m in moments:
        m["link"] = link(m.pop("url"), m["start"])
    best = np.argsort(-w)[:TOP_LABELS]
    return {"listening_for": [labels()[i] for i in best if w[i] >= 0.05], "matches": moments}
