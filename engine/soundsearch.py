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
WEAK = 0.1               # best scores under this are guesses, and are reported as such


@lru_cache(maxsize=1)
def _label_vectors() -> np.ndarray:
    return embedder().encode([f"the sound of {x.lower()}" for x in labels()])


def label_weights(query: str) -> np.ndarray:
    """Non-negative weights over the 527 classes, summing to 1."""
    sim = _label_vectors() @ embedder().query(f"the sound of {query.lower()}")
    best = np.argsort(-sim)[:TOP_LABELS]
    w = np.zeros(len(sim), np.float32)
    best = best[sim[best] >= sim[best[0]] - 0.05]                # "laughing" must not also listen for "humming"
    w[best] = np.exp((sim[best] - sim[best[0]]) / 0.03)          # close matches share the weight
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
    out = {"listening_for": [labels()[i] for i in best if w[i] >= 0.05], "matches": moments}
    if not moments or moments[0]["score"] < WEAK:
        out["note"] = "Nothing here clearly matches. These are only the closest moments."
    return out


# Classes that describe talking or the room rather than something that happens.
_BACKGROUND = ("speech", "narration", "conversation", "silence", "inside,", "outside,", "babbling", "hubbub",
               "chatter", "field recording", "noise", "echo", "reverberation")


async def heard(pool: asyncpg.Pool, video_id: str) -> list[dict]:
    """The clearest sounds in one recording and when they occur, for questions about what can be heard."""
    rows = await pool.fetch("SELECT start_s, probs FROM sounds WHERE video_id = $1 ORDER BY start_s", video_id)
    if not rows:
        return []
    return await asyncio.to_thread(_clear_sounds, np.array([r["start_s"] for r in rows]),
                                   np.stack([r["probs"].to_numpy() for r in rows]).astype(np.float32))


def _clear_sounds(starts: np.ndarray, probs: np.ndarray, limit: int = 10) -> list[dict]:
    names, peak, out = labels(), probs.max(0), []
    for j in np.argsort(-peak):
        if peak[j] < 0.4 or len(out) == limit:
            break
        if any(b in names[j].lower() for b in _BACKGROUND):
            continue
        spans: list[list[float]] = []
        for t in starts[probs[:, j] >= 0.25]:
            if spans and t <= spans[-1][1] + 1:
                spans[-1][1] = float(t + WIN_S)
            else:
                spans.append([float(t), float(t + WIN_S)])
        out.append({"label": names[j], "times": spans, "peak": round(float(peak[j]), 2)})
    return out
