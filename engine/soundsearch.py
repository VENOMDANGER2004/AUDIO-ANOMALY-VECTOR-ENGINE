"""Search by sound: map a description to AudioSet classes, then rank moments by how strongly they contain them."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from functools import lru_cache

import asyncpg
import numpy as np
from pgvector import HalfVector

from .audio import HOP_S, WIN_S
from .embed import embedder
from .search import link
from .sound import labels

TOP_LABELS = 4
UNSURE = 0.895           # English descriptions nearly always match some class name better than this
WEAK = 0.1               # best scores under this are guesses, and are reported as such


@lru_cache(maxsize=1)
def _names() -> tuple[np.ndarray, np.ndarray]:
    """Every name a class goes by ("Bang, thud" is two), with its class number and vector."""
    names = [(i, n.strip().lower()) for i, label in enumerate(labels()) for n in label.split(",")]
    return np.array([i for i, _ in names]), embedder().encode([f"the sound of {n}" for _, n in names])


def _similarity(query: str) -> np.ndarray:
    classes, vecs = _names()
    sim = np.full(len(labels()), -1.0, np.float32)
    np.maximum.at(sim, classes, vecs @ embedder().query(f"the sound of {query.lower()}"))
    return sim


def unsure(query: str) -> bool:
    """True if the description is probably not English, where matching it to the English class names is unreliable."""
    return not query.isascii() or float(_similarity(query).max()) < UNSURE


def label_weights(query: str) -> np.ndarray:
    """Non-negative weights over the 527 classes, summing to 1."""
    sim = _similarity(query)
    best = np.argsort(-sim)[:TOP_LABELS]
    w = np.zeros(len(sim), np.float32)
    best = best[sim[best] >= sim[best[0]] - 0.03]                # "laughing" must not also listen for "humming"
    w[best] = np.exp((sim[best] - sim[best[0]]) / 0.01)          # close matches share the weight
    return w / w.sum()


def _join(rows: Iterable[Mapping], top_k: int) -> list[dict]:
    """Best moments first. A moment is a peak with its neighbours, as long as they still sound clearly like it."""
    rows = sorted(rows, key=lambda r: -r["score"])
    score = {(r["video_id"], round(r["start_s"] / HOP_S)): r["score"] for r in rows}
    moments: list[dict] = []
    used: set[tuple[str, int]] = set()
    for r in rows:
        vid, i = r["video_id"], round(r["start_s"] / HOP_S)
        if (vid, i) in used:
            continue
        first = last = i
        while score.get((vid, first - 1), 0.0) >= 0.4 * r["score"] and (vid, first - 1) not in used:
            first -= 1
        while score.get((vid, last + 1), 0.0) >= 0.4 * r["score"] and (vid, last + 1) not in used:
            last += 1
        used.update((vid, k) for k in range(first - 1, last + 2))
        moments.append({"video_id": vid, "title": r["title"], "url": r["url"], "start": first * HOP_S,
                        "end": last * HOP_S + WIN_S, "score": round(r["score"], 4)})
        if len(moments) == top_k:
            break
    return moments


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
