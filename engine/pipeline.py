"""One recording, start to finish: decode, transcribe, index, fingerprint, find anomalies."""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from itertools import chain, groupby, islice
from pathlib import Path

import numpy as np
import psycopg
from pgvector import HalfVector

from . import db
from .anomaly import detect
from .asr import identify, recogniser, speech_segments
from .audio import SR, decode, window_starts
from .chunking import Chunk, Chunker
from .config import settings
from .embed import DIM, Embedder, embedder
from .lang import stemmer, tokens
from .sound import tagger
from .sources import PermanentError

log = logging.getLogger("engine.pipeline")
Progress = Callable[..., None]


class Busy(RuntimeError):
    """Another worker is already indexing this video."""


def _begin(con: psycopg.Connection, video_id: str, url: str | None, title: str, duration: float,
           lang: str = "en") -> None:
    """Start clean: a second run replaces the first one instead of duplicating it."""
    with con.transaction():
        con.execute("SELECT forget_terms(%s)", (video_id,))
        con.execute("DELETE FROM videos WHERE id = %s", (video_id,))
        con.execute("INSERT INTO videos (id, url, title, duration_s, language) VALUES (%s, %s, %s, %s, %s)",
                    (video_id, url, title.replace("\x00", ""), duration, lang))


def _store_chunks(con: psycopg.Connection, video_id: str, chunks: list[Chunk], lang: str = "en") -> np.ndarray:
    if not chunks:
        return np.empty((0, DIM), np.float32)
    vecs = embedder().passages([c.text for c in chunks], lang)
    with con.transaction():
        ids = []
        with con.cursor() as cur:
            cur.executemany("INSERT INTO chunks (video_id, seq, start_s, end_s, body, marks, embedding) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
                            [(video_id, c.seq, c.start, c.end, c.text, json.dumps(c.marks), HalfVector(v))
                             for c, v in zip(chunks, vecs, strict=True)], returning=True)
            while True:
                ids.append(cur.fetchone()[0])
                if not cur.nextset():
                    break
        pairs = [(i, t) for i, c in zip(ids, chunks, strict=True) for t in tokens(c.text)]
        con.execute("SELECT index_tokens(%s, %s::bigint[], %s::text[])",
                    (stemmer(lang), [i for i, _ in pairs], [t for _, t in pairs]))
    return vecs


def ingest(video_id: str, path: Path, *, url: str | None, title: str, force: bool = False, language: str | None = None,
           progress: Progress = lambda *a, **k: None) -> dict:
    t0 = time.perf_counter()
    with db.connect() as con:
        if not con.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (video_id,)).fetchone()[0]:
            raise Busy(f"{video_id} is already being indexed")
        row = con.execute("SELECT status FROM videos WHERE id = %s", (video_id,)).fetchone()
        if row and row[0] == "ready" and not force:
            return {"status": "completed", "video_id": video_id, "note": "already indexed"}

        progress("decoding", 1, video_id=video_id)
        audio = decode(path)
        duration = len(audio) / SR
        if duration > settings().max_audio_minutes * 60:
            raise PermanentError(f"longer than the {settings().max_audio_minutes}-minute limit")
        segments = speech_segments(audio)
        head = list(islice(segments, 4))
        lang = language or identify(audio, head)
        _begin(con, video_id, url, title, duration, lang)
        progress("transcribing", 4, video_id=video_id, language=lang)
        speech = recogniser(lang).transcribe(audio, chain(head, segments), lang)

        # 1. What was said. Passages are committed as they are recognised, so search works long before the end.
        chunker, chunks, vecs, first = Chunker(), [], [], None
        for end, words in speech:
            if new := chunker.feed(words):
                vecs.append(_store_chunks(con, video_id, new, lang))
                chunks += new
                first = first or time.perf_counter() - t0
            progress("transcribing", 5 + 65 * end / duration, video_id=video_id, language=lang,
                     searchable_until_s=round(end))
        if new := chunker.flush():
            vecs.append(_store_chunks(con, video_id, new, lang))
            chunks += new
            first = first or time.perf_counter() - t0
        t_text = time.perf_counter()

        # 2. What was heard.
        progress("listening for sounds", 72, video_id=video_id)
        probs = tagger().probabilities(audio)
        starts = window_starts(len(audio))
        with con.cursor() as cur, cur.copy(
                "COPY sounds (video_id, start_s, probs) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["text", "float4", "halfvec"])
            for s, p in zip(starts, probs, strict=True):
                cp.write_row((video_id, float(s), HalfVector(p)))
        t_sound = time.perf_counter()

        # 3. What does not belong.
        progress("looking for anomalies", 95, video_id=video_id)
        found = detect(audio, probs, chunks, np.concatenate(vecs) if vecs else None, fdr=settings().fdr)
        with con.transaction(), con.cursor() as cur:
            cur.executemany(
                "INSERT INTO anomalies (video_id, start_s, end_s, channel, label, p_value, q_value, details) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(video_id, a.start, a.end, a.channel, a.label, a.p_value, a.q_value, json.dumps(a.details))
                 for a in found])
            cur.execute("UPDATE videos SET status = 'ready', error = NULL, updated_at = now() WHERE id = %s",
                        (video_id,))
    t1 = time.perf_counter()
    out = {"status": "completed", "video_id": video_id, "title": title, "language": lang, "duration_s": round(duration, 1),
           "chunks_saved": len(chunks), "anomalies": len(found),
           "seconds": {"first_searchable": round(first, 1) if first else None, "transcript": round(t_text - t0, 1),
                       "sounds": round(t_sound - t_text, 1), "anomalies": round(t1 - t_sound, 1),
                       "total": round(t1 - t0, 1)}}
    log.info("indexed %s", out)
    return out


def mark_failed(video_id: str, reason: str) -> None:
    """Record why a job failed. A video that is already usable stays usable."""
    with db.connect() as con:
        con.execute("""INSERT INTO videos (id, status, error) VALUES (%s, 'failed', %s)
                       ON CONFLICT (id) DO UPDATE SET status = 'failed', error = excluded.error, updated_at = now()
                       WHERE videos.status <> 'ready'""", (video_id, reason[:500]))


def refresh_vectors() -> int:
    """After an update that changes the embedding model, recompute stored vectors. Nothing is transcribed again."""
    with db.connect() as con, con.transaction():
        con.execute("SELECT pg_advisory_xact_lock(%s)", (7_426_002,))
        row = con.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        if row and row[0] == Embedder.NAME:
            return 0
        rows = con.execute("SELECT v.language, c.id, c.body FROM chunks c JOIN videos v ON v.id = c.video_id "
                           "ORDER BY 1, 2").fetchall()
        if rows:
            log.info("new embedding model: recomputing %d passages", len(rows))
        for lang, group in groupby(rows, key=lambda r: r[0]):
            _, ids, texts = zip(*group, strict=True)
            with con.cursor() as cur:
                cur.executemany("UPDATE chunks SET embedding = %s WHERE id = %s",
                                [(HalfVector(v), i) for v, i in
                                 zip(embedder().passages(list(texts), lang), ids, strict=True)])
        con.execute("INSERT INTO meta VALUES ('embedder', %s) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                    (Embedder.NAME,))
        return len(rows)
