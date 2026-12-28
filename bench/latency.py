"""How long until a recording is searchable, and how long a search takes.  Version 1 against this engine.

Usage: python -m bench.latency <data folder> <MiniLM folder> <whisper-base folder> <recording>
whisper-base folder: sherpa-onnx-whisper-base from https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
(same weights as openai-whisper "base", which version 1 used, on the same ONNX runtime as everything else here).
Uses its own throw-away database, "<name>_bench".
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import psycopg


def fresh_db() -> str:
    from engine.config import settings
    u = urlsplit(settings().database_url)
    name = u.path.lstrip("/") + "_bench"
    with psycopg.connect(settings().database_url, autocommit=True) as con:
        con.execute(f'DROP DATABASE IF EXISTS "{name}"')
        con.execute(f'CREATE DATABASE "{name}"')
    os.environ["DATABASE_URL"] = url = urlunsplit(u._replace(path="/" + name))
    settings.cache_clear()
    return url


class V1:
    """The original worker and search, step for step."""

    def __init__(self, minilm: Path, whisper: Path | None, url: str) -> None:
        import sherpa_onnx
        from tokenizers import Tokenizer

        from engine.embed import session
        self.sess, self.tok = session(minilm / "model.onnx"), Tokenizer.from_file(str(minilm / "tokenizer.json"))
        self.tok.enable_truncation(256)
        if whisper:
            self.asr = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(whisper / "base-encoder.onnx"), decoder=str(whisper / "base-decoder.onnx"),
                tokens=str(whisper / "base-tokens.txt"), language="en", num_threads=os.cpu_count())
        self.con = psycopg.connect(url, autocommit=True)
        self.con.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.con.execute("CREATE TABLE IF NOT EXISTS youtube_chunks "
                         "(id SERIAL PRIMARY KEY, video_id TEXT, text_content TEXT, embedding vector(384))")

    def encode(self, text: str) -> str:
        e = self.tok.encode(text)
        ids, m = np.array([e.ids]), np.array([e.attention_mask])
        h = self.sess.run(None, {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)})[0][0]
        v = h.mean(0)
        return str((v / np.linalg.norm(v)).tolist())

    def ingest(self, path: Path) -> float:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        from engine.audio import SR, decode
        t, a, text = time.perf_counter(), decode(path), []
        for i in range(0, len(a), 28 * SR):
            s = self.asr.create_stream()
            s.accept_waveform(SR, a[i: i + 28 * SR])
            self.asr.decode_stream(s)
            text.append(s.result.text)
        for c in RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_text(" ".join(text)):
            self.con.execute("INSERT INTO youtube_chunks (video_id, text_content, embedding) VALUES (%s, %s, %s)",
                             ("x", c, self.encode(c)))
        return time.perf_counter() - t

    def search(self, q: str) -> float:
        t = time.perf_counter()
        v = self.encode(q)
        self.con.execute("SELECT text_content, video_id, 1 - (embedding <=> %s::vector) FROM youtube_chunks "
                         "ORDER BY embedding <=> %s::vector LIMIT 3", (v, v)).fetchall()
        return 1000 * (time.perf_counter() - t)


def fill(data: Path, url: str) -> int:
    """About 60,000 passages of real transcript text. Vectors are random: only speed is measured here."""
    from pgvector import HalfVector, Vector

    from engine import db
    from engine.asr import Word
    from engine.chunking import Chunker
    from engine.lang import tokens
    arts = json.loads((data / "Spoken-SQuAD/spoken_train-v1.1.json").read_text())["data"]
    rng, n = np.random.default_rng(0), 0
    centres = rng.normal(size=(len(arts), 384))
    with db.connect() as con, con.cursor() as cur:
        cur.execute("DROP INDEX chunks_embedding")
        for d, a in enumerate(arts):
            c = Chunker()
            text = " ".join(p["context"] for p in a["paragraphs"])
            ch = c.feed([Word(m[0], m.start(), m.end()) for m in re.finditer(r"\S+", text)]) + c.flush()
            v = centres[d] + rng.normal(size=(len(ch), 384))
            v = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
            cur.execute("INSERT INTO videos (id, title, status) VALUES (%s, %s, 'ready')", (f"r{d}", a["title"]))
            with cur.copy("COPY chunks (video_id, seq, start_s, end_s, body, embedding) FROM STDIN (FORMAT BINARY)") as cp:
                cp.set_types(["text", "int4", "float4", "float4", "text", "halfvec"])
                for x, y in zip(ch, v, strict=True):
                    cp.write_row((f"r{d}", x.seq, x.start, x.end, x.text, HalfVector(y)))
            with cur.copy("COPY youtube_chunks (video_id, text_content, embedding) FROM STDIN (FORMAT BINARY)") as cp:
                cp.set_types(["text", "text", "vector"])
                for x, y in zip(ch, v, strict=True):
                    cp.write_row((f"r{d}", x.text, Vector(y)))
            n += len(ch)
        rows = cur.execute("SELECT c.id, c.body FROM chunks c LEFT JOIN postings p ON p.chunk_id = c.id "
                           "WHERE p.chunk_id IS NULL ORDER BY 1").fetchall()
        for i in range(0, len(rows), 2000):
            pairs = [(k, t) for k, body in rows[i: i + 2000] for t in tokens(body)]
            cur.execute("SELECT index_tokens('english_stem', %s::bigint[], %s::text[])",
                        ([k for k, _ in pairs], [t for _, t in pairs]))
        cur.execute(db.SCHEMA)
        cur.execute("VACUUM ANALYZE")
    return n


def show(name: str, ms: list[float]) -> None:
    print(f"{name:34s} p50 {np.median(ms):6.1f} ms   p95 {np.percentile(ms, 95):6.1f} ms", flush=True)


async def v2_queries(qs: list[str]) -> None:
    from engine import db
    from engine.search import search
    pool = await db.pool()
    for name, kw in (("version 2, fast (rerank off)", {"rerank": False}), ("version 2, best (rerank on)", {})):
        await search(pool, "warm up", **kw)
        show(name, [(await search(pool, q, **kw))[1]["total"] for q in (x + (" " if kw else "?") for x in qs)])
    show("version 2, one video, rerank off",
         [(await search(pool, "so " + q, video_id=f"r{i % 300}", rerank=False))[1]["total"] for i, q in enumerate(qs)])
    await pool.close()


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    data, minilm, whisper, rec = map(Path, sys.argv[1:])
    url = fresh_db()
    from engine import db
    from engine.asr import recogniser
    from engine.embed import embedder, reranker
    from engine.pipeline import ingest
    from engine.sound import tagger
    db.migrate()
    v1 = V1(minilm, whisper, url)
    for load in (recogniser, embedder, tagger, reranker):
        load()
    print("INGESTION (models already loaded)")
    print(f"version 1: searchable after {v1.ingest(rec):.1f} s, at the very end")
    print("version 2:", ingest("rec", rec, url=None, title="rec")["seconds"], flush=True)
    print(f"SEARCH over {fill(data, url):,} passages")
    arts = json.loads((data / "Spoken-SQuAD/spoken_test-v1.1.json").read_text())["data"]
    qs = [q["question"] for a in arts for p in a["paragraphs"] for q in p["qas"]][::27][:200]
    v1.search("warm up")
    show("version 1", [v1.search(q) for q in qs])
    asyncio.run(v2_queries(qs))


if __name__ == "__main__":
    main()
