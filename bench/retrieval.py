"""Does search return the passage that holds the answer?  Version 1 against this engine.

Data: Spoken-SQuAD, 48 articles read aloud and machine-transcribed, 5,351 questions with known answer positions.
Settings were chosen on every third article; only the other articles are scored here.
Usage: python -m bench.retrieval <data folder> <MiniLM folder with model.onnx + tokenizer.json> [--wer 54]
Uses its own throw-away database, "<name>_bench".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import psycopg


def corpus(folder: Path, wer: str):
    name = "spoken_test-v1.1" + (f"_WER{wer}" if wer else "") + ".json"
    docs, qs = [], []
    for ai, art in enumerate(json.loads((folder / "Spoken-SQuAD" / name).read_text())["data"]):
        text = ""
        for p in art["paragraphs"]:
            off = len(text)
            text += p["context"].rstrip() + " "
            for q in p["qas"]:
                a = q["answers"][0]
                qs.append((ai, q["question"], off + a["answer_start"], off + a["answer_start"] + len(a["text"])))
        docs.append((art["title"].replace("_", " "), text))
    return docs, qs


def score(ranked, qs) -> dict:
    """hit@k: one of the first k passages contains the whole answer at its true position."""
    pos = [next((i for i, (d, s, e) in enumerate(r) if d == q[0] and s <= q[2] and e >= q[3]), 99)
           for r, q in zip(ranked, qs, strict=True)]
    return {**{f"hit@{k}": round(100 * float(np.mean([p < k for p in pos])), 1) for k in (1, 3, 5, 10)},
            "MRR@10": round(float(np.mean([1 / (p + 1) if p < 10 else 0 for p in pos])), 3)}


def version_1(docs, qs, model: Path):
    """500-character chunks, all-MiniLM-L6-v2, plain cosine similarity."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from tokenizers import Tokenizer

    from engine.embed import session
    sess, tok = session(model / "model.onnx"), Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.enable_truncation(256)
    tok.enable_padding()

    def enc(xs):
        out = np.empty((len(xs), 384), np.float32)
        order = np.argsort([len(x) for x in xs])
        for a in range(0, len(xs), 16):
            idx = order[a:a + 16]
            e = tok.encode_batch([xs[i] for i in idx])
            ids, m = (np.array([getattr(z, k) for z in e], np.int64) for k in ("ids", "attention_mask"))
            h = sess.run(None, {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)})[0]
            v = (h * m[..., None]).sum(1)
            out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out

    sp, spans, texts = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, add_start_index=True), [], []
    for d, (_, t) in enumerate(docs):
        for c in sp.create_documents([t]):
            s = c.metadata["start_index"]
            spans.append((d, s, s + len(c.page_content)))
            texts.append(c.page_content)
    sim = enc([q[1] for q in qs]) @ enc(texts).T
    return [[spans[i] for i in np.argsort(-row)[:10]] for row in sim]


async def version_2(docs, qs, rerank: bool):
    from engine import db
    from engine.search import search
    pool = await db.pool()
    out, ms = [], []
    for _, q, *_ in qs:
        hits, t = await search(pool, q, top_k=10, rerank=rerank)
        out.append([(int(h.video_id), h.start, h.end) for h in hits])
        ms.append(t["total"])
    await pool.close()
    return out, ms


def load(docs):
    from engine import db
    from engine.asr import Word
    from engine.chunking import Chunker
    from engine.pipeline import _begin, _store_chunks
    db.migrate()
    with db.connect() as con:
        for d, (title, text) in enumerate(docs):              # character offsets stand in for seconds
            words = [Word(m[0], m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            c = Chunker()
            _begin(con, str(d), None, title, len(text))
            _store_chunks(con, str(d), c.feed(words) + c.flush())
        con.execute("VACUUM ANALYZE")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("minilm", type=Path)
    ap.add_argument("--wer", default="", choices=["", "44", "54"], help="noisier transcripts (default: 23%% WER)")
    ap.add_argument("--questions", type=int, default=1000)
    a = ap.parse_args()
    from engine.config import settings
    u = urlsplit(settings().database_url)
    bench = u.path.lstrip("/") + "_bench"
    with psycopg.connect(settings().database_url, autocommit=True) as con:
        con.execute(f'DROP DATABASE IF EXISTS "{bench}"')
        con.execute(f'CREATE DATABASE "{bench}"')
    os.environ["DATABASE_URL"] = urlunsplit(u._replace(path="/" + bench))
    settings.cache_clear()

    docs, qs = corpus(a.data, a.wer)
    held_out = random.Random(0).sample([q for q in qs if q[0] % 3], a.questions)
    print(f"{len(held_out)} held-out questions, transcripts with {a.wer or 23}% word errors")
    print("version 1            ", score(version_1(docs, held_out, a.minilm), held_out), flush=True)
    load(docs)
    for rr in (False, True):
        got, ms = asyncio.run(version_2(docs, held_out, rr))
        print(f"version 2, rerank={rr!s:5}", score(got, held_out),
              f"p50 {np.median(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms", flush=True)


if __name__ == "__main__":
    main()
