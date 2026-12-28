"""Search in twelve languages, and across languages, in a library that is half English.

For each language, every second article is in that language and the others are in English. Questions are asked in the
language of the passage, and in the other language.

Data: XQuAD (Google DeepMind), 48 articles and 1,190 questions, professionally translated, with answer positions.
Clean written text, so scores are not comparable with bench/retrieval.py. A hit means one of the first k passages
contains the whole answer at its true position.
Usage: python -m bench.languages <folder with xquad/>       Uses its own throw-away database, "<name>_bench".
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import psycopg

LANGS = "en hi ar de el es ro ru th tr vi zh".split()


def load(folder: Path, lang: str):
    docs, qs = [], {}
    for ai, art in enumerate(json.loads((folder / f"xquad/xquad.{lang}.json").read_text(encoding="utf-8"))["data"]):
        text = ""
        for p in art["paragraphs"]:
            off = len(text)
            text += p["context"].rstrip() + " "
            for q in p["qas"]:
                a = q["answers"][0]
                qs[q["id"]] = (ai, q["question"], off + a["answer_start"], off + a["answer_start"] + len(a["text"]))
        docs.append(text)
    return docs, qs


def words(text: str):
    """The text as the recogniser would deliver it, with character offsets standing in for seconds."""
    from engine.asr import Word
    from engine.lang import unspaced
    out, i, gap = [], 0, True
    while i < len(text):
        if text[i].isspace():
            i, gap = i + 1, True
            continue
        j = i + 1
        if not unspaced(text[i]):
            while j < len(text) and not text[j].isspace() and not unspaced(text[j]):
                j += 1
        out.append(Word(text[i:j], i, j, glue=not gap))
        i, gap = j, False
    return out


async def run(qs, rerank=True):
    import engine.search as s
    from engine import db
    s._corpus = (0.0, 0.0, ["simple"])
    pool, pos = await db.pool(), []
    for doc, q, a, b in qs:
        hits, _ = await s.search(pool, q, top_k=5, rerank=rerank)
        pos.append(next((i for i, h in enumerate(hits) if h.video_id == str(doc) and h.start <= a and h.end >= b), 99))
    await pool.close()
    return f"first {100 * np.mean([p < 1 for p in pos]):5.1f}%   top 5 {100 * np.mean([p < 5 for p in pos]):5.1f}%"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    from engine import db
    from engine.chunking import Chunker
    from engine.config import settings
    from engine.pipeline import _begin, _store_chunks
    u = urlsplit(settings().database_url)
    name = u.path.lstrip("/") + "_bench"
    os.environ["DATABASE_URL"] = urlunsplit(u._replace(path="/" + name))
    base = settings().database_url
    settings.cache_clear()
    english_docs, english = load(Path(sys.argv[1]), "en")
    ids = random.Random(0).sample(sorted(english), 400)
    for lang in sys.argv[2:] or LANGS:
        with psycopg.connect(base, autocommit=True) as con:
            con.execute(f'DROP DATABASE IF EXISTS "{name}"')
            con.execute(f'CREATE DATABASE "{name}"')
        db.migrate()
        docs, qs = load(Path(sys.argv[1]), lang)
        with db.connect() as con:
            for d in range(len(docs)):
                text, spoken = (english_docs[d], "en") if d % 2 else (docs[d], lang)
                c = Chunker()
                _begin(con, str(d), None, "", len(text), spoken)
                _store_chunks(con, str(d), c.feed(words(text)) + c.flush(), spoken)
        there, here = [i for i in ids if qs[i][0] % 2 == 0], [i for i in ids if qs[i][0] % 2]
        tests = {f"{lang} question, {lang} passage": [qs[i] for i in there]}
        if lang != "en":
            tests |= {f"en question, {lang} passage": [(qs[i][0], english[i][1], *qs[i][2:]) for i in there],
                      f"{lang} question, en passage": [(english[i][0], qs[i][1], *english[i][2:]) for i in here],
                      "en question, en passage": [english[i] for i in here]}
        for what, asked in tests.items():
            print(f"{what}: {asyncio.run(run(asked))}", flush=True)


if __name__ == "__main__":
    main()
