"""End-to-end tests against real PostgreSQL + pgvector and the real models. Skipped unless both are available.

    TEST_DATABASE_URL=postgresql://admin:rootpassword@localhost:5432/anomaly_test MODEL_DIR=models pytest
The database named there is emptied.
"""
import asyncio
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set TEST_DATABASE_URL to run")


@pytest.fixture(scope="module")
def client():
    os.environ["DATABASE_URL"] = URL
    os.environ.pop("LLM_API_KEY", None)
    import psycopg

    from engine.config import settings
    settings.cache_clear()
    with psycopg.connect(URL, autocommit=True) as con:
        con.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    from fastapi.testclient import TestClient

    import main
    with TestClient(main.app) as c:
        yield c


def add(video_id, text, url=None, lang="en"):
    from engine import db
    from engine.asr import Word
    from engine.chunking import Chunker
    from engine.pipeline import _begin, _store_chunks
    c = Chunker(target=60)
    ch = c.feed([Word(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate(text.split())]) + c.flush()
    with db.connect() as con:
        _begin(con, video_id, url, video_id, 100.0, lang)
        _store_chunks(con, video_id, ch, lang)
        con.execute("UPDATE videos SET status = 'ready' WHERE id = %s", (video_id,))


CATS = "Cats sleep sixteen hours a day. A cat purrs when it is content. Kittens open their eyes after ten days."
ROCKETS = "The rocket engine burns liquid oxygen and methane. It throttles down before landing on the ship."


def counts():
    from engine import db
    with db.connect() as con:
        return con.execute("SELECT (SELECT count(*) FROM chunks), (SELECT count(*) FROM postings), "
                           "(SELECT coalesce(sum(df), 0) FROM terms)").fetchone()


def test_search_filter_and_no_duplicates(client):
    assert client.post("/search-video", json={"query": "anything"}).json()["matches"] == []
    add("cats", CATS)
    add("rockets", ROCKETS, "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    r = client.post("/search-video", json={"query": "how long do cats sleep"}).json()["matches"]
    assert r[0]["video_id"] == "cats" and "sixteen" in r[0]["text"]
    r = client.post("/search-video", json={"query": "how long do cats sleep", "video_id": "rockets"}).json()["matches"]
    assert r and {m["video_id"] for m in r} == {"rockets"}
    assert "watch?v=dQw4w9WgXcQ&t=" in r[0]["link"]
    before = counts()
    add("cats", CATS)                                         # version 1 stored everything twice here
    assert counts() == before and before[1] == before[2]


def test_delete_removes_every_trace(client):
    add("gone", "Zebras graze quietly beside the river.")
    assert client.delete("/videos/gone").status_code == 204
    assert client.delete("/videos/gone").status_code == 404
    n = counts()
    assert n[1] == n[2]
    assert all(m["video_id"] != "gone" for m in client.post("/search-video", json={"query": "zebras"}).json()["matches"])


@pytest.mark.parametrize("body,code", [({"query": " "}, 422), ({"query": "x", "top_k": -1}, 422),
                                       ({"query": "x", "video_id": "missing"}, 404),
                                       ({"query": "'); DROP TABLE chunks;--"}, 200)])
def test_bad_input(client, body, code):
    assert client.post("/search-video", json=body).status_code == code


def test_website_is_served_and_hides_no_api_route(client):
    page = client.get("/")
    assert page.status_code == 200 and "<title>Audio anomaly engine</title>" in page.text
    for path in ("/app.js", "/scene.js", "/data.js", "/style.css", "/phone/app.js", "/phone/scene.js",
                 "/phone/style.css", "/audio/hi.mp3", "/docs", "/videos", "/health"):
        assert client.get(path).status_code == 200, path
    assert client.get("/../main.py").status_code == 404 and client.get("/%2e%2e/.env").status_code == 404


def test_queue_down_fails_fast_and_leaves_no_files(client, monkeypatch, tmp_path):
    import main
    from engine import queue
    monkeypatch.setattr(queue, "_redis", queue.connect("redis://127.0.0.1:1/0"))
    monkeypatch.setattr(main, "settings", lambda: SimpleNamespace(data_dir=tmp_path, max_upload_mb=1))
    t = time.perf_counter()
    assert client.post("/process-youtube", json={"url": "https://youtu.be/dQw4w9WgXcQ"}).status_code == 503
    assert client.post("/process-file", files={"file": ("a.mp3", b"abc")}).status_code == 503
    assert time.perf_counter() - t < 2 and not list(tmp_path.iterdir())
    assert client.post("/process-file", files={"file": ("a.mp3", b"x" * (2 << 20))}).status_code == 413


def test_answers_without_a_key_fall_back_to_passages(client):
    r = client.post("/ask-video", json={"query": "what does the rocket burn?"}).json()
    assert r["answer"] is None and "methane" in r["sources"][0]["text"]


def test_slow_model_does_not_block_other_requests(client):
    import httpx

    import main

    async def go():
        class Slow:
            ready = True

            async def stream(self, *_):
                await asyncio.sleep(1.0)
                yield "Methane [1]."
        app = main.app
        real, app.state.answerer = app.state.answerer, Slow()
        from engine import db
        pool, app.state.db = app.state.db, await db.pool()
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
                ask = asyncio.create_task(c.post("/ask-video", json={"query": "rocket fuel", "rerank": False}))
                await asyncio.sleep(0.3)
                t = time.perf_counter()
                assert (await c.get("/health")).status_code == 200
                waited = time.perf_counter() - t
                r = (await ask).json()
        finally:
            await app.state.db.close()
            app.state.answerer, app.state.db = real, pool
        return waited, r
    waited, r = asyncio.run(go())
    assert waited < 0.3 and r["answer"] == "Methane [1]." and r["cited"] == [1]


def test_whole_recording_questions_get_the_start_the_end_and_everything_between(client):
    import main
    text = " ".join(f"Part {i} talks about subject number {i} at length." for i in range(900))
    add("long", "Welcome to the opening. " + text + " Thank you and goodnight.")
    seen = {}

    class Spy:
        ready = True

        async def stream(self, question, hits, events, sounds, total):
            seen.update(hits=hits, total=total)
            yield f"It ends with thanks [{len(hits)}]."
    real, main.app.state.answerer = main.app.state.answerer, Spy()
    try:
        r = client.post("/ask-video", json={"query": "How does it end?", "video_id": "long"}).json()
        assert r["mode"] == "whole recording" and "goodnight" in r["sources"][0]["text"] and r["sources_used"] == 1
        times = [h.start for h in seen["hits"]]
        assert times == sorted(times) and "opening" in seen["hits"][0].text and seen["total"] > len(times) > 50
        assert sum(len(h.text) for h in seen["hits"]) < 20_000
        assert max(b - a for a, b in zip(times, times[1:], strict=False)) < 3 * (times[-1] / len(times))
        r = client.post("/ask-video", json={"query": "What does the rocket engine burn?", "video_id": "rockets"}).json()
        assert r["mode"] == "passages"
    finally:
        main.app.state.answerer = real


HINDI = "लेडी गागा ने राष्ट्रगान गाया। दर्शकों ने खूब तालियां बजाईं। फिर खेल शुरू हुआ और मौसम साफ था।"


def test_questions_cross_languages(client):
    import engine.search
    add("hindi", HINDI, lang="hi")
    engine.search._corpus = (0.0, 0.0, ["simple"])               # it is normally refreshed every 30 seconds
    for q in ("Who sang the national anthem?", "राष्ट्रगान किसने गाया?", "¿Quién cantó el himno nacional?"):
        top = client.post("/search-video", json={"query": q}).json()["matches"][0]
        assert top["video_id"] == "hindi" and "राष्ट्रगान" in top["quote"] + top["text"]
    top = client.post("/search-video", json={"query": "रॉकेट का इंजन कौन सा ईंधन जलाता है?"}).json()["matches"][0]
    assert top["video_id"] == "rockets"
    top = client.post("/search-video", json={"query": "How was the weather?", "video_id": "hindi"}).json()["matches"][0]
    assert "मौसम" in top["quote"] and top["moment"] > 3                                 # the sentence, not just the passage
    assert {v["id"]: v["language"] for v in client.get("/videos").json()["videos"]}["hindi"] == "hi"


def test_new_embedding_model_refreshes_stored_vectors(client):
    from engine import db
    from engine.pipeline import refresh_vectors
    q = "SELECT v.id, c.seq, c.embedding::text FROM chunks c JOIN videos v ON v.id = c.video_id ORDER BY 1, 2"
    with db.connect() as con:
        before = con.execute(q).fetchall()
        assert refresh_vectors() == 0
        con.execute("UPDATE chunks SET embedding = array_fill(0.05, ARRAY[384])::vector::halfvec")
        con.execute("UPDATE meta SET value = 'older model' WHERE key = 'embedder'")
    assert refresh_vectors() == len(before) and refresh_vectors() == 0
    top = client.post("/search-video", json={"query": "How long do cats sleep?"}).json()["matches"][0]
    assert top["video_id"] == "cats"


def test_sounds_can_be_described_in_any_language(client):
    import main

    class Translator:
        asked = []

        async def english_sound(self, text):
            self.asked.append(text)
            return {"खांसी": "coughing"}.get(text)
    real, main.app.state.answerer = main.app.state.answerer, Translator()
    try:
        r = client.post("/search-sound", json={"query": "खांसी"}).json()
        assert r["understood_as"] == "coughing" and r["listening_for"][0] == "Cough"
        r = client.post("/search-sound", json={"query": "people laughing"}).json()
        assert "understood_as" not in r and r["listening_for"][0] == "Laughter" and "Humming" not in r["listening_for"]
        assert client.post("/search-sound", json={"query": "लोगों की हंसी"}).json()["listening_for"][0] == "Laughter"
        assert Translator.asked == ["खांसी", "लोगों की हंसी"]
    finally:
        main.app.state.answerer = real


def test_worker_reports_failure_and_never_touches_other_files(client, tmp_path):
    import worker
    from engine.sources import PermanentError
    victim = tmp_path / "keep.txt"
    victim.write_text("x")
    with pytest.raises(PermanentError):
        worker.ingest_task.apply(args=["v", None, "t", str(victim)], throw=True)
    assert victim.exists()


def test_whole_pipeline_on_generated_audio(client, tmp_path):
    """A steady tone with one burst of noise: no speech, one anomaly, and it is searchable state in the database."""
    import wave

    from engine.audio import SR
    from engine.pipeline import ingest
    rng = np.random.default_rng(0)
    t = np.arange(120 * SR) / SR
    x = 0.05 * np.sin(2 * np.pi * 220 * t) + rng.normal(0, 0.002, len(t))
    x[60 * SR: 62 * SR] += rng.normal(0, 0.2, 2 * SR)
    p = tmp_path / "t.wav"
    with wave.open(str(p), "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", ""))
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    out = ingest("tone", p, url=None, title="tone")
    assert out["status"] == "completed" and ingest("tone", p, url=None, title="tone")["note"] == "already indexed"
    found = client.get("/videos/tone/anomalies").json()["anomalies"]
    assert any(a["start"] <= 61 <= a["end"] for a in found), json.dumps(found)
    assert SimpleNamespace(**client.get("/stats").json()).videos >= 1


def test_translation_keeps_lines_apart_and_reports_problems(client):
    import main
    from engine.answer import Answerer
    pair = '["शुभ रात्रि।", "Good night."]'
    replies = iter(["Sure! Here it is", f'```json\n[{pair}, ["समाप्त।", "The end."]]\n```', f"[{pair}]", '["Good night.", "The end."]'])
    seen = []

    async def create(**kw):
        seen.append(kw["messages"][1]["content"])
        assert kw["model"] == "openai/gpt-oss-120b"                                         # the larger model, on Groq
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies)))])
    fake = Answerer()
    fake._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    body = {"lines": ["शुभ रात्रि।", "समाप्त।"]}
    assert client.post("/translate", json=body).status_code == 503                         # no key set
    real, main.app.state.answerer = main.app.state.answerer, fake
    try:
        assert client.post("/translate", json=body).json()["lines"] == ["Good night.", "The end."]
        assert "शुभ रात्रि" in seen[0]                                                         # not escaped: that costs tokens
        assert client.post("/translate", json=body).status_code == 502
        assert client.post("/translate", json={"lines": []}).status_code == 422
        assert client.post("/translate", json={"lines": ["語" * 1400] * 6}).status_code == 413
    finally:
        main.app.state.answerer = real


def test_answers_can_cite_with_the_other_kind_of_brackets():
    from engine.answer import Answerer, cited

    async def reply():
        for x in ("A dog barked ", "【", "2】【1", "】."):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=x))])

    async def create(**kw):
        return reply()

    async def read():
        a = Answerer()
        a._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return "".join([x async for x in a.stream("What barked?", [], [])])
    text = asyncio.run(read())
    assert text == "A dog barked [2][1]."
    assert cited(text, 2) == [1, 2]
