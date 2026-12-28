"""Fast tests: no models, no services."""
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from engine.anomaly import (
    Anomaly,
    Bank,
    _merge,
    _runs,
    benjamini_hochberg,
    beyond_elsewhere,
    load_banks,
    signal_excess,
)
from engine.answer import build_prompt, cited, clock
from engine.asr import Word
from engine.audio import (
    FEATURES,
    SR,
    AudioError,
    decode,
    signal_features,
    window_starts,
)
from engine.chunking import Chunker
from engine.config import Settings
from engine.search import Hit, link, pinpoint
from engine.sources import youtube_id


# ---------------------------------------------------------------- YouTube links
@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ?t=10",
    "https://m.youtube.com/watch?list=PL123&v=dQw4w9WgXcQ", "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    " https://youtube.com/live/dQw4w9WgXcQ "])
def test_youtube_links(url):
    assert youtube_id(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [
    "", "not a url", "https://evil.com/watch?v=dQw4w9WgXcQ", "http://169.254.169.254/latest/meta-data",
    "file:///etc/passwd", "https://www.youtube.com/playlist?list=PL123", "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
    "https://www.youtube.com/watch?v=../../etc", "https://youtube.com@evil.com/watch?v=dQw4w9WgXcQ"])
def test_other_links_are_refused(url):
    with pytest.raises(ValueError):
        youtube_id(url)


# ---------------------------------------------------------------- passages
def words(text, start=0.0, step=0.4):
    return [Word(w, start + i * step, start + i * step + 0.3) for i, w in enumerate(text.split())]


def test_passages_keep_every_word_in_order_and_their_times():
    text = " ".join(f"Sentence number {i} says something about topic {i}." for i in range(60))
    c = Chunker(target=200)
    ws = words(text)
    out = [x for i in range(0, len(ws), 7) for x in c.feed(ws[i:i + 7])] + c.flush()
    assert [x.seq for x in out] == list(range(len(out)))
    assert all(x.text.endswith(".") and len(x.text) <= 200 for x in out)
    for i in range(60):
        assert any(f"Sentence number {i} says something about topic {i}." in x.text for x in out)
    for x in out:
        assert x.start <= x.end
        for offset, sec in x.marks:
            assert x.text[offset:].startswith("Sentence number")
            assert x.start - 0.01 <= sec <= x.end + 0.01


def test_passages_overlap_by_one_sentence():
    c = Chunker(target=60)
    out = c.feed(words("One two three four five six. Seven eight nine ten. Eleven twelve thirteen fourteen.")) + c.flush()
    assert out[0].text.endswith("Seven eight nine ten.") and out[1].text.startswith("Seven eight nine ten.")


def test_text_without_punctuation_is_still_split():
    c = Chunker(target=100)
    out = c.feed(words("word " * 200)) + c.flush()
    assert len(out) > 5 and sum(x.text.count("word") for x in out) == 200


def test_silence_gives_nothing():
    assert Chunker().feed([]) == [] and Chunker().flush() == []


def test_pinpoint_finds_the_right_sentence():
    text = "We open the show. The engine burns methane. Goodbye everyone."
    h = Hit(1, "v", "t", "https://www.youtube.com/watch?v=x", 10.0, 30.0, text, 0.5)
    pinpoint(h, "what does the engine burn?", [[0, 10.0], [18, 15.5], [44, 25.0]])
    assert h.moment == 15.5 and h.quote == "The engine burns methane."
    assert h.public()["link"] == "https://www.youtube.com/watch?v=x&t=15s"
    pinpoint(h, "zebra", [[0, 10.0], [18, 15.5], [44, 25.0]])
    assert h.moment == 10.0


# ---------------------------------------------------------------- answers
def test_prompt_contains_sources_and_overlapping_sounds_only():
    h = Hit(1, "v", "Title", None, 60.0, 90.0, "Some words.", 0.9)
    ev = [{"video_id": "v", "start": 70.0, "end": 72.0, "label": "Glass"},
          {"video_id": "v", "start": 700.0, "end": 702.0, "label": "Siren"},
          {"video_id": "other", "start": 70.0, "end": 72.0, "label": "Dog"}]
    p = build_prompt("What broke?", [h], ev)[1]["content"]
    assert "[1] Title (1:00-1:30)" in p and "SOUND EVENT at 1:10: Glass" in p and "Siren" not in p and "Dog" not in p


def test_overview_prompt_lists_sounds_flags_and_missing_parts():
    h = [Hit(i, "v", "Title", None, i * 60.0, i * 60.0 + 30, f"Part {i}.", 0.5) for i in range(3)]
    ev = [{"video_id": "v", "start": 893.0, "end": 896.0, "label": "Harp"}]
    snd = [{"label": "Applause", "times": [[i * 10.0, i * 10.0 + 4] for i in range(8)], "peak": 0.8}]
    p = build_prompt("What is it about?", h, ev, snd, 9)[1]["content"]
    assert "3 of its 9 passages" in p and "- Applause: 0:00-0:04" in p and "and 2 more" in p and "- 14:53-14:56: Harp" in p
    assert "complete recording" in build_prompt("?", h, [], [], 3)[1]["content"]


def test_clear_sounds_skip_talking_and_join_spans(monkeypatch):
    from engine import soundsearch
    monkeypatch.setattr(soundsearch, "labels", lambda: ["Speech", "Applause", "Dog"])
    p = np.zeros((30, 3), np.float32)
    p[:, 0] = 0.9
    p[[4, 5, 6, 20], 1] = [0.3, 0.8, 0.3, 0.5]
    p[9, 2] = 0.3                                              # too faint to report
    got = soundsearch._clear_sounds(np.arange(30.0), p)
    assert [(x["label"], x["times"]) for x in got] == [("Applause", [[4.0, 8.0], [20.0, 22.0]])]


def test_small_helpers():
    assert cited("Yes [2][1], and [7].", 3) == [1, 2]
    assert clock(3725) == "1:02:05"
    assert link(None, 3) is None


def test_overlapping_sound_windows_become_one_moment():
    from engine.soundsearch import _join
    rows = [{"video_id": v, "title": "", "url": None, "start_s": float(s), "score": x} for v, s, x in
            [("a", 14, .9), ("a", 10, .8), ("a", 12, .7), ("a", 11, .6), ("b", 12, .5), ("a", 13, .4), ("a", 40, .95)]]
    got = _join(rows, 5)
    assert [(m["video_id"], m["start"], m["end"], m["score"]) for m in got] == [
        ("a", 40, 42, .95), ("a", 10, 16, .9), ("b", 12, 14, .5)]


# ---------------------------------------------------------------- anomaly statistics
def test_beyond_elsewhere_ignores_what_happens_often():
    x = np.zeros((100, 2), np.float32)
    x[50, 0] = 1                                   # once
    x[::10, 1] = 1                                 # all the time
    e = beyond_elsewhere(x)
    assert e[50, 0] == 1 and e[:, 1].max() == 0 and np.count_nonzero(e) == 1


def test_beyond_elsewhere_does_not_let_an_event_hide_behind_itself():
    x = np.zeros((60, 1), np.float32)
    x[30:33] = 1                                   # three overlapping windows of one event
    assert (beyond_elsewhere(x)[30:33] == 1).all()


def test_bank_is_calibrated_on_fresh_normal_data():
    rng = np.random.default_rng(0)
    b = Bank.fit(rng.gumbel(size=8000))
    p = b.p_values(rng.gumbel(size=200_000))
    for a in (0.1, 0.01, 0.001):
        assert 0.5 * a < (p <= a).mean() < 1.6 * a
    assert b.p_values(np.array([50.0]))[0] < 1e-6 and np.all(np.diff(b.p_values(np.linspace(-2, 30, 500))) <= 1e-12)


def test_benjamini_hochberg_matches_the_textbook():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(benjamini_hochberg(p), [0.04, 0.16 / 3, 0.16 / 3, 0.5])


def test_shipped_calibration_loads():
    b = load_banks(Settings(_env_file=None).calibration_file)
    assert set(b) == {"sound", "signal", "topic"} and all(len(x.scores) > 3000 for x in b.values())


def test_runs_and_merge():
    assert [r.tolist() for r in _runs(np.array([1, 2, 5, 6, 7, 9]))] == [[1, 2], [5, 6, 7], [9]]
    a = Anomaly(10, 12, "sound", "Glass", 1e-5, 1e-3)
    b = Anomaly(11, 13, "signal", "sharp, bright sound", 1e-3, 5e-2)
    c = Anomaly(5, 40, "topic", "off-topic passage", 1e-4, 1e-2)
    out = _merge([b, a, c])
    assert [x.channel for x in out] == ["topic", "sound"] and out[1].details["also"] == ["sharp, bright sound"]


# ---------------------------------------------------------------- audio
def tone(sec, hz=200.0, amp=0.1):
    t = np.arange(int(sec * SR)) / SR
    return (amp * sum(np.sin(2 * np.pi * hz * k * t) / k for k in (1, 2, 3))).astype(np.float32)


def test_signal_channel_sees_a_dropout():
    rng = np.random.default_rng(1)
    x = tone(90) + rng.normal(0, 0.003, 90 * SR).astype(np.float32)
    x[40 * SR: 42 * SR] = 0
    f = signal_features(x)
    assert len(f) == len(window_starts(len(x)))
    assert f.shape[1] == len(FEATURES)
    e = signal_excess(f).max(1)
    assert 38 <= e.argmax() <= 42 and np.median(e) == 0


@pytest.mark.parametrize("minutes,ok", [(240, True), (0.01, False)])
def test_download_path(tmp_path, monkeypatch, minutes, ok):
    """Runs the real downloader with the real options, against a local web server instead of YouTube."""
    import functools
    import http.server
    import threading

    from engine import sources
    web, got = tmp_path / "web", tmp_path / "got"
    web.mkdir()
    got.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", str(web / "clip.mp3")], check=True)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(sources, "watch_url", lambda _: f"http://127.0.0.1:{server.server_port}/clip.mp3")
    monkeypatch.setattr(sources, "settings", lambda: SimpleNamespace(max_audio_minutes=minutes))
    real = sources.yt_dlp.YoutubeDL.process_video_result          # plain files carry no duration; YouTube videos do
    monkeypatch.setattr(sources.yt_dlp.YoutubeDL, "process_video_result",
                        lambda self, info, download=True: real(self, {**info, "duration": 3}, download))
    try:
        if ok:
            d = sources.download_youtube("dQw4w9WgXcQ", got)
            assert d.title == "clip" and len(decode(d.path)) == pytest.approx(3 * SR, rel=0.05)
        else:
            with pytest.raises(sources.PermanentError, match="limit"):
                sources.download_youtube("dQw4w9WgXcQ", got)
            assert not list(got.iterdir())
    finally:
        server.shutdown()


@pytest.mark.parametrize("message,hopeless", [
    ("[youtube] x: Private video. Sign in if you've been granted access", True),
    ("[youtube] x: Video unavailable. This video has been removed by the uploader", True),
    ("[youtube] x: Sign in to confirm your age", True),
    ("[youtube] x: Unable to download API page: HTTP Error 503: Service Unavailable", False),
    ("Unable to download webpage: timed out", False)])
def test_only_hopeless_downloads_are_not_retried(message, hopeless):
    from engine.sources import _HOPELESS
    assert bool(_HOPELESS.search(message)) is hopeless


@pytest.mark.parametrize("ext", ["wav", "mp3", "m4a", "webm", "ogg", "flac", "mkv", "aac"])
def test_common_formats_decode(tmp_path, ext):
    p = tmp_path / f"-odd name;.{ext}"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", f"file:{p}"], check=True)
    x = decode(p)
    assert x.dtype == np.float32 and len(x) == pytest.approx(2 * SR, rel=0.1) and np.abs(x).max() > 0.05


def test_not_audio_and_playlists_are_refused(tmp_path):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2", str(tmp_path / "a.wav")], check=True)
    for name, text in (("x.mp3", "hello"), ("list.txt", "ffconcat version 1.0\nfile a.wav\n"),
                       ("list.m3u8", "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\na.wav\n#EXT-X-ENDLIST\n")):
        (tmp_path / name).write_text(text)
        with pytest.raises(AudioError):
            decode(tmp_path / name)


def test_old_api_key_name_still_works(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("YOUR_API_KEY", "abc")
    assert Settings(_env_file=None).llm_api_key.get_secret_value() == "abc"
