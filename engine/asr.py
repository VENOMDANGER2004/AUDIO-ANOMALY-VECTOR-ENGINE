"""Speech detection, language identification, and transcription with a start time for every word.

Each language goes to the model that did best on it in tests (see the README): English to Parakeet, 24 other
European languages to Parakeet v3, Hindi to Nemotron 3.5, the rest to Whisper turbo.
Models are downloaded the first time their language appears.
"""
from __future__ import annotations

import os
from collections import Counter, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import numpy as np
import sherpa_onnx

from .audio import SR
from .config import settings
from .lang import NAMES, unspaced
from .models import fetch

MAX_SEGMENT_S = 24.0     # longest stretch decoded in one go
JOIN_GAP_S = 2.0         # speech closer together than this is decoded together, for context
HARD_LIMIT_S = 28.0      # Whisper ignores everything after 30 seconds
PAD_S = 0.4              # kept on both sides of speech; tight cuts cost whole words (bench/asr.py)


@dataclass(slots=True)
class Word:
    text: str
    start: float
    end: float
    glue: bool = False       # written directly after the previous word (Chinese, Japanese, Thai ...)


def speech_segments(audio: np.ndarray) -> Iterator[tuple[float, float]]:
    """Stretches of speech as (start, end) seconds, found on the fly so decoding can start straight away.

    Silence and music are never sent to the recogniser. No stretch is longer than HARD_LIMIT_S.
    """
    for start, end in _speech(audio):
        while end - start > HARD_LIMIT_S:             # someone talks without a pause: cut where it is quietest
            a = int((start + HARD_LIMIT_S / 2) * SR)
            step = SR // 10
            part = audio[a: int((start + HARD_LIMIT_S) * SR)]
            power = np.square(part[: len(part) // step * step]).reshape(-1, step).mean(1)
            cut = (a + (int(power.argmin()) + 0.5) * step) / SR
            yield start, cut
            start = cut
        yield start, end


def _speech(audio: np.ndarray) -> Iterator[tuple[float, float]]:
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(fetch("vad") / "silero_vad_v5.onnx")
    cfg.silero_vad.threshold = 0.25
    cfg.silero_vad.min_silence_duration = 0.5
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.max_speech_duration = MAX_SEGMENT_S - 4
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)

    def raw() -> Iterator[tuple[float, float]]:
        step = cfg.silero_vad.window_size
        for a in range(0, len(audio), step):
            vad.accept_waveform(audio[a: a + step])
            while not vad.empty():
                s = vad.front.start / SR
                yield s, s + len(vad.front.samples) / SR
                vad.pop()
        vad.flush()
        while not vad.empty():
            s = vad.front.start / SR
            yield s, s + len(vad.front.samples) / SR
            vad.pop()

    start = end = None                            # the segment being grown
    lead = 0.0                                    # where its left padding may begin
    for s, e in raw():
        if start is not None and s - end < JOIN_GAP_S and e - start <= MAX_SEGMENT_S:
            end = e
            continue
        if start is not None:
            middle = (end + s) / 2                # split a short gap in half, so no word is heard twice
            yield max(lead, start - PAD_S), min(middle, end + PAD_S)
            lead = middle
        start, end = s, e
    if start is not None:
        yield max(lead, start - PAD_S), min(len(audio) / SR, end + PAD_S)


EUROPEAN = {"bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru",
            "sk", "sl", "sv", "uk"}


def model_for(lang: str) -> str:
    return "parakeet-en" if lang == "en" else "parakeet-eu" if lang in EUROPEAN else "nemotron" if lang == "hi" else "whisper"


@lru_cache(maxsize=1)
def _identifier() -> sherpa_onnx.SpokenLanguageIdentification:
    d = fetch("language")
    return sherpa_onnx.SpokenLanguageIdentification(sherpa_onnx.SpokenLanguageIdentificationConfig(
        whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
            encoder=str(d / "tiny-encoder.int8.onnx"), decoder=str(d / "tiny-decoder.int8.onnx")),
        num_threads=min(4, _cores())))


def identify(audio: np.ndarray, segments: list[tuple[float, float]]) -> str:
    """The language most of the given speech is in. One odd segment cannot outvote the others."""
    votes: Counter = Counter()
    for s, e in segments:
        st = _identifier().create_stream()
        st.accept_waveform(SR, audio[int(s * SR): int(min(e, s + 20) * SR)])
        votes[_identifier().compute(st)] += min(e, s + 20) - s
    known = [(n, lang) for lang, n in votes.items() if lang in NAMES]
    return max(known)[1] if known else "en"


def _cores() -> int:
    return settings().threads or os.cpu_count() or 1


def _to_words(tokens: Iterable[str], times: Iterable[float], offset: float, end: float) -> list[Word]:
    out: list[Word] = []
    for tok, t in zip(tokens, times, strict=False):
        if tok.startswith("<") and tok.endswith(">"):            # language tags
            continue
        t = offset + float(t)
        spaced, text = tok.startswith((" ", "\u2581")), tok.strip(" \u2581")
        if not text:
            if spaced and out:                                   # a lone space: the next token starts a new word
                out.append(Word("", t, end))
            continue
        if out and not out[-1].text:
            out[-1].text, out[-1].start = text, t
            continue
        if not out or spaced or unspaced(text[0]):
            if out:
                out[-1].end = max(out[-1].start, min(t, out[-1].start + 1.5))
            out.append(Word(text, t, end, glue=bool(out) and not spaced and unspaced(text[0])))
        else:
            out[-1].text += text
    if out:
        out[-1].end = min(end, out[-1].start + 1.5)
    return [w for w in out if w.text]


def _spread(text: str, start: float, end: float) -> list[Word]:
    """Whisper gives times per sentence only: share them out by length, which is close enough to jump to."""
    pieces: list[tuple[str, bool]] = []
    for i, w in enumerate(text.split()):
        run = ""
        for ch in w:
            if unspaced(ch):
                if run:
                    pieces.append((run, bool(pieces)))
                    run = ""
                pieces.append((ch, bool(pieces)))
            else:
                run += ch
        if run:
            glued = bool(pieces) and any(unspaced(c) for c in w) and len(run) < len(w)
            pieces.append((run, glued or (i > 0 and bool(pieces) and unspaced(pieces[-1][0][-1]))))
    total, at, out = sum(len(p) for p, _ in pieces) or 1, 0, []
    for p, glue in pieces:
        a = start + (end - start) * at / total
        at += len(p)
        out.append(Word(p, a, start + (end - start) * at / total, glue))
    return out


class Recogniser:
    def __init__(self, model: str) -> None:
        d, self.model = fetch(model), model
        # Segments in parallel beat one segment on many threads. Whisper needs about 0.9 GB for each, so two at most.
        self._workers = min(_cores(), 2 if model == "whisper" else 8)
        threads = max(1, _cores() // self._workers)
        if model == "whisper":
            self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(d / "turbo-encoder.int8.onnx"), decoder=str(d / "turbo-decoder.int8.onnx"),
                tokens=str(d / "turbo-tokens.txt"), language="", num_threads=threads, enable_segment_timestamps=True)
            return
        files = {"encoder": str(d / "encoder.int8.onnx"), "decoder": str(d / "decoder.int8.onnx"),
                 "joiner": str(d / "joiner.int8.onnx"), "tokens": str(d / "tokens.txt"), "num_threads": threads}
        self._rec = (sherpa_onnx.OnlineRecognizer.from_transducer(**files) if model == "nemotron" else
                     sherpa_onnx.OfflineRecognizer.from_transducer(model_type="nemo_transducer", **files))

    def words(self, audio: np.ndarray, offset: float = 0.0, lang: str = "en") -> list[Word]:
        end = offset + len(audio) / SR
        s = self._rec.create_stream()
        if self.model == "nemotron":
            s.set_option("language", lang)
            s.accept_waveform(SR, audio)
            s.accept_waveform(SR, np.zeros(int(1.5 * SR), np.float32))       # lets it finish the last word
            s.input_finished()
            while self._rec.is_ready(s):
                self._rec.decode_stream(s)
            return _to_words(self._rec.tokens(s), self._rec.timestamps(s), offset, end)
        if self.model == "whisper":
            s.set_option("language", lang)
            s.set_option("max_tokens_per_second", "25")                      # the default cuts non-Latin scripts short
            s.set_option("max_context_tokens", "440")
            s.accept_waveform(SR, audio)
            self._rec.decode_stream(s)
            r = s.result
            if not r.segment_texts:
                return _spread(r.text, offset, end)
            return [w for t, a, d in zip(r.segment_texts, r.segment_timestamps, r.segment_durations, strict=True)
                    for w in _spread(t, offset + a, min(end, offset + a + d))]
        s.accept_waveform(SR, audio)
        self._rec.decode_stream(s)
        return _to_words(s.result.tokens, s.result.timestamps, offset, end)

    def transcribe(self, audio: np.ndarray, segments: Iterable[tuple[float, float]],
                   lang: str = "en") -> Iterator[tuple[float, list[Word]]]:
        """Yield (segment end, words) in order, as soon as each is ready, while later segments decode in parallel."""
        with ThreadPoolExecutor(self._workers) as pool:
            pending: deque = deque()
            try:
                for s, e in segments:
                    pending.append((e, pool.submit(self.words, audio[int(s * SR): int(e * SR)], s, lang)))
                    while pending and (pending[0][1].done() or len(pending) > self._workers):
                        end, job = pending.popleft()
                        yield end, job.result()
                while pending:
                    end, job = pending.popleft()
                    yield end, job.result()
            finally:
                for _, job in pending:
                    job.cancel()


_loaded: Recogniser | None = None
_loading = Lock()


def recogniser(lang: str = "en") -> Recogniser:
    """The recogniser for a language. One is kept in memory at a time: each takes 1 to 3.5 GB while it works."""
    global _loaded
    with _loading:
        if _loaded is None or _loaded.model != model_for(lang):
            _loaded = None                                                   # free the old one before loading the next
            _loaded = Recogniser(model_for(lang))
        return _loaded
