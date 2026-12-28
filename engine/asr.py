"""Speech detection (Silero VAD) and transcription (NVIDIA Parakeet) with a start time for every word."""
from __future__ import annotations

import os
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import sherpa_onnx

from .audio import SR
from .config import settings
from .models import fetch

MAX_SEGMENT_S = 24.0     # longest stretch decoded in one go
JOIN_GAP_S = 2.0         # speech closer together than this is decoded together, for context
PAD_S = 0.4              # kept on both sides of speech; tight cuts cost whole words (bench/asr.py)


@dataclass(slots=True)
class Word:
    text: str
    start: float
    end: float


def speech_segments(audio: np.ndarray) -> Iterator[tuple[float, float]]:
    """Stretches of speech as (start, end) seconds, found on the fly so decoding can start straight away.

    Silence and music are never sent to the recogniser.
    """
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


class Recogniser:
    def __init__(self) -> None:
        d = fetch(settings().asr_model)
        cores = settings().threads or os.cpu_count() or 1
        self._workers = min(cores, 8)             # segments in parallel beat one segment on many threads
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer", num_threads=max(1, cores // self._workers))

    def words(self, audio: np.ndarray, offset: float = 0.0) -> list[Word]:
        s = self._rec.create_stream()
        s.accept_waveform(SR, audio)
        self._rec.decode_stream(s)
        end = offset + len(audio) / SR
        out: list[Word] = []
        for tok, t in zip(s.result.tokens, s.result.timestamps, strict=False):
            t = offset + float(t)
            if tok.startswith((" ", "\u2581")) or not out:       # a leading space marks a new word
                if out:
                    out[-1].end = max(out[-1].start, min(t, out[-1].start + 1.5))
                out.append(Word(tok.lstrip(" \u2581"), t, end))
            else:
                out[-1].text += tok
        if out:
            out[-1].end = min(end, out[-1].start + 1.5)
        return [w for w in out if w.text]

    def transcribe(self, audio: np.ndarray,
                   segments: Iterable[tuple[float, float]]) -> Iterator[tuple[float, list[Word]]]:
        """Yield (segment end, words) in order, as soon as each is ready, while later segments decode in parallel."""
        with ThreadPoolExecutor(self._workers) as pool:
            pending: deque = deque()
            try:
                for s, e in segments:
                    pending.append((e, pool.submit(self.words, audio[int(s * SR): int(e * SR)], s)))
                    while pending and (pending[0][1].done() or len(pending) > self._workers):
                        end, job = pending.popleft()
                        yield end, job.result()
                while pending:
                    end, job = pending.popleft()
                    yield end, job.result()
            finally:
                for _, job in pending:
                    job.cancel()


@lru_cache(maxsize=1)
def recogniser() -> Recogniser:
    return Recogniser()
