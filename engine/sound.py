"""What each moment sounds like: AudioSet probabilities from CED, used as a searchable fingerprint."""
from __future__ import annotations

import csv
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import sherpa_onnx

from .audio import SR, iter_windows
from .config import settings
from .models import fetch

N_LABELS = 527


@lru_cache(maxsize=1)
def labels() -> list[str]:
    with (fetch("sounds") / "class_labels_indices.csv").open(newline="") as f:
        return [r["display_name"] for r in csv.DictReader(f)]


class Tagger:
    """CED-small, int8. Windows run in parallel, one thread each, which beats one multi-threaded run on CPU."""

    def __init__(self) -> None:
        d = fetch("sounds")
        cfg = sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(ced=str(d / "model.int8.onnx"), num_threads=1),
            labels=str(d / "class_labels_indices.csv"), top_k=N_LABELS)
        self._workers = settings().threads or os.cpu_count() or 1
        self._tag = sherpa_onnx.AudioTagging(cfg)

    def _one(self, window: np.ndarray) -> np.ndarray:
        s = self._tag.create_stream()
        s.accept_waveform(SR, window)
        v = np.zeros(N_LABELS, np.float32)
        for e in self._tag.compute(s):
            v[e.index] = e.prob
        return v

    def probabilities(self, audio: np.ndarray) -> np.ndarray:
        """(windows, 527) matrix of label probabilities, one row per second of audio."""
        with ThreadPoolExecutor(self._workers) as pool:
            return np.stack(list(pool.map(self._one, iter_windows(audio))))


@lru_cache(maxsize=1)
def tagger() -> Tagger:
    return Tagger()


def fingerprint(probs: np.ndarray) -> np.ndarray:
    """Unit vectors for similarity search. The square root keeps quiet background sounds visible."""
    v = np.sqrt(np.clip(probs, 0, 1))
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
