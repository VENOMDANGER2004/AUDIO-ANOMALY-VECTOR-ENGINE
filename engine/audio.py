"""Decoding, speech segmentation and signal features. Everything is 16 kHz mono float32."""
from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

SR = 16_000
WIN_S = 2.0   # anomaly analysis window
HOP_S = 1.0   # anomaly analysis hop


# Real media containers only. Playlist formats can point ffmpeg at other files, so they are not accepted.
_CONTAINERS = ("mov,mp4,m4a,3gp,matroska,webm,mp3,wav,w64,flac,ogg,aac,asf,avi,mpegts,mpeg,aiff,amr,caf,flv,"
               "ac3,eac3,wv,ape,au")


class AudioError(RuntimeError):
    """The input could not be decoded as audio."""


def decode(path: str | Path) -> np.ndarray:
    """Decode any container ffmpeg understands to 16 kHz mono float32, without a temporary WAV."""
    # "file:" stops ffmpeg from treating a crafted file name as a URL or protocol.
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe",
           "-format_whitelist", _CONTAINERS, "-i", f"file:{path}",
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode or not proc.stdout:
        reason = proc.stderr.decode(errors="replace").strip().splitlines()
        raise AudioError(reason[-1] if reason else "no audio stream found")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def window_starts(n_samples: int) -> np.ndarray:
    """Start times (seconds) of the analysis windows that cover a recording."""
    dur = n_samples / SR
    if dur <= WIN_S:
        return np.zeros(1, dtype=np.float32)
    return np.arange(0.0, dur - WIN_S + 1e-6, HOP_S, dtype=np.float32)


def iter_windows(audio: np.ndarray) -> Iterator[np.ndarray]:
    w = int(WIN_S * SR)
    for s in window_starts(len(audio)):
        x = audio[int(s * SR): int(s * SR) + w]
        yield x if len(x) == w else np.pad(x, (0, w - len(x)))


# ---------------------------------------------------------------- signal features
FEATURES = ("loudness", "quietest_moment", "high_band", "noisiness", "clipping")
_NFFT, _HOP = 512, 160


def signal_features(audio: np.ndarray) -> np.ndarray:
    """One row per analysis window, one column per name in FEATURES."""
    x = audio if len(audio) >= _NFFT else np.pad(audio, (0, _NFFT - len(audio)))
    n = 1 + (len(x) - _NFFT) // _HOP
    hann = np.hanning(_NFFT).astype(np.float32)
    high = np.fft.rfftfreq(_NFFT, 1 / SR) > 4000
    db, hi, flat, clip = (np.empty(n, np.float32) for _ in range(4))
    frames = np.lib.stride_tricks.sliding_window_view(x, _NFFT)[::_HOP]
    for a in range(0, n, 4096):                       # blocks keep memory flat on hour-long files
        f = frames[a: a + 4096]
        b = slice(a, a + len(f))
        db[b] = 10 * np.log10((f * f).mean(1) + 1e-10)
        clip[b] = (np.abs(f) >= 0.985).mean(1)
        spec = np.fft.rfft(f * hann, axis=1)
        p = spec.real ** 2 + spec.imag ** 2 + 1e-10
        hi[b] = 10 * np.log10(p[:, high].sum(1) / p.sum(1))
        flat[b] = np.exp(np.log(p).mean(1)) / p.mean(1)

    per, starts = int(WIN_S * SR / _HOP), window_starts(len(audio))
    out = np.zeros((len(starts), len(FEATURES)), np.float32)
    for i, s in enumerate(starts):
        a = int(s * SR / _HOP)
        w = slice(a, min(a + per, n))
        d = db[w]
        loud = d >= np.percentile(d, 60)
        out[i] = (np.percentile(d, 95), d.min(), np.median(hi[w][loud]), np.median(np.log10(flat[w][loud] + 1e-6)),
                  clip[w].mean())
    return out
