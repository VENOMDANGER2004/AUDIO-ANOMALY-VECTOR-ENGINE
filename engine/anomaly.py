"""Find moments that do not belong in a recording, with a false-alarm rate you can choose.

1. Each recording is its own reference. A moment scores high only for what is *present there and absent
   everywhere else* in the same recording. The usual "distance to neighbours" score also fires on harmless
   gaps and pauses; this one does not (bench/anomaly.py compares the two).
2. Scores become p-values by comparing them with a bank of scores from normal recordings (conformal
   prediction), with a generalised Pareto tail for scores beyond the bank.
3. All p-values go through Benjamini-Hochberg together, so `fdr=0.1` means about one flagged moment in ten
   is expected to be a false alarm. No hand-tuned thresholds.

Three channels: `sound` (unexpected sound events), `signal` (dropouts, clipping, level jumps, muffled or narrow-band audio)
and `topic` (passages that have nothing to do with the rest of the recording).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .audio import FEATURES, HOP_S, WIN_S, signal_features
from .chunking import Chunk
from .config import settings
from .sound import labels

K = 5                    # something heard in five other places is part of the recording, not an anomaly
GUARD = 3                # windows on either side that may contain the same event
MIN_WINDOWS = 45         # with less context than this there is no "normal" to compare with
MIN_CHUNKS = 12
POWER = 0.35             # compresses probabilities, so a faint siren under speech still counts

# Smallest spread treated as real for each signal feature; stops very steady recordings from over-reacting.
_FLOOR = np.array([3, 3, 3, 0.2, 0.01], np.float32)
# Only the directions that mean a fault. Hissy consonants make speech "brighter" all the time, so that is not listed.
_FAULTS = {("loudness", 1): "sudden loud passage", ("quietest_moment", 1): "background noise jump",
           ("quietest_moment", -1): "audio dropout", ("high_band", -1): "muffled audio",
           ("noisiness", -1): "narrow-band audio", ("clipping", 1): "clipping, distortion"}


@dataclass(slots=True)
class Anomaly:
    start: float
    end: float
    channel: str
    label: str
    p_value: float
    q_value: float
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------- scores
def beyond_elsewhere(x: np.ndarray, k: int = K, guard: int = GUARD) -> np.ndarray:
    """How far each value rises above the k-th largest value of its column outside its own neighbourhood."""
    n, cols = x.shape
    order = np.argsort(-x, axis=0, kind="stable")[: k + 2 * guard + 1]             # enough even if all neighbours rank high
    ref = np.empty_like(x)
    c = np.arange(cols)
    for i in range(n):
        far = np.abs(order - i) > guard
        ref[i] = x[order[(far.cumsum(0) >= k).argmax(0), c], c]
    return np.maximum(0.0, x - ref)


def _echo(s: np.ndarray, edge: float) -> np.ndarray:
    """Add half of the stronger neighbour: windows and passages overlap, so real events show up twice."""
    return s + 0.5 * np.maximum(np.r_[edge, s[:-1]], np.r_[s[1:], edge])


def sound_excess(probs: np.ndarray) -> np.ndarray:
    return beyond_elsewhere(np.power(np.clip(probs, 0, 1), POWER))


def sound_score(excess: np.ndarray) -> np.ndarray:
    return _echo(np.sqrt((excess ** 2).sum(1)), 0.0)


def signal_excess(features: np.ndarray) -> np.ndarray:
    """One column per entry of _FAULTS, in robust standard deviations."""
    med = np.median(features, axis=0)
    z = (features - med) / np.maximum(1.4826 * np.median(np.abs(features - med), axis=0), _FLOOR)
    return beyond_elsewhere(np.stack([sign * z[:, FEATURES.index(name)] for name, sign in _FAULTS], 1))


def signal_score(excess: np.ndarray) -> np.ndarray:
    return np.sqrt((excess ** 2).sum(1))


def topic_score(vecs: np.ndarray, k: int = 8, guard: int = 2) -> np.ndarray:
    """1 - similarity to the most related passages elsewhere, relative to what is usual in this recording."""
    sim = vecs @ vecs.T
    i = np.arange(len(vecs))
    sim[np.abs(i[:, None] - i[None]) <= guard] = -1.0
    k = max(1, min(k, len(vecs) - 2 * guard - 1))
    d = 1.0 - np.sort(sim, axis=1)[:, -k:].mean(1)
    d -= np.median(d)
    spread = max(1.4826 * float(np.median(np.abs(d))), 1e-3)
    return _echo(d / spread ** 0.25, -1.0)            # recordings that wander a lot by nature get a little more room


# ---------------------------------------------------------------- calibration
@dataclass(frozen=True)
class Bank:
    """Scores seen in normal audio, plus a tail fit so that very large scores get very small p-values."""
    scores: np.ndarray
    cut: float
    share: float
    shape: float
    scale: float

    @classmethod
    def fit(cls, scores: np.ndarray, tail: float = 0.02) -> Bank:
        s = np.sort(np.asarray(scores, np.float32))
        cut = float(np.quantile(s, 1 - tail))
        e = np.sort(s[s > cut] - cut).astype(np.float64)
        if len(e) < 20:
            raise ValueError("not enough normal audio to calibrate; use at least one hour")
        # Probability-weighted moments. The shape is kept >= 0.05: when in doubt, a heavier tail = fewer alarms.
        w = (len(e) - np.arange(1, len(e) + 1)) / (len(e) - 1)
        b0, b1 = e.mean(), (w * e).mean()
        shape = float(max(0.05, 2 - b0 / (b0 - 2 * b1)))
        return cls(s, cut, len(e) / len(s), shape, float(b0 * (1 - shape)))

    def p_values(self, x: np.ndarray) -> np.ndarray:
        n = len(self.scores)
        rank = (1 + n - np.searchsorted(self.scores, x, "left")) / (n + 1)
        tail = self.share * (1 + self.shape * np.maximum(0, x - self.cut) / self.scale) ** (-1 / self.shape)
        return np.where(x > self.cut, np.maximum(tail, 1e-12), rank)


def save_banks(path, banks: dict[str, Bank]) -> None:
    np.savez_compressed(path, **{k: b.scores for k, b in banks.items()},
                        **{f"{k}_tail": np.array([b.cut, b.share, b.shape, b.scale]) for k, b in banks.items()})


@lru_cache(maxsize=4)
def load_banks(path) -> dict[str, Bank]:
    with np.load(path, allow_pickle=False) as z:
        return {k: Bank(z[k], *map(float, z[f"{k}_tail"])) for k in ("sound", "signal", "topic") if k in z}


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    m, o = len(p), np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    q = np.empty(m)
    q[o] = np.minimum(adj, 1.0)
    return q


# ---------------------------------------------------------------- detection
def _runs(idx: np.ndarray, gap: int = 1) -> list[np.ndarray]:
    return np.split(idx, np.flatnonzero(np.diff(idx) > gap) + 1) if len(idx) else []


def detect(audio: np.ndarray, probs: np.ndarray, chunks: list[Chunk], vecs: np.ndarray | None, *,
           fdr: float, banks: dict[str, Bank] | None = None) -> list[Anomaly]:
    banks = banks or load_banks(settings().calibration_file)
    n, p, xs, xg = len(probs), {}, None, None
    if n >= MIN_WINDOWS:
        xs, xg = sound_excess(probs), signal_excess(signal_features(audio)[:n])
        p["sound"] = banks["sound"].p_values(sound_score(xs))
        p["signal"] = banks["signal"].p_values(signal_score(xg))
    if vecs is not None and len(vecs) >= MIN_CHUNKS and "topic" in banks:
        p["topic"] = banks["topic"].p_values(topic_score(vecs))
    if not p:
        return []
    q = dict(zip(p, np.split(benjamini_hochberg(np.concatenate(list(p.values()))),
                             np.cumsum([len(v) for v in p.values()])[:-1]), strict=True))

    found: list[Anomaly] = []
    for ch in p:
        for run in _runs(np.flatnonzero(q[ch] <= fdr)):
            i = run[p[ch][run].argmin()]
            pv, qv = float(p[ch][i]), float(q[ch][i])
            if ch == "topic":
                found.append(Anomaly(chunks[run[0]].start, chunks[run[-1]].end, ch, "off-topic passage", pv, qv,
                                     {"text": chunks[i].text[:200]}))
                continue
            if ch == "sound":
                top = [t for t in np.argsort(-xs[i])[:3] if xs[i][t] > 0]
                names = [labels()[t] for t in top]
                label, info = names[0], {"sounds": [{"label": m, "probability": round(float(probs[i][t]), 3)}
                                                    for m, t in zip(names, top, strict=True)]}
            else:
                j = int(xg[i].argmax())
                label = list(_FAULTS.values())[j]
                info = {"deviation": round(float(xg[i][j]), 1)}
            found.append(Anomaly(float(run[0] * HOP_S), float(run[-1] * HOP_S + WIN_S), ch, label, pv, qv, info))
    return _merge(found)


def _merge(found: list[Anomaly]) -> list[Anomaly]:
    """One event picked up by both audio channels is reported once, under the more certain one."""
    out: list[Anomaly] = []
    for a in sorted(found, key=lambda a: a.p_value):
        twin = next((b for b in out if a.channel != "topic" != b.channel and a.start < b.end and a.end > b.start), None)
        if twin:
            twin.details.setdefault("also", []).append(a.label)
        else:
            out.append(a)
    return sorted(out, key=lambda a: a.start)
