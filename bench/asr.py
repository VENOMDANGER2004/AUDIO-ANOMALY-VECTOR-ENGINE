"""Word error rate on real voices: Whisper base (version 1) against Parakeet (this engine).

290 clips, five from each of 58 speakers with many accents (VCTK via MS-SNSD, transcripts from the VITS file lists),
clean and with real background noise. Both models may have seen VCTK in training, so treat the clean score as a
sanity check and look at the published leaderboard for a neutral comparison.

Usage: python -m bench.asr <data folder> <whisper-base folder>        (see bench/latency.py for the second one)
"""
from __future__ import annotations

import os
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np

from engine.asr import recogniser
from engine.audio import SR, decode

_SWAP = {"won't": "will not", "can't": "can not", "cannot": "can not", "n't": " not", "'re": " are", "'ll": " will",
         "'ve": " have", "'m": " am"}
_WORD = {"mr": "mister", "mrs": "missus", "dr": "doctor", "okay": "ok", "colour": "color", "favour": "favor",
         "favourite": "favorite", "programme": "program", "centre": "center", "realise": "realize", "labour": "labor",
         "defence": "defense", "theatre": "theater", "honour": "honor", "neighbour": "neighbor", "behaviour": "behavior",
         "grey": "gray", "towards": "toward", "organisation": "organization", "travelling": "traveling",
         **{str(i): w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}}


def normal(t: str) -> str:
    t = "".join(c for c in unicodedata.normalize("NFKD", t.lower().replace("\u2019", "'")) if not unicodedata.combining(c))
    for a, b in _SWAP.items():
        t = t.replace(a, b)
    return " ".join(_WORD.get(w, w) for w in re.sub(r"[^a-z0-9 ]", " ", t.replace("'s", " s").replace("'", "")).split())


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    import sherpa_onnx
    data, w = map(Path, sys.argv[1:])
    text = {}
    for f in (data / "vits/filelists").glob("vctk_audio_sid_text_*_filelist.txt"):
        for line in f.read_text(encoding="utf-8").splitlines():
            p, _, t = line.split("|")[:3]
            text[Path(p).name] = t
    by = defaultdict(list)
    for f in sorted((data / "MS-SNSD/clean_train").glob("p*.wav")):
        if f.name in text:
            by[f.name[:4]].append(f)
    rng = random.Random(0)
    clips = [f for s in sorted(by) for f in rng.sample(by[s], 5)]
    audio, truth = [decode(f) for f in clips], [normal(text[f.name]) for f in clips]
    noise = [decode(p) for p in sorted((data / "MS-SNSD/noise_test").glob("*.wav"))
             if not re.search("Babble|Neighbor|Airport", p.name)]

    whisper = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(w / "base-encoder.onnx"), decoder=str(w / "base-decoder.onnx"), tokens=str(w / "base-tokens.txt"),
        language="en", num_threads=os.cpu_count())

    def v1(a):
        s = whisper.create_stream()
        s.accept_waveform(SR, a)
        whisper.decode_stream(s)
        return s.result.text
    rec = recogniser()
    systems = {"whisper base (version 1)": v1, "parakeet (this engine)": lambda a: " ".join(x.text for x in rec.words(a))}
    print(f"{len(clips)} clips, {sum(map(len, audio)) / SR / 60:.0f} minutes, {len(by)} speakers")
    for snr in (None, 5, 0):
        mix = np.random.default_rng(1)
        heard = []
        for a in audio:
            if snr is not None:
                n = noise[mix.integers(len(noise))]
                n = np.tile(n, len(a) // len(n) + 2)[mix.integers(len(n)):][: len(a)]
                a = (a + n * np.sqrt((a ** 2).mean() / ((n ** 2).mean() + 1e-12) / 10 ** (snr / 10))).astype(np.float32)
            heard.append(a)
        for name, f in systems.items():
            e = 100 * jiwer.wer(truth, [normal(f(a)) for a in heard])
            print(f"{'clean' if snr is None else f'noise, {snr} dB':12s} {name:26s} WER {e:5.2f}%", flush=True)


if __name__ == "__main__":
    main()
