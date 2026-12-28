"""Teach the detector what normal sounds like for *your* recordings.

    python -m engine.calibrate normal1.mp3 normal2.wav ... --out my_calibration.npz
    CALIBRATION_FILE=my_calibration.npz celery -A worker.celery_app worker

Use at least an hour of typical recordings without incidents. The file that ships with the project was built from
read speech over office, street and machine noise; music, laughter or fast cuts deserve their own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .anomaly import (
    MIN_CHUNKS,
    MIN_WINDOWS,
    Bank,
    load_banks,
    save_banks,
    signal_excess,
    signal_score,
    sound_excess,
    sound_score,
    topic_score,
)
from .asr import identify, recogniser, speech_segments
from .audio import decode, signal_features
from .chunking import Chunker
from .config import settings
from .embed import embedder
from .sound import tagger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-topic", action="store_true", help="keep the shipped topic calibration (much faster)")
    args = ap.parse_args()

    scores: dict[str, list[np.ndarray]] = {"sound": [], "signal": [], "topic": []}
    for f in args.files:
        audio = decode(f)
        probs = tagger().probabilities(audio)
        if len(probs) < MIN_WINDOWS:
            print(f"{f}: too short, skipped")
            continue
        scores["sound"].append(sound_score(sound_excess(probs)))
        scores["signal"].append(signal_score(signal_excess(signal_features(audio))))
        if not args.skip_topic:
            c = Chunker()
            segments = list(speech_segments(audio))
            lang = identify(audio, segments[:4])
            chunks = [x for _, ws in recogniser(lang).transcribe(audio, segments, lang) for x in c.feed(ws)]
            chunks += c.flush()
            if len(chunks) >= MIN_CHUNKS:
                scores["topic"].append(topic_score(embedder().encode([x.text for x in chunks])))
        print(f"{f}: ok")

    banks = dict(load_banks(settings().calibration_file))
    for name, parts in scores.items():
        if parts:
            try:
                banks[name] = Bank.fit(np.concatenate(parts))
            except ValueError as e:
                print(f"{name}: {e}; kept the current calibration")
    save_banks(args.out, banks)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
