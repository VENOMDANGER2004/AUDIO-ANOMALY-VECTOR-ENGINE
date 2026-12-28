"""Can the detector find planted anomalies in real speech, and does it stay quiet when there are none?

Recordings are built from real material: one speaker from VCTK (via MS-SNSD) over real room, street or machine noise.
Each 5-minute test recording gets four sound events from ESC-50 (at +5, 0 or -5 dB against the speech) and two
signal faults. Speakers, noise files and ESC-50 folds are split: `calib` builds the calibration bank, every design
choice was made on `dev`. `test` has been scored twice: once with a first version of the signal channel (92 of 120
found), once after simplifying that channel on `dev` (98 of 120).

Usage: python -m bench.anomaly <data folder> [cache folder]     (about 25 minutes on 2 cores, first run)
"""
from __future__ import annotations

import csv
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from engine.anomaly import (
    Bank,
    benjamini_hochberg,
    signal_excess,
    signal_score,
    sound_excess,
    sound_score,
)
from engine.audio import SR, decode, signal_features, window_starts
from engine.sound import fingerprint, tagger

EVENTS = set("dog rooster crying_baby sneezing clapping laughing door_wood_knock can_opening glass_breaking siren car_horn "
             "church_bells fireworks chainsaw train clock_alarm door_wood_creaks toilet_flush thunderstorm cat cow crow "
             "hand_saw engine helicopter sheep pig hen".split())
FAULTS = ["dropout", "clipping", "gain_jump", "phone_band", "pitch_shift", "other_speaker"]
BEDS = {
    "calib": "train: AirConditioner_1 AirConditioner_2 AirConditioner_3 CopyMachine_1 CopyMachine_2 Typing_1 Typing_2 Typing_3 "
             "VacuumCleaner_1 VacuumCleaner_2 WasherDryer_1 WasherDryer_2 Cafe_1 Office_1 Traffic_1 Hallway_1 LivingRoom_1 "
             "Babble_1 Babble_2",
    "dev": "train: AirConditioner_5 AirConditioner_6 CopyMachine_4 Typing_5 VacuumCleaner_4 WasherDryer_4 Metro_1 Park_1 "
           "Kitchen_1 Babble_4 Field_1",
    "test": "test: AirConditioner_1 AirConditioner_3 AirConditioner_7 CopyMachine_1 CopyMachine_2 Typing_1 Typing_2 "
            "VacuumCleaner_1 Babble_1 Babble_5 Babble_8 train: Restaurant_1 Square_1 Station_1 Bus_1 Car_1"}
PLAN = [("calib", 24, False), ("dev", 10, True), ("dev", 4, False), ("test", 20, True), ("test", 12, False)]


def rms(x) -> float:
    return float(np.sqrt((x ** 2).mean() + 1e-12))


class Maker:
    def __init__(self, data: Path) -> None:
        self.snsd, self.speakers = data / "MS-SNSD", defaultdict(list)
        for f in sorted((self.snsd / "clean_train").glob("p*.wav")):
            self.speakers[f.name[:4]].append(f)
        names = sorted(self.speakers)
        random.Random(7).shuffle(names)
        self.split = {"calib": names[:22], "dev": names[22:34], "test": names[34:]}
        self.beds = {}
        for k, v in BEDS.items():
            folder, self.beds[k] = "", []
            for w in v.split():
                if w.endswith(":"):
                    folder = f"noise_{w[:-1]}"
                else:
                    self.beds[k].append(self.snsd / folder / f"{w}.wav")
        self.events = {"dev": [], "test": []}
        with (data / "ESC-50/meta/esc50.csv").open() as f:
            for r in csv.DictReader(f):
                if r["category"] in EVENTS:
                    self.events["dev" if r["fold"] in "12" else "test"].append(
                        (data / "ESC-50/audio" / r["filename"], r["category"]))

    def recording(self, split: str, seed: int, planted: bool, minutes: float = 5):
        rng = random.Random(f"{split}{seed}{planted}")
        rng.randrange(1 << 30)
        who = rng.choice(self.split[split])
        files = rng.sample(self.speakers[who], min(len(self.speakers[who]), 200))
        total, n, parts = int(minutes * 60 * SR), 0, []
        while n < total and files:
            a = decode(files.pop())
            a = a / max(rms(a), 1e-4) * 0.06
            gap = np.zeros(int(rng.uniform(.15, .9) * SR), np.float32)
            parts += [a, gap]
            n += len(a) + len(gap)
        x = np.concatenate(parts)[:total]
        noise, snr = decode(rng.choice(self.beds[split])), rng.uniform(12, 30)
        noise = np.tile(noise, total // len(noise) + 2)[rng.randrange(len(noise)):][: len(x)]
        bed = noise / rms(noise) * 0.06 / 10 ** (snr / 20)
        x, truth = x + bed, []
        if planted:
            slots, kinds = np.linspace(15, minutes * 60 - 15, 7), ["sound"] * 4 + ["fault"] * 2
            rng.shuffle(kinds)
            for i, kind in enumerate(kinds):
                t0 = rng.uniform(slots[i], slots[i + 1] - 8)
                a = int(t0 * SR)
                if kind == "sound":
                    path, name = rng.choice(self.events["test" if split == "test" else "dev"])
                    e = decode(path)
                    energy = (e[: len(e) // 800 * 800].reshape(-1, 800) ** 2).mean(1)
                    o = int(np.convolve(energy, np.ones(40), "valid").argmax()) * 800      # its loudest two seconds
                    e = e[o: o + int(rng.uniform(1, 2) * SR)]
                    level = rng.choice([5, 0, -5])
                    e = e / max(rms(e), 1e-4) * 0.06 * 10 ** (level / 20)
                    fade = np.linspace(0, 1, 400, dtype=np.float32)
                    e[:400] *= fade
                    e[-400:] *= fade[::-1]
                    x[a: a + len(e)] += e
                    truth.append((t0, t0 + len(e) / SR, "sound", f"sound at {level:+d} dB"))
                else:
                    name, d = rng.choice(FAULTS), int(rng.uniform(1.5, 3) * SR)
                    y = self._fault(name, x, a, d, bed, who, split, rng)
                    x[a: a + len(y)] = y
                    truth.append((t0, t0 + len(y) / SR, "fault", name))
        return np.clip(x, -1, 1).astype(np.float32), truth

    def _fault(self, name, x, a, d, bed, who, split, rng):
        y = x[a: a + d].copy()
        if name == "dropout":
            return y * 0
        if name == "clipping":
            y = np.clip(y * 25, -1, 1) * 0.9
            return np.where(np.abs(y) >= .899, np.sign(y) * 0.99, y)
        if name == "gain_jump":
            return np.clip(y * 4, -1, 1)
        if name == "phone_band":
            f, spec = np.fft.rfftfreq(len(y), 1 / SR), np.fft.rfft(y)
            spec[(f < 300) | (f > 3000)] = 0
            return np.fft.irfft(spec, len(y))
        if name == "pitch_shift":
            z, r = x[a: a + 2 * d], 2 ** (rng.choice([-5, 5]) / 12)
            return np.interp(np.arange(0, len(z), r), np.arange(len(z)), z)[:d]
        other = rng.choice([s for s in self.split[split] if s != who])
        z = decode(rng.choice(self.speakers[other]))
        y = np.zeros(d, np.float32)
        y[: min(d, len(z))] = (z / rms(z) * 0.06)[:d]
        return y + bed[a: a + d]


def score(recs, flags) -> str:
    good = bad = 0
    found, windows = defaultdict(lambda: [0, 0]), 0
    for r in recs:
        f, t = flags(r), r["starts"]
        windows += len(f)
        runs = [g for g in np.split(np.flatnonzero(f), np.flatnonzero(np.diff(np.flatnonzero(f)) > 1) + 1) if len(g)]
        spans = [(t[g[0]], t[g[-1]] + 2) for g in runs]
        hits = sum(any(b > s - 1 and a < e + 1 for s, e, *_ in r["truth"]) for a, b in spans)
        good, bad = good + hits, bad + len(spans) - hits
        for s, e, kind, name in r["truth"]:
            ok = any(b > s - .5 and a < e + .5 for a, b in spans)
            for k in (kind, name):
                found[k][0] += ok
                found[k][1] += 1
    head = f"precision {100 * good / max(1, good + bad):5.1f}%" if found else " " * 16
    rows = sorted(found.items(), key=lambda x: (x[0] not in ("sound", "fault"), x[0]))
    return (f"{head}  false alarms/h {bad / (windows / 3600):6.1f}  " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in rows))


def zscore(x):
    d = x - np.median(x)
    return d / (1.4826 * np.median(np.abs(d)) + 1e-6)


def neighbour_distance(probs, k=5, guard=3):
    """The usual recipe: how far is a window from its nearest neighbours in the same embedding?"""
    v = fingerprint(probs)
    sim, i = v @ v.T, np.arange(len(v))
    sim[np.abs(i[:, None] - i[None]) <= guard] = -np.inf
    return zscore(1 - np.sort(sim, 1)[:, -k:].mean(1))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    data, cache = Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "bench_cache")
    cache.mkdir(parents=True, exist_ok=True)
    maker, sets = Maker(data), defaultdict(list)
    for split, n, planted in PLAN:
        for i in range(n):
            f = cache / f"{split}_{i}_{int(planted)}.pkl"
            if not f.exists():
                x, truth = maker.recording(split, i, planted)
                f.write_bytes(pickle.dumps(dict(truth=truth, probs=tagger().probabilities(x), signal=signal_features(x),
                                                starts=window_starts(len(x)))))
            sets[split, planted].append(pickle.loads(f.read_bytes()))      # noqa: S301 - our own cache

    ours = {"sound": lambda r: sound_score(sound_excess(r["probs"])), "signal": lambda r: signal_score(signal_excess(r["signal"]))}
    bank = {k: Bank.fit(np.concatenate([f(r) for r in sets["calib", False]])) for k, f in ours.items()}
    knn = Bank.fit(np.concatenate([neighbour_distance(r["probs"]) for r in sets["calib", False]]))

    def engine(q):
        return lambda r: (benjamini_hochberg(np.concatenate([bank[k].p_values(f(r)) for k, f in ours.items()]))
                          .reshape(2, -1) <= q).any(0)
    methods = {f"this engine, fdr={q:.2f}": engine(q) for q in (.05, .1, .2)}
    methods["neighbour distance, fdr=0.10"] = lambda r: benjamini_hochberg(knn.p_values(neighbour_distance(r["probs"]))) <= .1
    methods["loudness, 3.5 deviations"] = lambda r: np.abs(zscore(r["signal"][:, 0])) > 3.5
    for split in ("dev", "test"):
        print(f"\n{split}: {len(sets[split, True])} recordings with 6 planted anomalies each, {len(sets[split, False])} clean")
        for name, f in methods.items():
            print(f"  {name:29s} planted  {score(sets[split, True], f)}")
            print(f"  {'':29s} clean    {score(sets[split, False], f)}", flush=True)


if __name__ == "__main__":
    main()
