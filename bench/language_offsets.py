"""Rebuild engine/languages.npz: how far each language sits from English in the embedding space.

The embedding model puts passages in the language of the question ahead of better ones in another language. Most of that
is one fixed offset per language. It is measured here on the same text in every language, the Universal Declaration of
Human Rights (public domain), and subtracted from every passage before it is stored. bench/languages.py shows the effect.

    curl -LO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip && unzip udhr2.zip
    python -m bench.language_offsets udhr2
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

FILES = dict(
    ar="arb", bg="bul", bn="ben", ca="cat", cs="ces", da="dan", de="deu", en="eng", es="spa", et="est", fa="pes_1", fi="fin",
    fr="fra", gu="guj", he="heb", hi="hin", hr="hrv", hu="hun", id="ind", it="ita", ja="jpn", kn="kan", ko="kor", lt="lit",
    lv="lav", ml="mal", mr="mar", mt="mlt", ne="nep", nl="nld", no="nob", pa="pan", pl="pol", pt="por_BR", ro="ron", ru="rus",
    sk="slk", sl="slv", sr="srp_cyrl", sv="swe", sw="swh", ta="tam", th="tha", tl="tgl", tr="tur", uk="ukr", ur="urd",
    vi="vie", yue="cmn_hant", zh="cmn_hans")
STAND_IN = {"ms": ["id"], "te": ["kn", "ta", "ml"], "el": ["bg", "sr", "ro", "it"]}        # no text: nearest languages
SHARE = 0.9              # taking out all of it slightly hurts questions asked in the passage's own language


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    from bench.languages import words
    from engine.chunking import Chunker
    from engine.embed import embedder
    from engine.lang import NAMES
    mean = {}
    for lang, name in FILES.items():
        c, text = Chunker(), " ".join((Path(sys.argv[1]) / f"{name}.txt").read_text(encoding="utf-8-sig").split())
        mean[lang] = embedder().encode([x.text for x in c.feed(words(text)) + c.flush()]).mean(0)
    off = {k: SHARE * (v - mean["en"]) for k, v in mean.items() if k != "en"}
    off |= {k: np.mean([off[x] for x in near], axis=0) for k, near in STAND_IN.items()}
    assert set(off) == set(NAMES) - {"en"}
    out = Path(__file__).resolve().parent.parent / "engine" / "languages.npz"
    np.savez_compressed(out, **{k: v.astype(np.float16) for k, v in sorted(off.items())})
    print(f"{len(off)} languages, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
