"""Model files: where they come from, and proof that they are the right ones.

Every file is pinned to a SHA-256. A download that does not match is deleted, never loaded.
Fetch everything ahead of time with:  python -m engine.models
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings

log = logging.getLogger("engine.models")
_SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
_HF = "https://huggingface.co"
_E5 = f"{_HF}/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
_MARCO = f"{_HF}/Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec"


@dataclass(frozen=True)
class Model:
    files: dict[str, str]                                   # local name -> sha256
    urls: dict[str, str] = field(default_factory=dict)      # local name -> direct URL
    archive: str | None = None                              # or one .tar.bz2 that holds them all


MODELS: dict[str, Model] = {
    "embedder": Model(
        files={"model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
               "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"},
        urls={"model_quantized.onnx": f"{_E5}/onnx/model_quantized.onnx", "tokenizer.json": f"{_E5}/tokenizer.json"}),
    "reranker": Model(
        files={"model.onnx": "c623d0bcb99f4622beb413eaef00cfbe5db20df9f1dd982da4b4f26022881870",
               "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"},
        urls={"model.onnx": f"{_MARCO}/onnx/model.onnx", "tokenizer.json": f"{_MARCO}/tokenizer.json"}),
    # NVIDIA Parakeet, int8, exported by the sherpa-onnx project.
    "parakeet-en": Model(
        files={"encoder.int8.onnx": "8bc29bba33af21aabbfb181a1e256bf70af9e0865294653b6beb2623bb711e4c",
               "encoder.int8.weights": "f1cf4caab697aaa20988a590f8c85f9ad9f45858f5f80a5715e1aed758198523",
               "decoder.int8.onnx": "a5e223392c90e75f8144cdb5eb95af7625db389e39edef2bd1a9c872b3298fe6",
               "joiner.int8.onnx": "869f43f7d24595c55581ad3bf249a935fb8a71389fbdaa7504b9f46f93140f8a",
               "tokens.txt": "dc0b4584ab2e4ddbf888425c076c61b736e7356a015250db7d307e6f1a8188ff"},
        archive=f"{_SHERPA}/asr-models/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming.tar.bz2"),
    "parakeet-eu": Model(
        files={"encoder.int8.onnx": "d3b34b1c10a55f1346d8d7d9ab20e162ecda65dc128c3eb46cc80580d5e126ec",
               "encoder.int8.weights": "20ae5418d9d0a91e0ebe711d1c308dc01b63995aa7e46da42ab2b4e53106e98f",
               "decoder.int8.onnx": "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
               "joiner.int8.onnx": "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
               "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"},
        archive=f"{_SHERPA}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"),
    # NVIDIA Nemotron 3.5 ASR, int8 (used for Hindi) and OpenAI Whisper large-v3-turbo, int8 (all other languages).
    "nemotron": Model(
        files={"encoder.int8.onnx": "2fff2166acaa535bd969fb223c1f0783d71029f143cb298bc54c2afe85abf772",
               "decoder.int8.onnx": "19f9c98fc6d0a2c33a65a43b36fdb2e914c26c0aa9764be3aebc502a1e982fb0",
               "joiner.int8.onnx": "4101c7c679a0bc30483794b27a059e34e79232aa2068d78d51231a22c8b0d7ce",
               "tokens.txt": "729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a"},
        archive=f"{_SHERPA}/asr-models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-1120ms-int8-2026-06-11.tar.bz2"),
    "whisper": Model(
        files={"turbo-encoder.int8.onnx": "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b",
               "turbo-decoder.int8.onnx": "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547",
               "turbo-tokens.txt": "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"},
        archive=f"{_SHERPA}/asr-models/sherpa-onnx-whisper-turbo.tar.bz2"),
    "language": Model(
        files={"tiny-encoder.int8.onnx": "d24fb083ae3b1041fc24e97971d60e280c9342201fbb67b0ab428a8b4a51a434",
               "tiny-decoder.int8.onnx": "d2fece8dd42771f1df975c6c0445770d0c292bf7547c2cae04a6c0cc57540925"},
        archive=f"{_SHERPA}/asr-models/sherpa-onnx-whisper-tiny.tar.bz2"),
    "vad": Model(
        files={"silero_vad_v5.onnx": "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396"},
        urls={"silero_vad_v5.onnx": f"{_SHERPA}/asr-models/silero_vad_v5.onnx"}),
    "sounds": Model(
        files={"model.int8.onnx": "ccb9f661014c047e5878a140eda1d816b5579a9ac32a196f062240872e32f489",
               "class_labels_indices.csv": "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"},
        archive=f"{_SHERPA}/audio-tagging-models/sherpa-onnx-ced-small-audio-tagging-2024-04-19.tar.bz2"),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(url: str, dest: Path) -> None:
    log.info("downloading %s", url)
    with urllib.request.urlopen(url, timeout=60) as r, dest.open("wb") as f:   # noqa: S310 - pinned https URLs
        shutil.copyfileobj(r, f, 1 << 20)


def fetch(name: str) -> Path:
    """Return the folder that holds a verified model, downloading what is missing or out of date."""
    spec, home = MODELS[name], settings().model_dir / name
    marker = home / ".verified"
    stamp = "\n".join(f"{f} {h}" for f, h in sorted(spec.files.items()))
    if marker.exists() and marker.read_text() == stamp and all((home / f).exists() for f in spec.files):
        return home
    home.mkdir(parents=True, exist_ok=True)
    missing = [f for f, want in spec.files.items() if not (home / f).exists() or _sha256(home / f) != want]
    # Work next to the destination so the final rename is atomic, even with two processes starting at once.
    with tempfile.TemporaryDirectory(dir=home.parent) as tmp:
        t = Path(tmp)
        if missing and spec.archive:
            _download(spec.archive, t / "a.tar.bz2")
            with tarfile.open(t / "a.tar.bz2") as tar:
                for m in tar:
                    base = os.path.basename(m.name)
                    if m.isfile() and base in missing:      # pick known names only; never extract a path from the archive
                        with tar.extractfile(m) as src, (t / base).open("wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
        elif missing:
            for f in missing:
                _download(spec.urls[f], t / f)
        for f in missing:
            if (t / f).exists():
                os.replace(t / f, home / f)
    for f, want in spec.files.items():
        if not (home / f).exists() or _sha256(home / f) != want:
            (home / f).unlink(missing_ok=True)
            raise RuntimeError(f"model file {name}/{f} is missing or failed its checksum; removed it, please retry")
    marker.write_text(stamp)
    return home


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    default = ["embedder", "reranker", "vad", "sounds", "language", "parakeet-en"]     # the rest when first needed
    for n in sys.argv[1:] or default:
        print(f"{n}: {fetch(n)}")
