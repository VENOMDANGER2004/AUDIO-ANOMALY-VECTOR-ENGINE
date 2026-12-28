"""Text embeddings and cross-encoder reranking on plain ONNX Runtime (no PyTorch)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .config import settings
from .models import fetch

DIM = 384


def session(path) -> ort.InferenceSession:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = settings().threads or os.cpu_count() or 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")   # do not burn CPU between requests
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _offsets() -> dict[str, np.ndarray]:
    """How far each language sits from English in the embedding space (bench/language_offsets.py)."""
    with np.load(Path(__file__).with_name("languages.npz"), allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


class Embedder:
    """multilingual-e5-small, int8: about 100 languages in one space, so a question finds passages in any of them."""

    NAME = "multilingual-e5-small-int8+offsets"      # change this when stored vectors must be recomputed

    def __init__(self) -> None:
        d = fetch("embedder")
        self._sess = session(d / "model_quantized.onnx")
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self._tok.enable_truncation(512)
        self._tok.enable_padding(pad_id=self._tok.token_to_id("<pad>") or 0, pad_token="<pad>")
        self.encode(["warm up"])

    def encode(self, texts: list[str], batch: int = 16, kind: str = "passage") -> np.ndarray:
        """Unit-length vectors. The model was trained with "query:" and "passage:" in front of every text."""
        out = np.empty((len(texts), DIM), np.float32)
        order = np.argsort([len(t) for t in texts], kind="stable")          # similar lengths = little padding
        for a in range(0, len(texts), batch):
            idx = order[a: a + batch]
            enc = self._tok.encode_batch([f"{kind}: {texts[i]}" for i in idx])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            h = self._sess.run(["last_hidden_state"], {k: v for k, v in feed.items() if k in self._inputs})[0]
            v = (h * mask[..., None]).sum(1)
            out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out

    def passages(self, texts: list[str], lang: str = "en") -> np.ndarray:
        """Vectors to store. Without the offset, passages in the language of the question would beat better ones."""
        v = self.encode(texts)
        if (off := _offsets().get(lang)) is not None:
            v = v - off
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v

    @lru_cache(maxsize=4096)                                                # repeated queries cost nothing
    def _query(self, text: str) -> np.ndarray:
        v = self.encode([text], kind="query")[0]
        v.setflags(write=False)
        return v

    def query(self, text: str) -> np.ndarray:
        return self._query(" ".join(text.split()))


class Reranker:
    """Cross-encoder that reads the question and a passage together (ms-marco-MiniLM-L-6-v2). English only."""

    def __init__(self) -> None:
        d = fetch("reranker")
        self._sess = session(self._int8(d))
        self._tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self._tok.enable_truncation(256, strategy="only_second")
        self._tok.enable_padding()
        self.score("warm up", ["warm up"])

    @staticmethod
    def _int8(folder: Path) -> Path:
        """Quantise once, on first use: same ranking quality, about twice as fast (bench/retrieval.py)."""
        out = folder / "model.int8.onnx"
        if not out.exists():
            from onnxruntime.quantization import QuantType, quantize_dynamic
            tmp = folder / f".{os.getpid()}.onnx"
            quantize_dynamic(folder / "model.onnx", tmp, weight_type=QuantType.QInt8, per_channel=True)
            os.replace(tmp, out)
        return out

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        enc = self._tok.encode_batch([(query[:500], p) for p in passages])
        ids = np.array([e.ids for e in enc], np.int64)
        feed = {"input_ids": ids,
                "attention_mask": np.array([e.attention_mask for e in enc], np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], np.int64)}
        return self._sess.run(["logits"], feed)[0][:, 0]


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def reranker() -> Reranker:
    return Reranker()
