"""Turn a stream of timed words into passages that start and end on sentences and know their timestamps."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .asr import Word
from .lang import CLOSERS, SENTENCE_END, unspaced, weight

TARGET_CHARS = 500       # Latin characters; a Chinese or Japanese character counts as three
PAUSE_S = 1.2            # a pause this long ends a sentence even without punctuation


@dataclass(slots=True)
class Chunk:
    seq: int
    start: float
    end: float
    text: str
    marks: list[tuple[int, float]] = field(default_factory=list)     # (character offset, second) of each sentence


class Chunker:
    """Incremental: feed words as they are recognised, get finished passages back straight away."""

    def __init__(self, target: int = TARGET_CHARS) -> None:
        self._target = target
        self._sent: list[Word] = []              # sentence being built
        self._buf: list[list[Word]] = []         # finished sentences not yet emitted
        self._fresh = 0                          # sentences in _buf that no passage holds yet
        self._seq = 0

    @staticmethod
    def _len(sents: Iterable[list[Word]]) -> int:
        return sum(weight(w.text[0]) * len(w.text) if w.glue or unspaced(w.text[0]) else len(w.text) + 1
                   for s in sents for w in s)

    @staticmethod
    def _join(words: list[Word]) -> str:
        return "".join(w.text if w.glue or not i else " " + w.text for i, w in enumerate(words))

    def _emit(self) -> Chunk:
        parts, marks, offset = [], [], 0
        for s in self._buf:
            parts.append(self._join(s))
            marks.append((offset, round(s[0].start, 2)))
            offset += len(parts[-1]) + 1
        c = Chunk(self._seq, self._buf[0][0].start, self._buf[-1][-1].end, " ".join(parts), marks)
        self._seq += 1
        tail = self._buf[-1]
        # Repeat the last sentence at the start of the next passage, so an answer is never cut in two.
        self._buf = [tail] if self._len([tail]) <= self._target // 2 else []
        self._fresh = 0
        return c

    def _close_sentence(self) -> list[Chunk]:
        out: list[Chunk] = []
        if not self._sent:
            return out
        if self._fresh and self._len(self._buf) + self._len([self._sent]) > self._target:
            out.append(self._emit())
        if not self._fresh and self._len(self._buf) + self._len([self._sent]) > self._target:
            self._buf = []                       # no room for the overlap sentence
        self._buf.append(self._sent)
        self._fresh += 1
        self._sent = []
        return out

    def feed(self, words: Iterable[Word]) -> list[Chunk]:
        out: list[Chunk] = []
        for w in words:
            # Chinese and Japanese have no spaces, so a gap in the text is where the speaker finished a phrase.
            phrase = len(self._sent) > 5 and not w.glue and unspaced(w.text[0]) and unspaced(self._sent[-1].text[-1])
            if self._sent and (phrase or w.start - self._sent[-1].end > PAUSE_S):
                out += self._close_sentence()
            self._sent.append(w)
            if (w.text.rstrip(CLOSERS).endswith(SENTENCE_END) and len(self._sent) > 1) or self._len([self._sent]) >= self._target:
                out += self._close_sentence()
        return out

    def flush(self) -> list[Chunk]:
        out = self._close_sentence()
        if self._fresh:
            out.append(self._emit())
        self._buf, self._fresh = [], 0
        return out
