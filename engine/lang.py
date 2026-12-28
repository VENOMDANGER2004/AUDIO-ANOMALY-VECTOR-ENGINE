"""What the engine needs to know about languages: names, word splitting and stemming."""
from __future__ import annotations

import unicodedata

NAMES = {
    "ar": "Arabic", "bg": "Bulgarian", "bn": "Bengali", "ca": "Catalan", "cs": "Czech", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish", "et": "Estonian", "fa": "Persian", "fi": "Finnish", "fr": "French",
    "gu": "Gujarati", "he": "Hebrew", "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "kn": "Kannada", "ko": "Korean", "lt": "Lithuanian", "lv": "Latvian",
    "ml": "Malayalam", "mr": "Marathi", "ms": "Malay", "mt": "Maltese", "ne": "Nepali", "nl": "Dutch", "no": "Norwegian",
    "pa": "Punjabi", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak",
    "sl": "Slovenian", "sr": "Serbian", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "te": "Telugu", "th": "Thai",
    "tl": "Filipino", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese", "yue": "Cantonese",
    "zh": "Chinese",
}

# Languages for which PostgreSQL ships a stemmer; all others are matched word for word.
_STEMMED = {"ar", "ca", "da", "de", "el", "en", "es", "fi", "fr", "hi", "hu", "id", "it", "lt", "ne", "nl", "no", "pt", "ro",
            "ru", "sr", "sv", "ta", "tr"}

# Sentence ends: Latin, Devanagari and Gurmukhi, Urdu, Arabic, Chinese and Japanese, Armenian, Ethiopic, Burmese.
SENTENCE_END = tuple(".?!।॥۔؟。！？｡։።၊။…")
CLOSERS = "\"'”’»›)]}」』）】"


def stemmer(lang: str) -> str:
    """Name of the PostgreSQL dictionary for a language."""
    return f"{NAMES[lang].lower()}_stem" if lang in _STEMMED else "simple"


def unspaced(ch: str) -> bool:
    """True for scripts written without spaces between words (Chinese, Japanese, Thai, Lao, Khmer, Burmese)."""
    c = ord(ch)
    return (0x3040 <= c <= 0x30FF or 0x3400 <= c <= 0x4DBF or 0x4E00 <= c <= 0x9FFF or 0xF900 <= c <= 0xFAFF
            or 0x0E00 <= c <= 0x0EFF or 0x1000 <= c <= 0x109F or 0x1780 <= c <= 0x17FF or 0x20000 <= c <= 0x2FA1F)


def weight(ch: str) -> int:
    """Letters of a Latin alphabet that carry as much as this character of an unspaced script."""
    return 1 if 0x0E00 <= ord(ch) <= 0x17FF else 3     # Thai to Khmer are alphabets; Chinese and Japanese are not


def tokens(text: str) -> list[str]:
    """Words for keyword search. Runs of an unspaced script become overlapping character pairs."""
    out: list[str] = []
    word, run = "", ""

    def flush() -> None:
        nonlocal word, run
        if word:
            out.append(word[:64])
        if run:
            out.extend([run] if len(run) == 1 else [run[i: i + 2] for i in range(len(run) - 1)])
        word = run = ""

    for ch in unicodedata.normalize("NFKC", text).lower():
        kind = unicodedata.category(ch)
        if kind[0] not in "LNM":                       # letters, digits, and the vowel signs Indic scripts depend on
            if kind != "Cf":                           # zero-width joiners sit inside words
                flush()
        elif unspaced(ch):
            if word:
                flush()
            run += ch
        else:
            if run:
                flush()
            word += ch
    flush()
    return out


def llm_tokens(text: str) -> int:
    """A cautious estimate of what a text costs at a language model.

    Characters per token, measured with the o200k tokenizer: English 4.8, Hindi 3.0, Thai 2.4, Punjabi 2.1, Chinese 1.3.
    """
    plain = sum(c.isascii() for c in text)
    accented = sum("\u0080" <= c < "\u0250" for c in text)
    dense = sum("\u2e80" <= c < "\uac00" or c >= "\uff00" for c in text)              # Chinese, Japanese
    return round(plain / 4.4 + accented / 1.3 + dense + (len(text) - plain - accented - dense) / 2.3) + 1
