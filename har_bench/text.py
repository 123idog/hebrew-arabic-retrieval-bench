"""Normalisation and tokenisation for Hebrew and Arabic lexical retrieval.

The normaliser is a port of https://github.com/123idog/hebrew-arabic-guards.
The stemmer is deliberately crude. Hebrew prefixes are ambiguous (the מ in משלוח is part of
the word, the מ in מהמחסן is not), so it emits every candidate and lets BM25's IDF sort it out.
The original token is always kept, so a wrong strip never loses the exact match.
"""

from __future__ import annotations

import re
import unicodedata

_HEBREW_MARKS = re.compile(r"[֑-ׇ]")
_ARABIC_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_HEBREW_FINALS = str.maketrans("ךםןףץ", "כמנפצ")

_HE_PREFIX_LETTERS = set("והבלמשכ")
_AR_PREFIX = re.compile(r"^(?:[وف]?(?:لل|[بلك]?ال)|[وف]?[بلك](?=..{3,}))(?=[ء-ي]{2,})")
_AR_SUFFIX = re.compile(r"(?:ها|هم|كم|نا|ات|ين|ون|ية|ه|ي)$")


def normalize(text: str) -> str:
    """Strip diacritics and tatweel, unify alef/yeh/teh-marbuta, lowercase, drop punctuation."""
    s = unicodedata.normalize("NFC", text)
    s = _HEBREW_MARKS.sub("", s)
    s = _ARABIC_MARKS.sub("", s)
    s = re.sub("[آأإٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    s = s.translate(_HEBREW_FINALS)
    s = s.lower()
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize_raw(text: str) -> list[str]:
    """Whitespace tokens with punctuation removed. No normalisation: the naive baseline."""
    return re.findall(r"\w+", text.lower())


def stems(token: str) -> list[str]:
    """Candidate stems, excluding the token itself."""
    out: list[str] = []
    if re.match(r"[א-ת]", token):
        for k in range(1, 4):
            if token[k - 1] not in _HE_PREFIX_LETTERS or len(token) - k < 3:
                break
            out.append(token[k:])
    elif re.match(r"[ء-ي]", token):
        t = _AR_PREFIX.sub("", token)
        if len(t) > 4:
            t = _AR_SUFFIX.sub("", t)
        if t != token and len(t) >= 2:
            out.append(t)
    return out


def tokenize_norm(text: str) -> list[str]:
    """Normalised tokens plus their stems (when different)."""
    out = []
    for tok in normalize(text).split():
        out.append(tok)
        out.extend(stems(tok))
    return out


def tokenize_char(text: str, n_min: int = 3, n_max: int = 5) -> list[str]:
    """Character n-grams inside word boundaries: robust to typos and attached prefixes."""
    grams = []
    for tok in normalize(text).split():
        w = f"#{tok}#"
        for n in range(n_min, n_max + 1):
            grams.extend(w[i : i + n] for i in range(max(1, len(w) - n + 1)))
    return grams
