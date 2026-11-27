"""Load the corpus and queries, and build the evaluation tracks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HE_VARIANTS = ("he_formal", "he_colloquial", "he_typo", "he_codeswitch")
AR_VARIANTS = ("ar_msa", "ar_levantine", "ar_gulf", "ar_arabizi", "ar_hebrew_mix")


@dataclass(frozen=True)
class Doc:
    id: str
    cluster: str
    he: str
    ar: str


@dataclass(frozen=True)
class Query:
    id: str
    doc: str
    variant: str
    text: str

    @property
    def lang(self) -> str:
        return self.variant.split("_", 1)[0]


@dataclass(frozen=True)
class Track:
    """Queries in one language searched against the corpus in another (or the same)."""

    name: str
    corpus_lang: str
    query_lang: str
    description: str


TRACKS = {
    "he": Track("he", "he", "he", "Hebrew queries, Hebrew knowledge base"),
    "ar": Track("ar", "ar", "ar", "Arabic queries, Arabic knowledge base"),
    "ar-he": Track(
        "ar-he", "he", "ar", "Arabic queries, Hebrew-only knowledge base (cross-lingual)"
    ),
}


def load_corpus(path: Path | None = None) -> list[Doc]:
    path = path or DATA_DIR / "corpus.jsonl"
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            docs.append(Doc(**json.loads(line)))
    return docs


def load_queries(path: Path | None = None) -> list[Query]:
    path = path or DATA_DIR / "queries.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Query(id=f"{doc}:{variant}", doc=doc, variant=variant, text=text)
        for doc, variants in raw.items()
        for variant, text in variants.items()
    ]


def track_data(track: Track, docs: list[Doc], queries: list[Query]):
    """(doc_ids, passages, queries) for one track."""
    ids = [d.id for d in docs]
    passages = [getattr(d, track.corpus_lang) for d in docs]
    qs = [q for q in queries if q.lang == track.query_lang]
    return ids, passages, qs
