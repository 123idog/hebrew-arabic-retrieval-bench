import re

import numpy as np
import pytest

from har_bench.data import AR_VARIANTS, HE_VARIANTS, TRACKS, load_corpus, load_queries, track_data
from har_bench.metrics import NOT_RETRIEVED, bootstrap_ci, mrr_at, rank_of, recall_at, summarize
from har_bench.retrievers import BM25, Hybrid, bm25_char, bm25_norm, bm25_raw
from har_bench.text import normalize, stems, tokenize_char, tokenize_norm

HEB = re.compile(r"[א-ת]")
ARA = re.compile(r"[ء-ي]")


@pytest.fixture(scope="module")
def docs():
    return load_corpus()


@pytest.fixture(scope="module")
def queries():
    return load_queries()


# --- dataset integrity -------------------------------------------------------


def test_every_doc_has_every_variant(docs, queries):
    ids = {d.id for d in docs}
    assert len(ids) == len(docs) == 30
    for d in ids:
        variants = {q.variant for q in queries if q.doc == d}
        assert variants == set(HE_VARIANTS) | set(AR_VARIANTS), d
    assert {q.doc for q in queries} == ids
    assert len({q.id for q in queries}) == len(queries) == 270


def test_passages_are_in_the_right_script(docs):
    for d in docs:
        assert HEB.search(d.he) and not ARA.search(d.he), d.id
        assert ARA.search(d.ar) and not HEB.search(d.ar), d.id


def test_queries_are_in_the_right_script(queries):
    for q in queries:
        if q.variant == "ar_arabizi":
            assert not ARA.search(q.text) and not HEB.search(q.text), q.id
        elif q.lang == "he":
            assert HEB.search(q.text) and not ARA.search(q.text), q.id
        else:
            assert ARA.search(q.text) and not HEB.search(q.text), q.id


def test_no_duplicate_query_text(queries):
    texts = [q.text for q in queries]
    assert len(set(texts)) == len(texts)


def test_tracks(docs, queries):
    ids, passages, qs = track_data(TRACKS["ar-he"], docs, queries)
    assert len(ids) == 30 and HEB.search(passages[0]) and len(qs) == 150
    assert all(q.lang == "ar" for q in qs)


# --- text --------------------------------------------------------------------


def test_normalize_strips_marks_and_unifies_letters():
    assert normalize("שָׁלוֹם!") == "שלומ"  # points stripped, final mem unified
    assert normalize("إِرجـــاع") == "ارجاع"
    assert normalize("الفاتورة") == "الفاتوره"


def test_stem_strips_prefixes_but_keeps_short_words():
    assert "משלוח" in stems("והמשלוח")
    assert "הזמנה" in stems("בהזמנה")
    assert stems("לב") == []
    assert stems("بالفاتوره") == ["فاتور"]
    assert stems("للشركات") == ["شرك"]


def test_norm_tokens_keep_the_original_token():
    toks = tokenize_norm("בהזמנה")
    assert "בהזמנה" in toks and "הזמנה" in toks


def test_char_ngrams_survive_a_typo():
    a, b = set(tokenize_char("טכנאי")), set(tokenize_char("טכנעי"))
    assert len(a & b) >= 3


# --- metrics -----------------------------------------------------------------


def test_metrics():
    assert rank_of([3, 1, 2], 1) == 2
    assert rank_of([3, 2], 1) == NOT_RETRIEVED
    ranks = [1, 2, 11]
    assert recall_at(ranks, 1) == pytest.approx(1 / 3)
    assert recall_at(ranks, 5) == pytest.approx(2 / 3)
    assert mrr_at(ranks, 10) == pytest.approx((1 + 0.5 + 0) / 3)


def test_bootstrap_ci_contains_the_mean_and_is_deterministic():
    vals = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    lo, hi = bootstrap_ci(vals)
    assert lo <= np.mean(vals) <= hi
    assert bootstrap_ci(vals) == (lo, hi)
    assert summarize([1, 1, 2])["n"] == 3


# --- retrievers --------------------------------------------------------------


def test_bm25_ranks_the_exact_match_first():
    r = bm25_raw()
    r.index(["משלוח לאילת", "החזרת מוצר", "כרטיס מתנה"])
    assert r.rank(["החזרת מוצר"])[0][0] == 1


def test_bm25_norm_matches_through_prefixes():
    raw, norm = bm25_raw(), bm25_norm()
    passages = ["אחריות על המקרר", "שעות הפעילות של החנות"]
    for r in (raw, norm):
        r.index(passages)
    assert norm.rank(["ולמקרר"])[0][0] == 0
    assert raw.rank(["ולמקרר"])[0] == []  # no shared term: nothing retrieved


def test_bm25_char_tolerates_typos():
    r = bm25_char()
    r.index(["טכנאי יגיע תוך 3 ימים", "כרטיס מתנה תקף 5 שנים"])
    assert r.rank(["טכנעי"])[0][0] == 0


def test_hybrid_fuses_rankings():
    class Fixed:
        def __init__(self, order):
            self.name, self.order = "f", order

        def index(self, passages):
            pass

        def rank(self, queries):
            return [self.order for _ in queries]

    h = Hybrid("h", [Fixed([0, 1, 2]), Fixed([1, 0, 2])])
    h.index([])
    assert h.rank(["q"])[0][2] == 2


def test_lexical_baselines_on_the_real_data(docs, queries):
    """Lock in the qualitative findings the README states."""
    ids, passages, qs = track_data(TRACKS["he"], docs, queries)
    gold = {d: i for i, d in enumerate(ids)}

    def r1(retriever: BM25) -> float:
        retriever.index(passages)
        ranks = [
            rank_of(rk, gold[q.doc])
            for q, rk in zip(qs, retriever.rank([q.text for q in qs]), strict=True)
        ]
        return recall_at(ranks, 1)

    raw, norm, char = r1(bm25_raw()), r1(bm25_norm()), r1(bm25_char())
    assert raw < norm < char
