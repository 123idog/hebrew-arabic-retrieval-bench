# hebrew-arabic-retrieval-bench

[![CI](https://github.com/123idog/hebrew-arabic-retrieval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/123idog/hebrew-arabic-retrieval-bench/actions/workflows/ci.yml)
![python: 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-blue)

**Which retriever finds the right answer when customers write the way they actually write: in Hebrew slang, Levantine and Gulf Arabic, Arabizi, with typos, and with Hebrew words dropped into Arabic?**

Most RAG evaluations for Hebrew and Arabic test clean, formal questions. On those, almost everything works: every embedding model here scores 77–100% on formal queries. Real customer messages look different, and that is where the choice of retriever decides whether the bot answers the right question.

This repo is a small, fully reproducible benchmark: a customer-support knowledge base in Hebrew and Arabic, 270 questions in 9 writing styles, 3 lexical baselines, 6 open embedding models running locally on CPU (no API key), hybrid fusion, and an optional slot for API models.

![Recall@1 per retriever and track](results/charts/recall_at_1.png)

## Findings

On 270 queries (30 per style), Recall@1, with 95% bootstrap confidence intervals in [RESULTS.md](results/RESULTS.md):

1. **Formal queries are a solved problem. Customer queries are not.** On Hebrew, `bge-m3` goes from 100% on formal phrasing to 87% on colloquial and 53% on English slang ("עשיתי ריטרן, תוך כמה זמן אני מקבל רפאנד?"). An eval set made of formal questions would have called every model here production-ready.
2. **`bge-m3` is the best open model on every track**: 82% Hebrew, 51% Arabic, 55% cross-lingual. `e5-large` is second on Hebrew (76%) but no better than `e5-small` on Arabic. Larger was not automatically better: `e5-base` scored no better than `e5-small` on Arabic and cross-lingual.
3. **Arabizi breaks everything.** Arabic written in Latin letters with digits ("ba2dar arj3o?") scores 0–17% for every retriever, compared with 87–100% for the same questions in MSA. If your customers write Arabizi, retrieval alone will not fix it: you need a transliteration step before retrieval, or a model trained on Arabizi.
4. **Hebrew loanwords in Arabic are the second blind spot** (≤33%). Arabic speakers in Israel often write Hebrew service words in Arabic script ("الحشبونيت" for חשבונית, invoice). No model connects them to the Arabic knowledge base.
5. **A Hebrew-only knowledge base can serve Arabic speakers about as well as an Arabic one** with `bge-m3`: 55% Arabic→Hebrew vs 51% Arabic→Arabic, a difference well inside the noise. For a team that maintains its knowledge base in one language, that is a real cost saving. Lexical search cannot do this at all (0%). LaBSE is second (44%).
6. **Equal-weight hybrid search made the best model worse.** Reciprocal rank fusion of `bm25-char` and `bge-m3` dropped Hebrew Recall@1 from 82% to 70%. Paired by query, `bge-m3` alone was right on 19 queries where the hybrid was wrong, and the reverse happened on only 4 (sign test p ≈ 0.003). On Arabic the direction was the same (16 vs 9), but not significant. Hybrid helps when the two retrievers are comparably good. When the lexical side is far weaker, equal weights let it vote down correct answers. Measure before you add BM25 "because hybrid is best practice".
7. **Cheap normalisation is worth doing for lexical search**: diacritics, final letters, alef variants and prefix stripping take BM25 from 38% to 48% on Hebrew and from 21% to 31% on Arabic. Character n-grams go further (54% / 37%) and handle typos better than most small embedding models.

![Recall@1 by query style](results/charts/by_variant.png)

## The data

Everything is fictional and written for this benchmark: an online home-appliance store, 30 knowledge-base passages in five areas (returns, delivery, payments, warranty, account and store). Each passage exists in Hebrew and in Arabic. The passages are built in clusters of near-neighbours, so a retriever has to tell "return within 14 days" from "refund timing", "exchange", "damaged on arrival", "return shipping cost" and "cancel before shipping".

Each passage has 9 questions, one per style:

| Style | Example |
|---|---|
| Hebrew, formal | תוך כמה ימים ניתן להחזיר מוצר שרכשתי? |
| Hebrew, colloquial | קניתי משהו ואני כבר לא רוצה אותו, עד מתי אפשר להחזיר? |
| Hebrew, typos and defective spelling | תוך כמה זמן מותר להחזר מוצר שקניתי |
| Hebrew, English slang | מה הפוליסי של ריטרן אצלכם? כמה ימים יש לי? |
| Arabic, MSA | ما هي المدة المسموح بها لإرجاع منتج اشتريته؟ |
| Arabic, Levantine | اشتريت إشي وما عاد بدي إياه، لوقتيش بقدر أرجعه؟ |
| Arabic, Gulf | شريت غرض وما أبيه، إلين متى أقدر أرجعه؟ |
| Arabizi | ishtareet eshi w ma 3ad badi iyah, la2emta ba2dar arj3o? |
| Arabic with Hebrew loanwords | قديش يوم في عندي عشان أعمل هحزارا للمنتج؟ |

Three tracks: Hebrew questions on the Hebrew knowledge base, Arabic questions on the Arabic one, and Arabic questions on the **Hebrew** knowledge base (cross-lingual).

**Limitations, stated plainly:**

- **It is small.** 30 queries per style give confidence intervals of about ±15–18 points per cell. The overall numbers (120–150 queries per track) are firmer, about ±8–9. Differences of a few points between models are noise. The findings above are the ones that hold beyond that.
- **The questions were written by the author, not collected from customers.** The dialect, Arabizi and loanword questions have not yet been reviewed by native speakers of each dialect. Corrections are welcome as pull requests: `data/queries.json` is one JSON object.
- **One relevant passage per question**, and a short knowledge base. A real knowledge base has hundreds of documents and chunking choices, and this one tests neither.
- **No reranker and no query rewriting.** Both are the obvious next steps for the weak styles (an LLM rewriting Arabizi to Arabic script before retrieval, for example).

## Retrievers

| Name | What it is |
|---|---|
| `bm25-raw` | BM25 on whitespace tokens. The naive baseline |
| `bm25-norm` | + normalisation (diacritics, final letters, alef/yeh/teh-marbuta) and prefix stripping. Hebrew prefixes are ambiguous (the מ in משלוח belongs to the word, the מ in מהמחסן doesn't), so it indexes every candidate stem and lets IDF sort them out |
| `bm25-char` | BM25 on character 3–5-grams within words |
| `minilm-l12` | paraphrase-multilingual-MiniLM-L12-v2 (118M) |
| `labse` | LaBSE (471M), including its Dense head, as in sentence-transformers |
| `e5-small` / `e5-base` / `e5-large` | multilingual-e5 (118M / 278M / 560M), with `query:` / `passage:` prefixes |
| `bge-m3` | BGE-M3 dense (568M), CLS pooling |
| `hybrid:a+b` | Reciprocal rank fusion (k=60). Lexical retrievers only contribute passages that share a term with the query |
| API models | `openai-3-small`, `openai-3-large`, `gemini-embedding`, or any OpenAI-compatible `/embeddings` endpoint. Run when the key is set |

The open models run through ONNX Runtime on CPU, with the same pooling and normalisation as their sentence-transformers definitions. No PyTorch needed. The full run takes a few minutes on a laptop CPU, after a one-time download of about 8 GB of models.

## Run it

```bash
pip install -e ".[models,report]"
python -m har_bench.run --models all --hybrid bm25-char+bge-m3 --out results/results.json
python -m har_bench.report results/results.json      # RESULTS.md + charts

# lexical baselines only: seconds, no downloads
pip install -e . && python -m har_bench.run

# add an API model
EMBED_API_KEY=... python -m har_bench.run --models openai-3-small,openai-3-large
GEMINI_API_KEY=... python -m har_bench.run --models gemini-embedding
```

`results/results.json` keeps every query's rank and top-1 passage, so any error can be traced to the question that caused it.

**CI:** on every push, lint, 16 tests (dataset integrity: every passage has all 9 styles, every text is in the right script, no duplicates; plus the metrics, tokenisers and retrievers) and the lexical baselines as a regression gate. The full model run is a manual `workflow_dispatch` job that uploads the results as an artifact.

## Layout

```text
data/corpus.jsonl     30 passages, Hebrew + Arabic
data/queries.json     270 questions: passage -> style -> text
har_bench/text.py     normalisation, prefix-aware stemming, character n-grams
har_bench/retrievers.py  BM25, dense, reciprocal rank fusion
har_bench/encoders.py ONNX encoders (no torch) and an OpenAI-compatible API encoder
har_bench/metrics.py  Recall@k, MRR, bootstrap CIs
har_bench/run.py      the benchmark
har_bench/report.py   RESULTS.md + charts
results/              the committed run behind the numbers above
```

## Related

- [hebrew-arabic-guards](https://github.com/123idog/hebrew-arabic-guards): the normaliser here is a port of it
- [whatsapp-agent-service](https://github.com/123idog/whatsapp-agent-service): a production WhatsApp agent whose README names keyword retrieval as a known limitation. This benchmark is the measurement behind replacing it
- [llm-eval-kit](https://github.com/123idog/llm-eval-kit): regression testing for the generation side

MIT
