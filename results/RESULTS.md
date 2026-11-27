# Results

Generated 2026-11-27 · 30 passages · 270 queries · numbers are % of queries

### Hebrew queries, Hebrew knowledge base

| Retriever | R@1 | 95% CI | R@5 | MRR@10 | formal | colloquial | typos | English slang |
|---|---|---|---|---|---|---|---|---|
| `bm25-raw` | **38** | 29–46 | 57 | 46 | 73 | 20 | 43 | 13 |
| `bm25-norm` | **48** | 40–57 | 70 | 58 | 77 | 37 | 60 | 20 |
| `bm25-char` | **54** | 45–63 | 80 | 65 | 83 | 33 | 73 | 27 |
| `minilm-l12` | **52** | 42–61 | 78 | 64 | 83 | 50 | 53 | 20 |
| `labse` | **62** | 53–70 | 85 | 72 | 87 | 50 | 67 | 43 |
| `e5-small` | **60** | 51–68 | 82 | 70 | 97 | 37 | 77 | 30 |
| `e5-base` | **64** | 55–72 | 87 | 75 | 100 | 63 | 73 | 20 |
| `e5-large` | **76** | 68–83 | 91 | 82 | 97 | 80 | 87 | 40 |
| `bge-m3` | **82** | 76–89 | 95 | 88 | 100 | 87 | 90 | 53 |
| `hybrid:bm25-char+e5-base` | **64** | 56–72 | 87 | 74 | 93 | 57 | 83 | 23 |
| `hybrid:bm25-char+e5-large` | **69** | 61–78 | 89 | 77 | 97 | 63 | 83 | 33 |
| `hybrid:bm25-char+bge-m3` | **70** | 62–78 | 91 | 78 | 93 | 60 | 83 | 43 |

Per-variant columns are R@1 on 30 queries each.

### Arabic queries, Arabic knowledge base

| Retriever | R@1 | 95% CI | R@5 | MRR@10 | MSA | Levantine | Gulf | Arabizi | Hebrew loanwords |
|---|---|---|---|---|---|---|---|---|---|
| `bm25-raw` | **21** | 14–27 | 35 | 27 | 63 | 17 | 17 | 0 | 7 |
| `bm25-norm` | **31** | 24–39 | 47 | 38 | 80 | 37 | 30 | 0 | 10 |
| `bm25-char` | **37** | 29–45 | 59 | 46 | 87 | 37 | 43 | 0 | 20 |
| `minilm-l12` | **38** | 31–46 | 64 | 48 | 87 | 30 | 40 | 13 | 20 |
| `labse` | **40** | 33–48 | 67 | 50 | 87 | 33 | 47 | 13 | 20 |
| `e5-small` | **43** | 35–51 | 61 | 52 | 100 | 33 | 33 | 17 | 30 |
| `e5-base` | **41** | 33–49 | 62 | 51 | 100 | 40 | 50 | 3 | 13 |
| `e5-large` | **43** | 35–51 | 71 | 55 | 97 | 47 | 53 | 7 | 13 |
| `bge-m3` | **51** | 43–59 | 73 | 61 | 100 | 53 | 70 | 7 | 27 |
| `hybrid:bm25-char+e5-base` | **44** | 36–52 | 67 | 54 | 97 | 37 | 53 | 3 | 30 |
| `hybrid:bm25-char+e5-large` | **46** | 38–54 | 70 | 56 | 97 | 43 | 53 | 7 | 30 |
| `hybrid:bm25-char+bge-m3` | **47** | 39–55 | 73 | 58 | 97 | 43 | 53 | 7 | 33 |

Per-variant columns are R@1 on 30 queries each.

### Arabic queries, Hebrew-only knowledge base (cross-lingual)

| Retriever | R@1 | 95% CI | R@5 | MRR@10 | MSA | Levantine | Gulf | Arabizi | Hebrew loanwords |
|---|---|---|---|---|---|---|---|---|---|
| `bm25-raw` | **0** | 0–0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `bm25-norm` | **0** | 0–0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `bm25-char` | **0** | 0–0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `minilm-l12` | **33** | 26–41 | 61 | 45 | 80 | 23 | 33 | 7 | 23 |
| `labse` | **44** | 36–52 | 64 | 52 | 87 | 47 | 43 | 20 | 23 |
| `e5-small` | **29** | 22–36 | 53 | 40 | 80 | 13 | 27 | 3 | 20 |
| `e5-base` | **23** | 16–29 | 56 | 37 | 77 | 10 | 17 | 3 | 7 |
| `e5-large` | **41** | 33–49 | 65 | 52 | 97 | 33 | 53 | 10 | 13 |
| `bge-m3` | **55** | 47–63 | 75 | 64 | 100 | 60 | 77 | 3 | 33 |
| `hybrid:bm25-char+e5-base` | **21** | 15–28 | 54 | 36 | 77 | 7 | 13 | 3 | 7 |
| `hybrid:bm25-char+e5-large` | **39** | 31–47 | 63 | 50 | 97 | 30 | 50 | 7 | 13 |
| `hybrid:bm25-char+bge-m3` | **53** | 46–61 | 73 | 63 | 100 | 57 | 73 | 3 | 33 |

Per-variant columns are R@1 on 30 queries each.
