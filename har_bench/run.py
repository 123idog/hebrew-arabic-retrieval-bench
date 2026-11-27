"""Run the benchmark: every retriever on every track, scored per query variant.

python -m har_bench.run                       # lexical baselines only (seconds, no downloads)
python -m har_bench.run --models all          # + local ONNX models (downloads ~8 GB once)
python -m har_bench.run --models e5-base,openai-3-small
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

from .data import TRACKS, load_corpus, load_queries, track_data
from .encoders import API_MODELS, ONNX_MODELS, ApiEncoder, OnnxEncoder
from .metrics import rank_of, summarize
from .retrievers import Dense, Hybrid, bm25_char, bm25_norm, bm25_raw

LEXICAL = ("bm25-raw", "bm25-norm", "bm25-char")


def build(names: list[str]):
    """Retriever factories, keyed by name. Encoders are shared across tracks."""
    encoders: dict[str, object] = {}
    lexical = {"bm25-raw": bm25_raw, "bm25-norm": bm25_norm, "bm25-char": bm25_char}
    out = {}
    for name in names:
        if name in lexical:
            out[name] = lexical[name]
        elif name in ONNX_MODELS:
            encoders[name] = OnnxEncoder(ONNX_MODELS[name])
            out[name] = lambda n=name: Dense(n, encoders[n])
        elif name in API_MODELS:
            enc = ApiEncoder(API_MODELS[name])
            if not enc.available:
                print(f"skip {name}: {API_MODELS[name].key_env} not set", file=sys.stderr)
                continue
            encoders[name] = enc
            out[name] = lambda n=name: Dense(n, encoders[n])
        elif name.startswith("hybrid:"):
            parts = name.split(":", 1)[1].split("+")
            sub = build(parts)
            if len(sub) == len(parts):
                out[name] = lambda n=name, s=sub: Hybrid(n, [f() for f in s.values()])
        else:
            raise SystemExit(f"unknown retriever: {name}")
    return out


def evaluate(factories, tracks, docs, queries):
    results = []
    for tname in tracks:
        track = TRACKS[tname]
        ids, passages, qs = track_data(track, docs, queries)
        gold = {d: i for i, d in enumerate(ids)}
        for rname, make in factories.items():
            r = make()
            t0 = time.perf_counter()
            r.index(passages)
            rankings = r.rank([q.text for q in qs])
            elapsed = time.perf_counter() - t0
            per_query = []
            by_variant = defaultdict(list)
            for q, ranking in zip(qs, rankings, strict=True):
                rk = rank_of(ranking, gold[q.doc])
                top = ids[ranking[0]] if ranking else None
                per_query.append({"id": q.id, "rank": rk, "top1": top})
                by_variant[q.variant].append(rk)
            all_ranks = [p["rank"] for p in per_query]
            results.append(
                {
                    "track": tname,
                    "retriever": rname,
                    "overall": summarize(all_ranks),
                    "by_variant": {v: summarize(rs) for v, rs in by_variant.items()},
                    "seconds": round(elapsed, 2),
                    "queries": per_query,
                }
            )
            s = results[-1]["overall"]
            print(
                f"{tname:6} {rname:28} R@1 {s['recall@1']:.3f}  R@5 {s['recall@5']:.3f}  "
                f"MRR {s['mrr@10']:.3f}  ({elapsed:.1f}s)",
                flush=True,
            )
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma list, or 'all' for every local model")
    ap.add_argument(
        "--hybrid", default="", help="comma list of a+b fusions, e.g. bm25-char+e5-base"
    )
    ap.add_argument("--tracks", default=",".join(TRACKS))
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument(
        "--min-recall1",
        type=float,
        default=None,
        help="fail if a lexical baseline's same-language R@1 drops below this (CI gate)",
    )
    args = ap.parse_args(argv)

    names = list(LEXICAL)
    if args.models == "all":
        names += list(ONNX_MODELS)
    elif args.models:
        names += [m for m in args.models.split(",") if m]
    names += [f"hybrid:{h}" for h in args.hybrid.split(",") if h]

    docs, queries = load_corpus(), load_queries()
    results = evaluate(build(names), args.tracks.split(","), docs, queries)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "date": date.today().isoformat(),
        "docs": len(docs),
        "queries": len(queries),
        "python": platform.python_version(),
        "machine": platform.processor() or platform.machine(),
    }
    out.write_text(
        json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {out}")

    if args.min_recall1 is not None:
        low = [
            r
            for r in results
            if r["retriever"] in LEXICAL
            and TRACKS[r["track"]].corpus_lang == TRACKS[r["track"]].query_lang
            and r["overall"]["recall@1"] < args.min_recall1
        ]
        for r in low:
            print(f"FAIL {r['track']} {r['retriever']} R@1 {r['overall']['recall@1']:.3f}")
        return 1 if low else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
