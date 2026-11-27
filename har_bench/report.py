"""Turn results.json into RESULTS.md and two charts.

python -m har_bench.report results/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import AR_VARIANTS, HE_VARIANTS, TRACKS

VARIANT_LABEL = {
    "he_formal": "formal",
    "he_colloquial": "colloquial",
    "he_typo": "typos",
    "he_codeswitch": "English slang",
    "ar_msa": "MSA",
    "ar_levantine": "Levantine",
    "ar_gulf": "Gulf",
    "ar_arabizi": "Arabizi",
    "ar_hebrew_mix": "Hebrew loanwords",
}
SHORT = {"he": "Hebrew → Hebrew KB", "ar": "Arabic → Arabic KB", "ar-he": "Arabic → Hebrew-only KB"}
INK, MUTED, BAR = "#1f2328", "#6e7781", "#2f6fbd"


def _pct(x: float) -> str:
    return f"{100 * x:.0f}"


def tables(data: dict) -> str:
    res = data["results"]
    order = sorted(
        {r["retriever"] for r in res}, key=lambda n: [r["retriever"] for r in res].index(n)
    )
    lines = [
        f"Generated {data['meta']['date']} · {data['meta']['docs']} passages · "
        f"{data['meta']['queries']} queries · numbers are % of queries\n"
    ]
    for tname, track in TRACKS.items():
        rows = [r for r in res if r["track"] == tname]
        if not rows:
            continue
        variants = HE_VARIANTS if track.query_lang == "he" else AR_VARIANTS
        head = ["Retriever", "R@1", "95% CI", "R@5", "MRR@10"] + [
            VARIANT_LABEL[v] for v in variants
        ]
        lines += [
            f"### {track.description}\n",
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
        ]
        for name in order:
            r = next((x for x in rows if x["retriever"] == name), None)
            if not r:
                continue
            o = r["overall"]
            ci = f"{_pct(o['recall@1_ci'][0])}–{_pct(o['recall@1_ci'][1])}"
            cells = [
                f"`{name}`",
                f"**{_pct(o['recall@1'])}**",
                ci,
                _pct(o["recall@5"]),
                _pct(o["mrr@10"]),
            ]
            cells += [_pct(r["by_variant"][v]["recall@1"]) for v in variants]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("\nPer-variant columns are R@1 on 30 queries each.\n")
    return "\n".join(lines)


def charts(data: dict, outdir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "text.color": INK,
        }
    )
    outdir.mkdir(parents=True, exist_ok=True)
    res = data["results"]
    paths = []

    # 1. Overall R@1 per track, horizontal bars with bootstrap CI whiskers.
    tracks = [t for t in TRACKS if any(r["track"] == t for r in res)]
    fig, axes = plt.subplots(
        1, len(tracks), figsize=(4.2 * len(tracks), 0.42 * 12 + 1), sharey=True
    )
    axes = np.atleast_1d(axes)
    names = list(dict.fromkeys(r["retriever"] for r in res))
    for ax, t in zip(axes, tracks, strict=True):
        rows = {r["retriever"]: r["overall"] for r in res if r["track"] == t}
        y = np.arange(len(names))
        vals = np.array([rows[n]["recall@1"] if n in rows else np.nan for n in names])
        lo = np.array([rows[n]["recall@1_ci"][0] if n in rows else np.nan for n in names])
        hi = np.array([rows[n]["recall@1_ci"][1] if n in rows else np.nan for n in names])
        ax.barh(y, vals, height=0.62, color=BAR)
        ax.errorbar(
            vals, y, xerr=[vals - lo, hi - vals], fmt="none", ecolor=INK, elinewidth=1, capsize=2
        )
        for yi, v, h in zip(y, vals, hi, strict=True):
            if not np.isnan(v):
                ax.text(min(h, 1) + 0.02, yi, _pct(v), va="center", fontsize=8, color=INK)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="x", color="#d0d7de", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(SHORT[t], fontsize=10, loc="left")
    fig.suptitle(
        "Recall@1: right passage ranked first (whiskers = 95% bootstrap CI)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    p = outdir / "recall_at_1.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # 2. Heatmap: retriever x query variant (same-language tracks).
    cols = [("he", v) for v in HE_VARIANTS] + [("ar", v) for v in AR_VARIANTS]
    grid = np.full((len(names), len(cols)), np.nan)
    for i, n in enumerate(names):
        for j, (t, v) in enumerate(cols):
            r = next((x for x in res if x["track"] == t and x["retriever"] == n), None)
            if r:
                grid[i, j] = r["by_variant"][v]["recall@1"]
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2.5, 0.42 * len(names) + 1.6))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(cols)):
            if not np.isnan(grid[i, j]):
                ax.text(
                    j,
                    i,
                    _pct(grid[i, j]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if grid[i, j] > 0.6 else INK,
                )
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(
        range(len(cols)),
        [("HE " if t == "he" else "AR ") + VARIANT_LABEL[v] for t, v in cols],
        rotation=35,
        ha="right",
    )
    ax.axvline(len(HE_VARIANTS) - 0.5, color="white", linewidth=3)
    ax.set_title("Recall@1 by query style (30 queries per cell)", loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    p = outdir / "by_variant.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="results/results.json")
    args = ap.parse_args(argv)
    path = Path(args.results)
    data = json.loads(path.read_text(encoding="utf-8"))
    md = path.parent / "RESULTS.md"
    md.write_text("# Results\n\n" + tables(data), encoding="utf-8")
    for p in charts(data, path.parent / "charts"):
        print(f"wrote {p}")
    print(f"wrote {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
