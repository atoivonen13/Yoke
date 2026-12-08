"""Distributions of the eval context per object: detection count and time span.

The context is rebuilt exactly as the late-time eval builds it
(``plot_run_report.eval_context``): the realistic detections (upper limits
dropped) with phase <= ``--cutoff_days`` from the first detection, then the
trailing ``--window_days`` window ending at the last of them, then the
``--max_context_len`` cap. Two figures, one series per split:

  * ``context_counts``  fraction of objects per detection count; the hatched
    part of the top bin is the objects whose window held more than the cap
    (thinned to it). ``--min_context_detections`` marks the
    ``plot_run_report`` ``*_minctxN`` cut.
  * ``context_spans``  fraction of objects per ``--span_bin_hours`` bin of the
    span, the time from the first to the last context detection (the largest
    separation between two context points; 0 for a single detection, which
    lands in the first bin). It is the span of the context the model saw: the
    cap keeps the most recent detections, so an over-full window loses its
    oldest and its span shrinks. ``--min_context_span_hours`` marks the
    ``*_minspanXh`` cut.

No model / GPU needed. Run on the cluster from the KN_loderunner dir:

    python plot_context_counts.py                  # 500Mpc_25000, all splits
    python plot_context_counts.py --splits test --min_context_detections 6

Writes ``context_counts.{pdf,png}``, ``context_spans.{pdf,png}`` and
``context_counts.csv`` (one row per object: stem, split, count, uncapped window
count, span in hours) to ``--outdir``.
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from plot_run_report import (  # noqa: E402
    KN_DATA_DIR,
    LOOK,
    apply_style,
    category_ticks,
    color,
    eval_context,
    figsize,
    read_npz_stream,
    save,
    series_style,
    top_legend,
)
from pub_style import add_style_args  # noqa: E402

DATASET = "500Mpc_25000"
DEFAULT_GLOB = (f"{KN_DATA_DIR}/rubin_lsst_ztf_{DATASET}_dataset_same_seed/"
                "lc_*.npz")
DEFAULT_FILELIST_DIR = "/net/sescratch1/exempt/artimis/atoivonen/filelists"
SPLIT_LABELS = {"train": "Train", "val": "Validation", "test": "Test"}


def count_contexts(paths: dict, stems: list, cutoff_days: float,
                   window_days: float, max_context_len: int) -> pd.DataFrame:
    """Per-object context count, uncapped window count and span in hours.

    Objects with no npz in ``paths`` are skipped.
    """
    rows = []
    for i, stem in enumerate(stems):
        if stem not in paths:
            continue
        stream = read_npz_stream(paths[stem], True)
        ctx = eval_context(*stream, cutoff_days, window_days, max_context_len)
        full = eval_context(*stream, cutoff_days, window_days, np.iinfo(np.int32).max)
        rows.append({"stem": stem,
                     "count": 0 if ctx is None else len(ctx["phase"]),
                     "window": 0 if full is None else len(full["phase"]),
                     "span_hours": 0.0 if ctx is None else
                     24 * float(ctx["phase"][-1] - ctx["phase"][0])})
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1} / {len(stems)}", flush=True)
    return pd.DataFrame(rows, columns=["stem", "count", "window", "span_hours"])


def fig_counts(df: pd.DataFrame, splits: list, max_context_len: int,
               n_min: int, title: str | None) -> plt.Figure:
    """Fraction of objects per context count, one bar series per split."""
    fig, ax = plt.subplots(figsize=figsize("half_w", 2.6))
    x = np.arange(1, max(max_context_len, int(df["count"].max())) + 1)
    width = 0.8 / len(splits)
    handles, labels = [], []
    for i, split in enumerate(splits):
        d = df[df["split"] == split]
        frac = d["count"].value_counts().reindex(x, fill_value=0) / len(d)
        capped = (d["window"] > max_context_len).sum() / len(d)
        pos = x - 0.4 + width * (i + 0.5)
        h = ax.bar(pos, 100 * frac.to_numpy(), width, color=color(i), lw=0)
        # The over-full windows, drawn over the cap bin they were thinned into.
        if capped > 0:
            ax.bar(pos[x == max_context_len], 100 * capped, width, fill=False,
                   hatch="////", edgecolor=LOOK["ink"], lw=0)
        keep = (d["count"] >= n_min).mean()
        handles.append(h)
        labels.append(f"{SPLIT_LABELS.get(split, split)} ({len(d)}; "
                      f"{keep:.0%} $\\geq${n_min})")
    if (df["window"] > max_context_len).any():
        handles.append(plt.Rectangle((0, 0), 1, 1, fill=False, hatch="////",
                                     edgecolor=LOOK["ink"], lw=0))
        labels.append(f"Window over the cap of {max_context_len}")
    if n_min > 0:
        ax.axvline(n_min - 0.5, color=LOOK["muted"], ls="--", lw=LOOK["lw_thin"])
    ax.set_xticks(x)
    category_ticks(ax, "x")
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_xlabel("Detections in the context")
    ax.set_ylabel("Objects (%)")
    top_legend(fig, handles, labels, ncol=1, title=title)
    return fig


def fig_spans(df: pd.DataFrame, splits: list, max_hours: float, bin_hours: float,
              span_min: float, title: str | None) -> plt.Figure:
    """Fraction of objects per context-span bin, one step line per split."""
    fig, ax = plt.subplots(figsize=figsize("half_w", 2.6))
    top = max(max_hours, float(df["span_hours"].max()))
    edges = np.arange(0.0, top + bin_hours, bin_hours)
    handles, labels = [], []
    for i, split in enumerate(splits):
        d = df[df["split"] == split]
        # The last edge is inclusive, so a span of exactly ``top`` is counted.
        n, _ = np.histogram(d["span_hours"], edges)
        st = series_style(i)
        h = ax.stairs(100 * n / len(d), edges, color=st["color"], ls=st["ls"],
                      lw=LOOK["lw_thin"])
        handles.append(h)
        keep = (d["span_hours"] > span_min).mean()
        labels.append(f"{SPLIT_LABELS.get(split, split)} ({len(d)}; "
                      f"{keep:.0%} $>${span_min:g} h)")
    if span_min > 0:
        ax.axvline(span_min, color=LOOK["muted"], ls="--", lw=LOOK["lw_thin"])
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Context span, first to last detection (h)")
    ax.set_ylabel(f"Objects per {bin_hours:g} h (%)")
    top_legend(fig, handles, labels, ncol=1, title=title)
    return fig


def print_table(df: pd.DataFrame, splits: list, max_context_len: int) -> None:
    """Per split: count and span percentiles, fractions past cuts, fraction capped."""
    for split in splits:
        d = df[df["split"] == split]
        c, w, s = d["count"], d["window"], d["span_hours"]
        q = np.percentile(c, [5, 25, 50, 75, 95])
        print(f"{split}: {len(c)} objects; count mean {c.mean():.2f}, "
              f"pct 5/25/50/75/95 = {' / '.join(f'{v:g}' for v in q)}; "
              f"window over cap {(w > max_context_len).mean():.1%}")
        print("  >= n: " + ", ".join(f"{n}: {(c >= n).mean():.1%}"
                                     for n in range(2, max_context_len + 1)))
        q = np.percentile(s, [5, 25, 50, 75, 95])
        print(f"  span (h) mean {s.mean():.2f}, pct 5/25/50/75/95 = "
              f"{' / '.join(f'{v:.2f}' for v in q)}; single detection "
              f"{(c == 1).mean():.1%}")
        print("  > h: " + ", ".join(f"{h:g}: {(s > h).mean():.1%}"
                                    for h in (0.5, 1, 2, 3, 6, 12, 24)))


def main() -> None:
    """Rebuild every listed object's eval context and plot the count distribution."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--realistic_glob", default=DEFAULT_GLOB)
    p.add_argument("--filelist_dir", default=DEFAULT_FILELIST_DIR)
    p.add_argument("--split_prefix", default=f"kn_lsst_{DATASET}",
                   help="Lists are <filelist_dir>/<split_prefix>_<split>.txt.")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--cutoff_days", type=float, default=2.0,
                   help="The eval's late_time_cutoff_days.")
    p.add_argument("--window_days", type=float, default=2.0,
                   help="The checkpoint's context window.")
    p.add_argument("--max_context_len", type=int, default=12,
                   help="The checkpoint's context cap.")
    p.add_argument("--min_context_detections", type=int, default=4,
                   help="Marks this cut (0 = no marker).")
    p.add_argument("--min_context_span_hours", type=float, default=1.0,
                   help="Marks this span cut (0 = no marker).")
    p.add_argument("--span_bin_hours", type=float, default=1.0,
                   help="Bin width of the span histogram.")
    p.add_argument("--outdir", default=".")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--no_title", action="store_true")
    add_style_args(p)
    args = p.parse_args()

    apply_style(args.style, args.font_dir)
    paths = {os.path.splitext(os.path.basename(f))[0]: f
             for f in glob.glob(args.realistic_glob)}
    if not paths:
        raise SystemExit(f"no files match {args.realistic_glob!r}")
    print(f"{len(paths)} realistic light curves in {args.realistic_glob}")
    frames = []
    for split in args.splits:
        path = os.path.join(args.filelist_dir, f"{args.split_prefix}_{split}.txt")
        with open(path) as fh:
            stems = [line.strip() for line in fh if line.strip()]
        print(f"{split}: {len(stems)} stems in {path}", flush=True)
        d = count_contexts(paths, stems, args.cutoff_days, args.window_days,
                           args.max_context_len)
        if len(d) < len(stems):
            print(f"  {len(stems) - len(d)} stems have no realistic npz; skipped")
        frames.append(d.assign(split=split))
    df = pd.concat(frames, ignore_index=True)

    os.makedirs(args.outdir, exist_ok=True)
    df.to_csv(os.path.join(args.outdir, "context_counts.csv"), index=False)
    print_table(df, args.splits, args.max_context_len)
    title = None if args.no_title else (
        f"{DATASET if args.realistic_glob == DEFAULT_GLOB else 'Realistic set'}: "
        f"cutoff {args.cutoff_days:g} d, window {args.window_days:g} d, "
        f"cap {args.max_context_len}")
    save(fig_counts(df, args.splits, args.max_context_len,
                    args.min_context_detections, title),
         args.outdir, "context_counts", tuple(args.formats))
    # The span can reach the shorter of the window and the cutoff.
    max_hours = 24 * min(args.window_days, args.cutoff_days)
    save(fig_spans(df, args.splits, max_hours, args.span_bin_hours,
                   args.min_context_span_hours, title),
         args.outdir, "context_spans", tuple(args.formats))


if __name__ == "__main__":
    main()
