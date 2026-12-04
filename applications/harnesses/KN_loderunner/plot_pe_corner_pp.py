r"""Corner and PP plots of the PE posteriors written by ``forecast_pe_9band.py``.

Reads a finished ``forecast_pe_9band.py`` output directory: the posterior
samples of each object (``forecast_pe_<stem>_samples.npz``, one array per PE
input) and the truths in ``forecast_pe_summary.csv`` (the trigger time there is
already relative to each input's first event, as the samples are). Nothing is
re-run.

    python plot_pe_corner_pp.py --pe_dir out/forecast_pe50_cal

Writes, into ``--outdir`` (default: ``--pe_dir``):

- ``pe_pp_by_parameter.<fmt>``: one panel per parameter, one curve per input.
  The credible level of the truth is the fraction of posterior samples below
  it; a calibrated posterior gives uniform levels, so the curve (their
  empirical CDF over the objects) follows the diagonal. The shaded band is the
  pointwise 90% range of that CDF for uniform levels and this many objects.
  A curve above the diagonal at small levels means truths sit low in the
  posterior (it is biased high there); an S shape means it is too narrow.
- ``pe_pp_by_input.<fmt>``: one panel per input, every parameter overlaid,
  with the combined KS p-value (Fisher) in the title.
- ``pe_pp_summary.csv``: per input and parameter, the number of objects, the
  KS p-value of the credible levels against uniform, the 90% coverage (level
  within [0.05, 0.95]) and the mean level (0.5 = unbiased).
- ``corner/pe_corner_<stem>.<fmt>``: per object, 1D posteriors on the diagonal
  and 50% / 90% highest-density contours below it, one color per input, truth
  lines dashed. ``--corner_stems`` limits these; ``--no_corner`` skips them.
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy import stats
from scipy.ndimage import gaussian_filter

# Harness scripts are run directly, not installed: make this directory importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forecast_pe_9band import INPUT_LABELS, INPUTS  # noqa: E402
from pub_style import (  # noqa: E402
    add_style_args,
    pub_colors,
    pub_dpi,
    pub_fs,
    pub_size,
    rc_lw,
    style_colors,
    styled,
    use_pub_style,
)

# Short axis labels for the kn_sbi targets.
PARAM_LABELS = {
    "log10_mej_dyn": r"$\log_{10} M_{\rm dyn}$",
    "vej_dyn": r"$v_{\rm dyn}$",
    "log10_mej_wind": r"$\log_{10} M_{\rm wind}$",
    "vej_wind": r"$v_{\rm wind}$",
    "KNtheta": r"$\theta$",
    "luminosity_distance": r"$d_L$ [Mpc]",
    "redshift": r"$z$",
    "Ebv": r"$E(B-V)$",
    "kilonova_trigger_time": r"$t_{\rm trig}$ [d]",
}


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pe_dir", required=True,
                   help="forecast_pe_9band.py output directory.")
    p.add_argument("--outdir", default=None, help="Default: --pe_dir.")
    p.add_argument("--inputs", nargs="*", default=list(INPUTS), choices=INPUTS,
                   help="PE inputs to plot.")
    p.add_argument("--corner_stems", nargs="*", default=None,
                   help="Corner plots for these stems only (default: all).")
    p.add_argument("--no_corner", action="store_true",
                   help="Only the PP plots and summary.")
    p.add_argument("--bins", type=int, default=40,
                   help="Histogram bins per corner axis.")
    p.add_argument("--smooth", type=float, default=1.0,
                   help="Gaussian smoothing of the 2D corner histograms [bins].")
    p.add_argument("--format", default="png", choices=("png", "pdf"),
                   help="Plot file format.")
    add_style_args(p)
    return p.parse_args()


def load_runs(pe_dir: str, inputs: list) -> tuple:
    """Samples and truths per object and input.

    Returns:
        tuple: (parameter names, {stem: {input: samples [S, D]}},
        {stem: {input: truths [D]}}), stems in the summary's order.
    """
    summary = pd.read_csv(os.path.join(pe_dir, "forecast_pe_summary.csv"))
    samples, truths, names = {}, {}, None
    for stem in summary["stem"].drop_duplicates():
        path = os.path.join(pe_dir, f"forecast_pe_{stem}_samples.npz")
        if not os.path.exists(path):
            continue
        with np.load(path) as data:
            cols = [str(c) for c in data["target_columns"]]
            if names is None:
                names = cols
            elif cols != names:
                raise ValueError(f"{path}: target columns differ from the others")
            post = {inp: data[f"samples_{inp}"] for inp in inputs
                    if f"samples_{inp}" in data.files}
        rows = summary[summary["stem"] == stem]
        truth = {}
        for inp in post:
            t = rows[rows["input"] == inp].set_index("parameter")["truth"]
            truth[inp] = np.array([t.get(n, np.nan) for n in names], dtype=float)
        if post:
            samples[stem], truths[stem] = post, truth
    if names is None:
        raise SystemExit(f"no posterior samples in {pe_dir}")
    return names, samples, truths


def credible_levels(samples: dict, truths: dict, inputs: list, n_par: int) -> dict:
    """Fraction of posterior samples below the truth, [objects, D] per input.

    Only objects with this input are included; a NaN truth gives NaN.
    """
    levels = {}
    for inp in inputs:
        rows = [np.where(np.isfinite(truths[s][inp]),
                         np.mean(samples[s][inp] < truths[s][inp], axis=0), np.nan)
                for s in samples if inp in samples[s]]
        levels[inp] = np.array(rows).reshape(-1, n_par)
    return levels


def pp_band(n: int, x: np.ndarray, interval: float = 0.9) -> tuple:
    """Pointwise ``interval`` range of the empirical CDF of ``n`` uniform levels."""
    lo = stats.binom.ppf(0.5 - interval / 2, n, x) / n
    hi = stats.binom.ppf(0.5 + interval / 2, n, x) / n
    return lo, hi


def ecdf(levels: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Empirical CDF of ``levels`` (NaNs dropped) at ``x``."""
    v = np.sort(levels[np.isfinite(levels)])
    return np.searchsorted(v, x, side="right") / max(v.shape[0], 1)


def ks_p(levels: np.ndarray) -> float:
    """KS p-value of ``levels`` (NaNs dropped) against uniform on [0, 1]."""
    v = levels[np.isfinite(levels)]
    return float(stats.kstest(v, "uniform").pvalue) if v.shape[0] else np.nan


def plot_pp_by_parameter(levels: dict, names: list, inputs: list,
                         input_c: dict, line_c: str, outpath: str) -> None:
    """One PP panel per parameter, one curve per input."""
    x = np.linspace(0.0, 1.0, 201)
    n_cols = 3
    n_rows = int(np.ceil(len(names) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=pub_size((11, 11)),
                             sharex=True, sharey=True, layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for k, name in enumerate(names):
        ax = axes[k]
        n = max(int(np.isfinite(levels[inp][:, k]).sum()) for inp in inputs)
        lo, hi = pp_band(n, x)
        ax.fill_between(x, lo, hi, color=line_c, alpha=0.12, linewidth=0,
                        label="90% range if calibrated")
        ax.plot(x, x, c=line_c, lw=rc_lw(0.8), ls="--")
        for inp in inputs:
            ax.plot(x, ecdf(levels[inp][:, k], x), c=input_c[inp], lw=rc_lw(1.4),
                    label=INPUT_LABELS[inp])
        ax.set_title(f"{PARAM_LABELS.get(name, name)}  (N={n})",
                     fontsize=pub_fs(9, "axes.titlesize"))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center",
               ncols=min(len(labels), 3), fontsize=pub_fs(9))
    # An axes label, not supxlabel: constrained layout stacks the outside legend
    # below axes labels but overlaps it with a supxlabel.
    bottom = [ax for ax in axes[:len(names)] if ax.get_subplotspec().is_last_row()]
    bottom[len(bottom) // 2].set_xlabel("Credible level of the truth",
                                        fontsize=pub_fs(11, "axes.labelsize"))
    fig.supylabel("Fraction of objects", fontsize=pub_fs(11, "axes.labelsize"))
    fig.savefig(outpath, dpi=pub_dpi(130))
    plt.close(fig)


def plot_pp_by_input(levels: dict, names: list, inputs: list,
                     line_c: str, outpath: str) -> None:
    """One PP panel per input, every parameter overlaid."""
    x = np.linspace(0.0, 1.0, 201)
    # More parameters than style colors: repeat the colors with another dash.
    n_c = len(style_colors())
    param_c = [style_colors()[k % n_c] for k in range(len(names))]
    param_ls = [("-", "--", ":")[(k // n_c) % 3] for k in range(len(names))]
    n_cols = min(len(inputs), 2)
    n_rows = int(np.ceil(len(inputs) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=pub_size((9, 4.5 * n_rows)),
                             sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    for ax in axes.ravel()[len(inputs):]:
        ax.set_visible(False)
    for ax, inp in zip(axes.ravel(), inputs):
        n = int(np.isfinite(levels[inp]).sum(axis=0).max())
        lo, hi = pp_band(n, x)
        ax.fill_between(x, lo, hi, color=line_c, alpha=0.12, linewidth=0)
        ax.plot(x, x, c=line_c, lw=rc_lw(0.8), ls="--")
        p_vals = []
        for k, name in enumerate(names):
            ax.plot(x, ecdf(levels[inp][:, k], x), c=param_c[k], ls=param_ls[k],
                    lw=rc_lw(1.2), label=PARAM_LABELS.get(name, name))
            p_vals.append(ks_p(levels[inp][:, k]))
        p_vals = [p for p in p_vals if np.isfinite(p)]
        combined = stats.combine_pvalues(p_vals).pvalue if p_vals else np.nan
        ax.set_title(INPUT_LABELS[inp], fontsize=pub_fs(9, "axes.titlesize"))
        ax.text(0.97, 0.03, f"combined KS p = {combined:.2g}", ha="right",
                va="bottom", transform=ax.transAxes, fontsize=pub_fs(8))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Credible level", fontsize=pub_fs(10, "axes.labelsize"))
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("Fraction of objects", fontsize=pub_fs(10, "axes.labelsize"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center",
               ncols=min(len(labels), 5), fontsize=pub_fs(9))
    fig.savefig(outpath, dpi=pub_dpi(130))
    plt.close(fig)


def write_pp_summary(levels: dict, names: list, inputs: list, outpath: str) -> None:
    """KS p-value, 90% coverage and mean credible level per input and parameter."""
    with open(outpath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["input", "parameter", "n", "ks_p", "coverage_90", "mean_level"])
        for inp in inputs:
            for k, name in enumerate(names):
                v = levels[inp][:, k]
                v = v[np.isfinite(v)]
                if not v.shape[0]:
                    continue
                cov = np.mean((v >= 0.05) & (v <= 0.95))
                w.writerow([inp, name, v.shape[0], f"{ks_p(v):.4g}", f"{cov:.4f}",
                            f"{v.mean():.4f}"])


def hpd_levels(h: np.ndarray, masses: tuple) -> list:
    """Density thresholds of ``h`` enclosing each of ``masses`` (ascending)."""
    flat = np.sort(h.ravel())[::-1]
    cum = np.cumsum(flat)
    cum /= cum[-1]
    levels = [flat[min(np.searchsorted(cum, m), flat.shape[0] - 1)] for m in masses]
    # contour needs strictly increasing levels: the larger mass has the lower one.
    return sorted(set(levels))


def plot_corner(post: dict, truth: dict, names: list, stem: str, input_c: dict,
                line_c: str, args: argparse.Namespace, outpath: str) -> None:
    """Corner plot of one object's posteriors, one color per input."""
    n = len(names)
    # One truth per axis: the context input's (the trigger time is relative to
    # the first context event for every input when the context has ZTF points).
    ref = truth.get("context", next(iter(truth.values())))
    ranges = []
    for k in range(n):
        v = np.concatenate([s[:, k] for s in post.values()])
        lo, hi = np.percentile(v, [0.5, 99.5])
        if np.isfinite(ref[k]):
            lo, hi = min(lo, ref[k]), max(hi, ref[k])
        pad = 0.03 * (hi - lo) if hi > lo else 0.5
        ranges.append((lo - pad, hi + pad))

    fig, axes = plt.subplots(n, n, figsize=pub_size((12, 12)), layout="constrained")
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                bins = np.linspace(*ranges[i], args.bins + 1)
                for inp, s in post.items():
                    ax.hist(s[:, i], bins=bins, density=True, histtype="step",
                            color=input_c[inp], lw=rc_lw(1.0),
                            label=INPUT_LABELS[inp])
                ax.set_yticks([])
            else:
                bx = np.linspace(*ranges[j], args.bins + 1)
                by = np.linspace(*ranges[i], args.bins + 1)
                cx, cy = 0.5 * (bx[1:] + bx[:-1]), 0.5 * (by[1:] + by[:-1])
                for inp, s in post.items():
                    h, _, _ = np.histogram2d(s[:, j], s[:, i], bins=(bx, by))
                    if args.smooth > 0:
                        h = gaussian_filter(h, args.smooth)
                    if h.sum() <= 0:
                        continue
                    lv = hpd_levels(h, (0.5, 0.9))
                    if len(lv) < 1 or lv[-1] <= 0:
                        continue
                    ax.contour(cx, cy, h.T, levels=lv, colors=[input_c[inp]],
                               linewidths=rc_lw(0.8))
                if np.isfinite(ref[i]):
                    ax.axhline(ref[i], c=line_c, lw=rc_lw(0.7), ls="--")
                ax.set_ylim(*ranges[i])
            if np.isfinite(ref[j]):
                ax.axvline(ref[j], c=line_c, lw=rc_lw(0.7), ls="--",
                           label="truth" if i == j else None)
            ax.set_xlim(*ranges[j])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            if i != j:
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.tick_params(labelsize=pub_fs(6, "xtick.labelsize"),
                           labelrotation=45)
            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(PARAM_LABELS.get(names[j], names[j]),
                              fontsize=pub_fs(8, "axes.labelsize"))
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(PARAM_LABELS.get(names[i], names[i]),
                              fontsize=pub_fs(8, "axes.labelsize"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98),
               fontsize=pub_fs(9), title=stem, title_fontsize=pub_fs(10))
    fig.savefig(outpath, dpi=pub_dpi(130))
    plt.close(fig)


def main() -> None:
    """PP plots and summary over all objects, then one corner plot per object."""
    args = get_args()
    use_pub_style(args.style, args.font_dir)
    outdir = args.outdir or args.pe_dir
    os.makedirs(outdir, exist_ok=True)
    line_c = style_colors()[6] if styled() else "k"  # black slot of the style
    input_c = dict(zip(INPUTS, pub_colors(
        ("tab:blue", "tab:orange", "tab:red", "tab:green")
    )))

    names, samples, truths = load_runs(args.pe_dir, args.inputs)
    inputs = [inp for inp in args.inputs if any(inp in p for p in samples.values())]
    print(f"{len(samples)} objects, inputs {inputs}, parameters {names}")
    levels = credible_levels(samples, truths, inputs, len(names))

    plot_pp_by_parameter(levels, names, inputs, input_c, line_c,
                         os.path.join(outdir, f"pe_pp_by_parameter.{args.format}"))
    plot_pp_by_input(levels, names, inputs, line_c,
                     os.path.join(outdir, f"pe_pp_by_input.{args.format}"))
    write_pp_summary(levels, names, inputs, os.path.join(outdir, "pe_pp_summary.csv"))
    print(f"wrote the PP plots and pe_pp_summary.csv in {outdir}")

    if args.no_corner:
        return
    corner_dir = os.path.join(outdir, "corner")
    os.makedirs(corner_dir, exist_ok=True)
    stems = args.corner_stems or list(samples)
    for stem in stems:
        if stem not in samples:
            print(f"{stem}: no posterior samples, no corner plot")
            continue
        plot_corner(samples[stem], truths[stem], names, stem, input_c, line_c, args,
                    os.path.join(corner_dir, f"pe_corner_{stem}.{args.format}"))
    print(f"wrote {len(stems)} corner plots in {corner_dir}")


if __name__ == "__main__":
    main()
