r"""Forecast a kilonova from its first days and plot it against the uniform truth.

``infer_9band.py`` forecasts forward from the LAST observation of a light curve.
This script instead reproduces the eval's forecast (``eval_object`` in
``eval_dense_latetime_9band.py``, the code the studies are scored with): phase 0
is the first realistic detection, the model sees only the realistic detections
with phase <= ``--context_days``, and forecasts every band out to phase
``--horizon_days``. Each object's plot overlays the noise-free uniform-grid
truth (the same object in the uniform set, paired by file stem), and the
uniform RMSE over the forecast window is printed and written to a summary CSV.

    python forecast_early_9band.py --ckpt model/study221_inference.pth \
        --realistic_glob "$REAL_DIR/lc_*.npz" --uniform_glob "$UNI_DIR/lc_*.npz" \
        --n_curves 3 --outdir out

The uniform grid also sets the forecast curve's extent (out to its last point
inside the horizon), so objects without a uniform file are skipped.
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from yoke.datasets.kilonova_dataset import load_or_compute_band_normalization

# Harness scripts are run directly, not installed: make this directory importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_dense_latetime_9band import (  # noqa: E402
    BAND_COLORS,
    BAND_NAMES,
    DROP_UPPER_LIMITS,
    ERROR_COL,
    N_BANDS,
    VALUE_COL,
    _stem_to_path,
    eval_object,
    load_interval_calibration,
    read_merged_stream,
)
from plot_pred_diagnostics_9band import load_9band_model  # noqa: E402
from pub_style import (  # noqa: E402
    add_style_args,
    pub_band_colors,
    pub_dpi,
    pub_fs,
    pub_size,
    pub_title,
    rc_lw,
    rc_ms,
    style_colors,
    styled,
    use_pub_style,
)


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", required=True, help="Model checkpoint (.pth).")
    p.add_argument("--realistic_glob", required=True,
                   help="Realistic light curves (the model's context).")
    p.add_argument("--uniform_glob", required=True,
                   help="Uniform-grid truth for the same objects (paired by stem).")
    p.add_argument("--context_days", type=float, default=2.0,
                   help="Context = realistic detections with phase <= this.")
    p.add_argument("--horizon_days", type=float, default=10.0,
                   help="Forecast out to this phase.")
    p.add_argument("--n_curves", type=int, default=3,
                   help="Objects to forecast (first N stems in sorted order).")
    p.add_argument("--stems", nargs="*", default=None,
                   help="Forecast these stems (e.g. lc_00001) instead of the "
                   "first --n_curves.")
    p.add_argument("--plot_interval", type=float, default=0.9,
                   help="Central interval shaded around the median forecast.")
    p.add_argument("--calibration", default=None,
                   help="Optional per-band interval calibration JSON "
                   "(calibrate_intervals.py); replaces --plot_interval.")
    p.add_argument("--norm_stats_path", default=None,
                   help="Default: the checkpoint's (resolved next to --ckpt).")
    p.add_argument("--outdir", default=".")
    p.add_argument("--format", default="png", choices=("png", "pdf"),
                   help="Plot file format.")
    add_style_args(p)
    return p.parse_args()


def uniform_rmse(result: dict) -> tuple:
    """Overall and per-band uniform-truth RMSE over the forecast window."""
    us = result["uniform_scored"]
    if us is None:
        return np.nan, np.full(N_BANDS, np.nan)
    err = us["pred_mag"] - us["true_mag"]
    per_band = np.array([
        np.sqrt(np.mean(err[us["band"] == b] ** 2))
        if np.any(us["band"] == b) else np.nan
        for b in range(N_BANDS)
    ])
    return float(np.sqrt(np.mean(err ** 2))), per_band


def plot_forecast(result: dict, stem: str, rmse: tuple,
                  args: argparse.Namespace, outpath: str) -> None:
    """3x3 grid: context, median forecast and interval, uniform truth per band."""
    colors = pub_band_colors(BAND_COLORS)
    truth_c = style_colors()[6] if styled() else "k"  # black slot of the style
    fig, axes = plt.subplots(
        3, 3, figsize=pub_size((13, 10)), sharex=True, layout="constrained"
    )
    r_ph, r_v, r_b = result["real"]
    u_ph, u_v, u_b = result["uniform"]
    phase = result["curve_phase"]
    for b, ax in enumerate(axes.ravel()):
        um = (u_b == b) & (u_ph >= 0) & (u_ph <= args.horizon_days)
        order = np.argsort(u_ph[um])
        ax.plot(u_ph[um][order], u_v[um][order], c=truth_c, lw=rc_lw(1.0),
                ls="--", label="uniform truth")
        lo, hi = result["curve_low_mag"][:, b], result["curve_high_mag"][:, b]
        if np.any(np.abs(hi - lo) > 1e-6):  # zero width for a point head
            ax.fill_between(phase, lo, hi, color=colors[b], alpha=0.25,
                            linewidth=0, label=result["interval_label"])
        ax.plot(phase, result["curve_mag"][:, b], c=colors[b], lw=rc_lw(1.6),
                label="forecast (median)")
        rm = r_b == b
        ax.plot(r_ph[rm], r_v[rm], ls="none", marker="o", ms=rc_ms(5),
                c=colors[b], mec=truth_c, mew=rc_lw(0.5), label="context")
        ax.axvline(args.context_days, c=truth_c, lw=rc_lw(0.8), ls=":")
        ax.invert_yaxis()  # magnitudes: brighter is smaller
        ax.set_xlim(0.0, args.horizon_days)
        rmse_b = rmse[1][b]
        ax.set_title(BAND_NAMES[b] + ("" if np.isnan(rmse_b)
                                      else f"  (RMSE {rmse_b:.2f})"),
                     fontsize=pub_fs(9, "axes.titlesize"))
    # One legend for the grid, from the band with the most entries (a band
    # without context points has no "context" entry).
    handles, labels = max(
        (ax.get_legend_handles_labels() for ax in axes.ravel()),
        key=lambda hl: len(hl[0]),
    )
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels),
               fontsize=pub_fs(9))
    fig.suptitle(pub_title(
        f"{stem}: forecast from phase <= {args.context_days:g} d to "
        f"{args.horizon_days:g} d, uniform RMSE {rmse[0]:.3f} mag"
    ), fontsize=pub_fs(12, "axes.titlesize"))
    # An axes label, not supxlabel: constrained layout stacks the outside legend
    # below axes labels but overlaps it with a supxlabel.
    axes[-1, 1].set_xlabel("Phase from first detection [days]",
                           fontsize=pub_fs(11, "axes.labelsize"))
    fig.supylabel("Magnitude", fontsize=pub_fs(11, "axes.labelsize"))
    fig.savefig(outpath, dpi=pub_dpi(130))
    plt.close(fig)


def save_curve_csv(result: dict, outpath: str) -> None:
    """Forecast curve: phase, lead time and median/low/high magnitude per band."""
    lead = result["curve_phase"] - (result["last_real_t"] - result["t0"])
    header = ["phase_days", "lead_time_days"] + [
        f"{name}_{kind}" for name in BAND_NAMES for kind in ("mag", "low", "high")
    ]
    with open(outpath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i in range(lead.shape[0]):
            row = [f"{result['curve_phase'][i]:.4f}", f"{lead[i]:.4f}"]
            for b in range(N_BANDS):
                row += [f"{result[k][i, b]:.4f}" for k in
                        ("curve_mag", "curve_low_mag", "curve_high_mag")]
            w.writerow(row)


def main() -> None:
    """Forecast each selected object and write its plot and CSVs."""
    args = get_args()
    use_pub_style(args.style, args.font_dir)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model, _ctx_len, _n_bands, window_days, max_len = load_9band_model(
        args.ckpt, device
    )
    if window_days is None:
        raise ValueError("Needs a time-window checkpoint (context_window_days set).")
    means, stds = load_or_compute_band_normalization(
        stats_path=args.norm_stats_path or model.norm_stats_path,
        band_keys=model.band_keys,
        value_col=VALUE_COL,
        error_col=ERROR_COL,
        drop_upper_limits=DROP_UPPER_LIMITS,
    )
    means = np.asarray(means, dtype=np.float32)
    stds = np.asarray(stds, dtype=np.float32)
    calibration = (
        load_interval_calibration(args.calibration) if args.calibration else None
    )

    real_map = _stem_to_path(args.realistic_glob)
    uniform_map = _stem_to_path(args.uniform_glob)
    paired = sorted(set(real_map) & set(uniform_map))
    print(f"realistic files {len(real_map)}, uniform files {len(uniform_map)}, "
          f"paired {len(paired)}")
    if args.stems:
        missing = [s for s in args.stems if s not in paired]
        if missing:
            raise SystemExit(f"no realistic + uniform pair for: {missing}")
        stems = args.stems
    else:
        stems = paired[: args.n_curves]

    summary = []
    for stem in stems:
        real = read_merged_stream(real_map[stem], DROP_UPPER_LIMITS)
        uniform = read_merged_stream(uniform_map[stem], DROP_UPPER_LIMITS)
        # The uniform grid stands in for the dense truth eval_object scores: it
        # fixes the forecast curve's extent (to the horizon) and the RMSE.
        result = eval_object(
            real, uniform, model, device, means, stds,
            context_window_days=window_days,
            max_context_len=max_len,
            late_time_cutoff_days=args.context_days,
            late_time_max_days=args.horizon_days,
            uniform_stream=uniform,
            plot_interval=args.plot_interval,
            interval_calibration=calibration,
        )
        if result is None:
            print(f"{stem}: skipped (no detection by phase {args.context_days:g} d "
                  "or no uniform truth after it)")
            continue
        rmse = uniform_rmse(result)
        n_ctx = result["real"][0].shape[0]
        last_ctx = result["last_real_t"] - result["t0"]
        base = os.path.join(args.outdir, f"forecast_early_{stem}")
        plot_forecast(result, stem, rmse, args, f"{base}.{args.format}")
        save_curve_csv(result, f"{base}.csv")
        print(f"{stem}: {n_ctx} context points (last at phase {last_ctx:.2f} d), "
              f"uniform RMSE {rmse[0]:.3f} mag -> {base}.{args.format}")
        summary.append([stem, n_ctx, f"{last_ctx:.4f}", f"{rmse[0]:.4f}"]
                       + [f"{v:.4f}" for v in rmse[1]])

    out = os.path.join(args.outdir, "forecast_early_summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "n_context", "last_context_phase_days",
                    "uniform_rmse"] + [f"uniform_rmse_{n}" for n in BAND_NAMES])
        w.writerows(summary)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
