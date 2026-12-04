r"""Forecast a kilonova from its first days, then estimate its parameters.

Chains the 9-band forecaster with the kn_sbi parameter-estimation (PE) model of
kilonova-foundation-model. The forecaster sees the realistic detections with
phase <= ``--context_days`` (exactly as in ``forecast_early_9band.py``) and
forecasts out to ``--horizon_days``; the forecast ZTF g/r/i points are appended
to the observed ZTF context as synthetic photometry, kn_sbi's own preprocessing
(12 h per-filter merge, 15 d window) turns the light curve into a PE event file,
and the PE flow samples the parameter posterior. Each object gets up to four:

* ``context``:  the observed ZTF detections with phase <= ``--context_days``;
* ``forecast``: the context plus the forecast median ZTF points, each with the
  forecast's 1-sigma as its error;
* ``draws``:    the posterior averaged over ``--pe_draws`` light curves drawn
  from the forecast distribution (below; ``--pe_draws 0`` skips it);
* ``observed``: every observed ZTF detection with phase <= ``--horizon_days``,
  i.e. what waiting for the data would give (the reference).

and the injected truth from the file's ``injection_parameters``.

    python forecast_pe_9band.py --ckpt model/study221_inference.pth \
        --pe_run_dir "$PE_RUN" --kn_sbi_root ../kilonova-foundation-model \
        --realistic_glob "$REAL_DIR/lc_*.npz" --uniform_glob "$UNI_DIR/lc_*.npz" \
        --n_curves 3 --outdir out

``--pe_run_dir`` is a kn_sbi training run directory (``config_resolved.yaml``,
``artifacts/`` and ``best.pt``).

Forecast points. ``--forecast_times survey`` (default) forecasts at the object's
own future ZTF epochs in the realistic file, detections and non-detections
alike, and keeps a point only where the forecast median is brighter than that
epoch's limit (a non-detection's limiting magnitude, else ``--limit_mag``). The
PE model then sees what the survey would have detected, at the survey's
cadence, so ``forecast`` and ``observed`` differ only by forecast-vs-true
magnitudes. ``--forecast_times grid`` (for objects without a known schedule)
uses every ``--grid_cadence_days`` per band with the ``--limit_mag`` limits.
A forecast point's magnitude error is the forecast's 1-sigma half-width (the
central interval's half-width over its Gaussian z) in quadrature with
``--sigma_floor``. The PE model was trained on survey errors (hundredths to
tenths of a mag), so it reads a ~1 mag error as an unfamiliar feature value,
not as uncertainty: widening the errors does not widen its posterior.

Forecast draws. ``draws`` propagates the forecast uncertainty by
marginalising instead: p(theta | context) = E over forecast light curves of
p(theta | context, forecast curve). Each draw is a two-piece normal through the
forecast median and its outer quantiles (so it reproduces both), with the
standard-normal deviate shared by every point of a band (``--draw_correlation
band``, the default: the forecast errors are mostly a whole-curve level
offset), by the whole object (``object``) or independent per point
(``point``). The drawn light curve is then observed with survey noise, in
flux: a constant sky error that makes the epoch's limit 5 sigma, in quadrature
with ``--sigma_floor``; a point is kept if its noisy flux reaches 5 sigma, and
its photometric error (0.217 mag at the limit, down to the floor) is the error
passed to the PE model, so the forecast spread enters only through the spread
of the draws. Each draw is preprocessed and
sampled like the other inputs, ``--pe_samples / --pe_draws`` samples each, and
the samples are pooled.

PE caveats. The PE model is ZTF-only, so the LSST forecast is not used. Its
training encoding saturates at magnitude 20 (kn_sbi clips the flux
``10**(-0.4 m)`` at 1e-8), so a fainter point carries its time and band but no
brightness. Event files are thinned to ``--pe_max_events`` (14, the simulated
KN maximum, as kn_sbi does for real ZTF).
"""

import argparse
import csv
import json
import math
import os
import sys
import zlib
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from yoke.datasets.kilonova_dataset import load_or_compute_band_normalization

# Harness scripts are run directly, not installed: make this directory importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_dense_latetime_9band import (  # noqa: E402
    BAND_COLORS,
    BAND_NAMES,
    DROP_UPPER_LIMITS,
    ERROR_COL,
    VALUE_COL,
    _stem_to_path,
    eval_object,
    load_interval_calibration,
    read_merged_stream,
)
from forecast_early_9band import uniform_rmse  # noqa: E402
from plot_pred_diagnostics_9band import load_9band_model  # noqa: E402
from pub_style import (  # noqa: E402
    add_style_args,
    pub_band_colors,
    pub_colors,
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

# The PE model's bands: our band indices 0..2, ZTF fid 1..3.
ZTF_KEYS = ("arr_ztfg", "arr_ztfr", "arr_ztfi")
N_ZTF = len(ZTF_KEYS)
# Nominal ZTF 30 s 5-sigma depths (g, r, i; Bellm et al. 2019).
DEFAULT_LIMIT_MAG = (20.8, 20.6, 19.9)
INPUTS = ("context", "forecast", "draws", "observed")
INPUT_LABELS = {
    "context": "context only",
    "forecast": "context + forecast median",
    "draws": "context + forecast draws",
    "observed": "observed to horizon",
}
TRIGGER_TIME = "kilonova_trigger_time"
# Magnitude error of a 5-sigma detection: 2.5 / ln(10) / 5.
SIGMA_AT_LIMIT = 2.5 / np.log(10.0) / 5.0


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", required=True, help="Forecaster checkpoint (.pth).")
    p.add_argument("--pe_run_dir", required=True,
                   help="kn_sbi PE run directory (config_resolved.yaml, "
                   "artifacts/, best.pt).")
    p.add_argument("--kn_sbi_root", default=os.environ.get("KN_SBI_ROOT"),
                   help="kilonova-foundation-model checkout, if kn_sbi is not "
                   "installed (default: $KN_SBI_ROOT).")
    p.add_argument("--realistic_glob", required=True,
                   help="Realistic light curves (the context and the ZTF epochs).")
    p.add_argument("--uniform_glob", required=True,
                   help="Uniform-grid truth for the same objects (paired by stem).")
    p.add_argument("--context_days", type=float, default=2.0,
                   help="Context = realistic detections with phase <= this.")
    p.add_argument("--horizon_days", type=float, default=10.0,
                   help="Forecast out to this phase.")
    p.add_argument("--n_curves", type=int, default=3,
                   help="Objects to run (first N stems in sorted order).")
    p.add_argument("--stems", nargs="*", default=None,
                   help="Run these stems (e.g. lc_00001) instead of the first "
                   "--n_curves.")
    p.add_argument("--forecast_times", default="survey", choices=("survey", "grid"),
                   help="Forecast ZTF points at the object's future ZTF epochs, "
                   "or on a regular grid.")
    p.add_argument("--grid_cadence_days", type=float, default=2.0,
                   help="Grid spacing per band (--forecast_times grid).")
    p.add_argument("--limit_mag", type=float, nargs=N_ZTF,
                   default=list(DEFAULT_LIMIT_MAG), metavar=("G", "R", "I"),
                   help="ZTF g/r/i limiting magnitudes: forecast points fainter "
                   "than this are non-detections and dropped.")
    p.add_argument("--sigma_floor", type=float, default=0.05,
                   help="Added in quadrature to each forecast point's error [mag].")
    p.add_argument("--pe_samples", type=int, default=4096,
                   help="Posterior samples per input.")
    p.add_argument("--pe_max_events", type=int, default=14,
                   help="Thin PE event files to at most this many events.")
    p.add_argument("--pe_draws", type=int, default=32,
                   help="Forecast light curves drawn for the 'draws' input "
                   "(0 = skip it).")
    p.add_argument("--draw_correlation", default="band",
                   choices=("band", "object", "point"),
                   help="Share each draw's deviate across a band's points, the "
                   "whole object, or none.")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed of the forecast draws.")
    p.add_argument("--plot_interval", type=float, default=0.9,
                   help="Central interval shaded around the median forecast.")
    p.add_argument("--calibration", default=None,
                   help="Optional per-band interval calibration JSON "
                   "(calibrate_intervals.py); replaces --plot_interval and sets "
                   "the forecast errors.")
    p.add_argument("--norm_stats_path", default=None,
                   help="Default: the checkpoint's (resolved next to --ckpt).")
    p.add_argument("--outdir", default=".")
    p.add_argument("--format", default="png", choices=("png", "pdf"),
                   help="Plot file format.")
    add_style_args(p)
    return p.parse_args()


def read_ztf(npz_path: str) -> dict:
    """The file's ZTF rows (detections and non-detections), time-sorted.

    Returns:
        dict: ``mjd`` (float64), ``band`` (0..2), ``mag``, ``err`` and ``det``
        (a non-detection has a non-finite error and its limit as ``mag``).
    """
    cols = {"mjd": [], "band": [], "mag": [], "err": []}
    with np.load(npz_path, allow_pickle=True) as data:
        for b, key in enumerate(ZTF_KEYS):
            if key not in data.files or data[key].size == 0:
                continue
            arr = data[key]
            cols["mjd"].append(arr[:, 0].astype(np.float64))
            cols["band"].append(np.full(arr.shape[0], b, dtype=np.int64))
            cols["mag"].append(arr[:, VALUE_COL].astype(np.float64))
            cols["err"].append(arr[:, ERROR_COL].astype(np.float64))
    out = {k: np.concatenate(v) if v else np.empty(0) for k, v in cols.items()}
    out["band"] = out["band"].astype(np.int64)
    order = np.argsort(out["mjd"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    out["det"] = np.isfinite(out["err"])
    return out


def read_truth(npz_path: str) -> dict:
    """The file's injected parameters (``kilonova_trigger_time`` in MJD)."""
    with np.load(npz_path, allow_pickle=True) as data:
        if "injection_parameters" not in data.files:
            return {}
        return json.loads(str(data["injection_parameters"][0]))


def forecast_epochs(ztf: dict, t0: float, args: argparse.Namespace) -> tuple:
    """Times, bands and limiting magnitudes of the ZTF points to forecast."""
    limit = np.asarray(args.limit_mag, dtype=np.float64)
    if args.forecast_times == "survey":
        phase = ztf["mjd"] - t0
        m = (phase > args.context_days) & (phase <= args.horizon_days)
        lim = np.where(ztf["det"][m], limit[ztf["band"][m]], ztf["mag"][m])
        return ztf["mjd"][m], ztf["band"][m], lim
    phases = np.arange(args.context_days + args.grid_cadence_days,
                       args.horizon_days + 1e-9, args.grid_cadence_days)
    t = np.repeat(t0 + phases, N_ZTF)
    b = np.tile(np.arange(N_ZTF), phases.shape[0])
    return t, b, limit[b]


def forecast_points(real: tuple, epochs: tuple, model: torch.nn.Module,
                    device: torch.device, means: np.ndarray, stds: np.ndarray,
                    window_days: float, max_len: int, calibration: dict | None,
                    args: argparse.Namespace) -> dict | None:
    """Forecast median, 1-sigma error and detectability at each epoch."""
    t, b, lim = epochs
    if t.shape[0] == 0:
        return None
    # eval_object forecasts every "dense" point at its own lead time; the epochs
    # ride in that slot with their limiting magnitude as the value, so each
    # scored point's true_mag is its epoch's limit.
    order = np.argsort(t, kind="stable")
    stream = (t[order], lim[order].astype(np.float32), b[order],
              np.zeros(t.shape[0], dtype=np.float32), np.nan)
    res = eval_object(
        real, stream, model, device, means, stds,
        context_window_days=window_days,
        max_context_len=max_len,
        late_time_cutoff_days=args.context_days,
        late_time_max_days=args.horizon_days,
        interval_calibration=calibration,
        need_curve=False,
    )
    if res is None or not res["scored"]:
        return None
    sc = res["scored"]
    med = np.array([p["pred_mag"] for p in sc])
    if calibration is not None:
        lo = np.array([p["pred_low_cal"] for p in sc])
        hi = np.array([p["pred_high_cal"] for p in sc])
        z_lo = z_hi = NormalDist().inv_cdf(0.5 + 0.5 * calibration["interval"])
    else:
        lo = np.array([p["pred_low"] for p in sc])
        hi = np.array([p["pred_high"] for p in sc])
        levels = getattr(model, "quantile_levels", None)
        if levels is None or len(levels) < 2:  # point head: no forecast spread
            z_lo = z_hi = np.inf
        else:
            z_lo = -NormalDist().inv_cdf(float(levels[0]))
            z_hi = NormalDist().inv_cdf(float(levels[-1]))
    # Brighter (lower-mag) and fainter sides of the forecast distribution.
    sig_lo = np.maximum(med - lo, 0.0) / z_lo
    sig_hi = np.maximum(hi - med, 0.0) / z_hi
    sigma_fc = 0.5 * (sig_lo + sig_hi)
    limit = np.array([p["true_mag"] for p in sc])
    return {
        "mjd": res["t0"] + np.array([p["phase"] for p in sc]),
        "band": np.array([p["band"] for p in sc], dtype=np.int64),
        "mag": med,
        "err": np.sqrt(sigma_fc ** 2 + args.sigma_floor ** 2),
        "sig_lo": sig_lo,
        "sig_hi": sig_hi,
        "limit": limit,
        "det": med <= limit,
    }


def observe(mag: np.ndarray, limit: np.ndarray, floor: float,
            rng: np.random.Generator) -> tuple:
    """Survey photometry of true magnitudes ``mag``.

    The noise is in flux: a constant (sky-limited) error that makes ``limit``
    a 5-sigma detection, plus ``floor`` [mag] in proportion to the flux. A point
    is detected when its noisy flux reaches 5 sigma of the sky.

    Returns:
        tuple: the observed magnitudes, their errors [mag] and the detection
        mask (the magnitudes and errors are meaningful only where detected).
    """
    flux = 10.0 ** (-0.4 * mag)
    flux_lim = 10.0 ** (-0.4 * limit)
    sigma_f = np.hypot(flux_lim / 5.0, floor * flux / SIGMA_AT_LIMIT / 5.0)
    obs = flux + sigma_f * rng.standard_normal(mag.shape[0])
    det = obs >= flux_lim
    obs = np.where(det, obs, flux_lim)  # keeps the log finite off the detections
    return -2.5 * np.log10(obs), 5.0 * SIGMA_AT_LIMIT * sigma_f / obs, det


def draw_forecasts(fc: dict, n_draws: int, rng: np.random.Generator,
                   args: argparse.Namespace) -> list:
    """Survey-observed light curves drawn from the forecast distribution.

    Returns:
        list: per draw, a dict of the detected points' ``mjd``, ``band``,
        ``mag`` and ``err`` (the magnitudes with their survey noise).
    """
    n = fc["mjd"].shape[0]
    draws = []
    for _ in range(n_draws):
        if args.draw_correlation == "point":
            z = rng.standard_normal(n)
        elif args.draw_correlation == "band":
            z = rng.standard_normal(N_ZTF)[fc["band"]]
        else:
            z = np.full(n, rng.standard_normal())
        mag = fc["mag"] + z * np.where(z > 0.0, fc["sig_hi"], fc["sig_lo"])
        mag, err, det = observe(mag, fc["limit"], args.sigma_floor, rng)
        draws.append({"mjd": fc["mjd"][det], "band": fc["band"][det],
                      "mag": mag[det], "err": err[det]})
    return draws


def pe_photometry(mjd: np.ndarray, band: np.ndarray, mag: np.ndarray,
                  err: np.ndarray) -> pd.DataFrame:
    """kn_sbi's ZTF photometry table (jd, fid, magpsf, sigmapsf)."""
    return pd.DataFrame({
        "jd": mjd + 2400000.5,
        "fid": band + 1,
        "magpsf": mag,
        "sigmapsf": err,
    })


def plot_object(stem: str, curve: dict, ztf: dict, fc: dict | None, draws: list,
                t0: float, post: dict, truth: dict, target_columns: list,
                rmse: float, args: argparse.Namespace, outpath: str) -> None:
    """ZTF forecast panels over the PE posteriors of each input."""
    colors = pub_band_colors(BAND_COLORS)
    truth_c = style_colors()[6] if styled() else "k"  # black slot of the style
    input_c = dict(zip(INPUTS, pub_colors(
        ("tab:blue", "tab:orange", "tab:red", "tab:green")
    )))
    fig = plt.figure(figsize=pub_size((13, 14)), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 2.4))
    lc_axes = top.subplots(1, N_ZTF, sharex=True)
    phase = ztf["mjd"] - t0
    for b, ax in enumerate(lc_axes):
        if curve is not None:
            u_ph, u_v, u_b = curve["uniform"]
            um = (u_b == b) & (u_ph >= 0) & (u_ph <= args.horizon_days)
            order = np.argsort(u_ph[um])
            ax.plot(u_ph[um][order], u_v[um][order], c=truth_c, lw=rc_lw(1.0),
                    ls="--", label="uniform truth")
            lo, hi = curve["curve_low_mag"][:, b], curve["curve_high_mag"][:, b]
            if np.any(np.abs(hi - lo) > 1e-6):  # zero width for a point head
                ax.fill_between(curve["curve_phase"], lo, hi, color=colors[b],
                                alpha=0.25, linewidth=0,
                                label=curve["interval_label"])
            ax.plot(curve["curve_phase"], curve["curve_mag"][:, b], c=colors[b],
                    lw=rc_lw(1.6), label="forecast (median)")
        ctx = (ztf["band"] == b) & ztf["det"] & (phase <= args.context_days)
        ax.plot(phase[ctx], ztf["mag"][ctx], ls="none", marker="o", ms=rc_ms(5),
                c=colors[b], mec=truth_c, mew=rc_lw(0.5), label="context")
        later = ((ztf["band"] == b) & ztf["det"] & (phase > args.context_days)
                 & (phase <= args.horizon_days))
        ax.plot(phase[later], ztf["mag"][later], ls="none", marker="o",
                ms=rc_ms(5), mfc="none", mec=truth_c, mew=rc_lw(0.8),
                label="observed later")
        if draws:
            d_ph = np.concatenate([d["mjd"][d["band"] == b] for d in draws]) - t0
            d_mag = np.concatenate([d["mag"][d["band"] == b] for d in draws])
            ax.plot(d_ph, d_mag, ls="none", marker=".", ms=rc_ms(2.5),
                    c=colors[b], alpha=0.35, label="forecast draws to PE")
        if fc is not None:
            fm = fc["band"] == b
            keep, drop = fm & fc["det"], fm & ~fc["det"]
            f_ph = fc["mjd"] - t0
            ax.errorbar(f_ph[keep], fc["mag"][keep], yerr=fc["err"][keep],
                        ls="none", marker="s", ms=rc_ms(4), c=colors[b],
                        mec=truth_c, mew=rc_lw(0.5), elinewidth=rc_lw(0.8),
                        label="forecast median to PE")
            ax.plot(f_ph[drop], fc["limit"][drop], ls="none", marker="v",
                    ms=rc_ms(4), c=colors[b], alpha=0.6,
                    label="forecast below limit (limit shown)")
        ax.axvline(args.context_days, c=truth_c, lw=rc_lw(0.8), ls=":")
        ax.invert_yaxis()  # magnitudes: brighter is smaller
        ax.set_xlim(0.0, args.horizon_days)
        ax.set_title(BAND_NAMES[b], fontsize=pub_fs(9, "axes.titlesize"))
    lc_axes[0].set_ylabel("Magnitude", fontsize=pub_fs(11, "axes.labelsize"))
    lc_axes[1].set_xlabel("Phase from first detection [days]",
                          fontsize=pub_fs(11, "axes.labelsize"))
    handles, labels = max(
        (ax.get_legend_handles_labels() for ax in lc_axes),
        key=lambda hl: len(hl[0]),
    )
    top.legend(handles, labels, loc="outside lower center",
               ncols=min(len(labels), 3), fontsize=pub_fs(9))

    n_par = len(target_columns)
    n_cols = 3
    n_rows = int(np.ceil(n_par / n_cols))
    p_axes = np.atleast_1d(bottom.subplots(n_rows, n_cols)).ravel()
    for k, name in enumerate(target_columns):
        ax = p_axes[k]
        drawn = [s[:, k] for s in post.values()]
        if np.isfinite(truth.get(name, np.nan)):
            drawn.append(np.array([truth[name]]))
        ax.set_xlabel(name, fontsize=pub_fs(9, "axes.labelsize"))
        ax.set_yticks([])
        if not drawn:  # no PE input and no truth (relative trigger time)
            continue
        lo, hi = np.percentile(np.concatenate(drawn), [0.5, 99.5])
        bins = np.linspace(lo, hi, 50) if hi > lo else 50
        for inp, s in post.items():
            ax.hist(s[:, k], bins=bins, density=True, histtype="step",
                    color=input_c[inp], lw=rc_lw(1.2), label=INPUT_LABELS[inp])
        if np.isfinite(truth.get(name, np.nan)):
            ax.axvline(truth[name], c=truth_c, lw=rc_lw(1.0), ls="--",
                       label="truth")
    for ax in p_axes[n_par:]:
        ax.set_visible(False)
    if post:
        handles, labels = p_axes[0].get_legend_handles_labels()
        bottom.legend(handles, labels, loc="outside lower center",
                      ncols=min(len(labels), 3), fontsize=pub_fs(9))
    fig.suptitle(pub_title(
        f"{stem}: ZTF forecast from phase <= {args.context_days:g} d to "
        f"{args.horizon_days:g} d (uniform RMSE {rmse:.3f} mag) and PE posteriors"
    ), fontsize=pub_fs(12, "axes.titlesize"))
    fig.savefig(outpath, dpi=pub_dpi(130))
    plt.close(fig)


def main() -> None:
    """Forecast, build the PE inputs, sample the posteriors and report."""
    args = get_args()
    if args.kn_sbi_root:
        sys.path.insert(0, os.path.abspath(os.path.expanduser(args.kn_sbi_root)))
    from kn_sbi.data.events import KilonovaInferenceDataset, build_inference_collate
    from kn_sbi.diagnostics.posterior_predictive import (
        event_summary,
        preprocess_magnitude_photometry,
    )
    from kn_sbi.inference import run_prediction_cache
    from kn_sbi.training.run_io import load_model_from_run

    use_pub_style(args.style, args.font_dir)
    os.makedirs(args.outdir, exist_ok=True)
    event_dir = os.path.join(args.outdir, "pe_events")
    os.makedirs(event_dir, exist_ok=True)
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

    pe_model, pe_cfg, feature_stats = load_model_from_run(args.pe_run_dir, device)
    target_columns = list(pe_cfg["runtime"]["target_columns"])
    print(f"PE run {args.pe_run_dir}: targets {target_columns}, feature mode "
          f"{pe_cfg['runtime']['feature_mode']}")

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

    def build_events(stem: str, t0: float, name: str, inp: str,
                     src: dict) -> dict | None:
        """Log ``src``'s photometry and write its PE event file."""
        for i in range(src["mjd"].shape[0]):
            phot_rows.append([
                stem, name, f"{src['mjd'][i]:.5f}", f"{src['mjd'][i] - t0:.4f}",
                BAND_NAMES[src["band"][i]], f"{src['mag'][i]:.4f}",
                f"{src['err'][i]:.4f}", src["source"][i],
            ])
        if src["mjd"].shape[0] == 0:
            return None
        path = os.path.join(event_dir, f"{stem}_{name}_events.npz")
        preprocess_magnitude_photometry(
            pe_photometry(src["mjd"], src["band"], src["mag"], src["err"]),
            path, obj_id=f"{stem}_{name}", source_type=f"kn_forecast_{inp}",
            merge_hours=12.0, window_days=15.0, min_events=1,
            max_events=args.pe_max_events,
        )
        return {"obj_id": f"{stem}_{name}", "filepath": path, "stem": stem,
                "input": inp, **event_summary(path)}

    def with_context(context: dict, extra: dict, source: str) -> dict:
        """The context points followed by ``extra``'s, labelled ``source``."""
        extra = dict(extra, source=np.full(extra["mjd"].shape[0], source))
        return {f: np.concatenate([context[f], extra[f]]) for f in context}

    objects, manifest, draw_manifest, phot_rows = {}, [], [], []
    for stem in stems:
        real = read_merged_stream(real_map[stem], DROP_UPPER_LIMITS)
        if real[0].shape[0] == 0:
            print(f"{stem}: skipped (no realistic detections)")
            continue
        t0 = float(real[0][0])  # phase 0 = first realistic detection, any band
        uniform = read_merged_stream(uniform_map[stem], DROP_UPPER_LIMITS)
        curve = eval_object(
            real, uniform, model, device, means, stds,
            context_window_days=window_days,
            max_context_len=max_len,
            late_time_cutoff_days=args.context_days,
            late_time_max_days=args.horizon_days,
            uniform_stream=uniform,
            plot_interval=args.plot_interval,
            interval_calibration=calibration,
        )
        if curve is None:
            print(f"{stem}: skipped (no detection by phase {args.context_days:g} d "
                  "or no uniform truth after it)")
            continue
        ztf = read_ztf(real_map[stem])
        fc = forecast_points(real, forecast_epochs(ztf, t0, args), model, device,
                             means, stds, window_days, max_len, calibration, args)

        phase = ztf["mjd"] - t0
        fields = ("mjd", "band", "mag", "err")
        sel = {
            "context": ztf["det"] & (phase <= args.context_days),
            "observed": ztf["det"] & (phase <= args.horizon_days),
        }
        inputs = {k: {f: ztf[f][m] for f in fields} for k, m in sel.items()}
        for src in inputs.values():
            src["source"] = np.full(src["mjd"].shape[0], "observed")
        inputs["forecast"] = dict(inputs["context"])
        if fc is not None:
            inputs["forecast"] = with_context(
                inputs["context"], {f: fc[f][fc["det"]] for f in fields},
                "forecast",
            )
        for inp in ("context", "forecast", "observed"):
            row = build_events(stem, t0, inp, inp, inputs[inp])
            if row is None:
                print(f"{stem}: no ZTF points for the {inp} input; no posterior")
            else:
                manifest.append(row)
        # Seeded per object, so an object's draws do not depend on which other
        # objects are run.
        rng = np.random.default_rng([args.seed, zlib.crc32(stem.encode())])
        draws = (draw_forecasts(fc, args.pe_draws, rng, args)
                 if fc is not None and args.pe_draws > 0 else [])
        for d, draw in enumerate(draws):
            row = build_events(stem, t0, f"draw{d:03d}", "draws",
                               with_context(inputs["context"], draw, "forecast_draw"))
            if row is not None:
                draw_manifest.append(row)
        objects[stem] = {"curve": curve, "ztf": ztf, "fc": fc, "draws": draws,
                         "t0": t0, "truth": read_truth(real_map[stem]),
                         "rmse": uniform_rmse(curve)[0]}

    if not manifest and not draw_manifest:
        raise SystemExit("no PE inputs were built")
    collate = build_inference_collate(
        mean=feature_stats["mean"].astype(np.float32),
        std=feature_stats["std"].astype(np.float32),
        continuous_indices=feature_stats["continuous_indices"].astype(np.int64).tolist(),
    )

    def sample(rows: list, num_samples: int) -> dict:
        """PE posterior samples [S, D] per obj_id of the manifest ``rows``."""
        if not rows:
            return {}
        loader = DataLoader(
            KilonovaInferenceDataset(pd.DataFrame(rows),
                                     feature_mode=pe_cfg["runtime"]["feature_mode"]),
            batch_size=64, shuffle=False, num_workers=0, collate_fn=collate,
        )
        cache = run_prediction_cache(
            model=pe_model, loader=loader, target_columns=target_columns,
            num_samples=num_samples,
            condition_cfg=pe_cfg.get("evaluate", {}).get(
                "condition", {"enabled": False}
            ),
        )
        return dict(zip(cache.obj_ids, cache.samples))

    samples = sample(manifest, args.pe_samples)
    # Every draw gets an equal share of the samples, so pooling them weights the
    # draws equally (a Monte Carlo average over the forecast distribution).
    per_draw = math.ceil(args.pe_samples / max(args.pe_draws, 1))
    draw_samples = sample(draw_manifest, per_draw)
    k_trig = (target_columns.index(TRIGGER_TIME)
              if TRIGGER_TIME in target_columns else None)

    def rows_of(rows: list, stem: str) -> pd.DataFrame:
        """The manifest rows of one object."""
        return pd.DataFrame([r for r in rows if r["stem"] == stem])

    summary = []
    for stem, obj in objects.items():
        rows = rows_of(manifest, stem)
        post = {r.input: samples[r.obj_id] for r in rows.itertuples()}
        first = {r.input: r.first_observation_mjd for r in rows.itertuples()}
        n_events = {r.input: r.n_events for r in rows.itertuples()}
        d_rows = rows_of(draw_manifest, stem)
        if len(d_rows):
            # The trigger time is relative to each draw's first event (the first
            # context detection, unless the context has none): move every draw
            # to one reference before pooling.
            ref = first.get("context", d_rows["first_observation_mjd"].min())
            pooled = []
            for r in d_rows.itertuples():
                s = draw_samples[r.obj_id].copy()
                if k_trig is not None:
                    s[:, k_trig] += r.first_observation_mjd - ref
                pooled.append(s)
            post["draws"] = np.concatenate(pooled)
            first["draws"] = ref
            n_events["draws"] = float(d_rows["n_events"].mean())
        post = {inp: post[inp] for inp in INPUTS if inp in post}
        base = os.path.join(args.outdir, f"forecast_pe_{stem}")
        # One truth per plot: the trigger time is relative to each input's first
        # event, which is the first context detection for every input when the
        # context has ZTF detections.
        plot_truth = dict(obj["truth"])
        if TRIGGER_TIME in plot_truth:
            ref = first.get("context", min(first.values(), default=np.nan))
            plot_truth[TRIGGER_TIME] = plot_truth[TRIGGER_TIME] - ref
        plot_object(stem, obj["curve"], obj["ztf"], obj["fc"], obj["draws"],
                    obj["t0"], post, plot_truth, target_columns, obj["rmse"],
                    args, f"{base}.{args.format}")
        np.savez_compressed(
            f"{base}_samples.npz",
            target_columns=np.array(target_columns),
            **{f"samples_{inp}": s for inp, s in post.items()},
        )
        n_fc = 0 if obj["fc"] is None else int(obj["fc"]["det"].sum())
        n_fc_all = 0 if obj["fc"] is None else obj["fc"]["det"].shape[0]
        print(f"\n{stem}: uniform RMSE {obj['rmse']:.3f} mag; forecast points to "
              f"PE {n_fc}/{n_fc_all} above the limit; PE events "
              + ", ".join(f"{k} {v:.3g}" for k, v in n_events.items())
              + (" (mean over draws)" if "draws" in n_events else "")
              + f" -> {base}.{args.format}")
        print(f"  {'parameter':<22}{'truth':>10}"
              + "".join(f"{inp + ' q50 [q05, q95]':>34}" for inp in post))
        for k, name in enumerate(target_columns):
            line = f"  {name:<22}{plot_truth.get(name, np.nan):>10.4g}"
            for inp, s in post.items():
                t = float(obj["truth"].get(name, np.nan))
                if name == TRIGGER_TIME:  # relative to this input's first event
                    t -= first[inp]
                q05, q50, q95 = np.percentile(s[:, k], [5, 50, 95])
                summary.append([
                    stem, inp, f"{n_events[inp]:.4g}", name, f"{t:.6g}",
                    f"{s[:, k].mean():.6g}", f"{s[:, k].std():.6g}",
                    f"{q05:.6g}", f"{q50:.6g}", f"{q95:.6g}",
                    int(q05 <= t <= q95) if np.isfinite(t) else "",
                ])
                line += f"{q50:>14.4g} [{q05:>8.4g}, {q95:>8.4g}]"
            print(line)

    out = os.path.join(args.outdir, "forecast_pe_summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "input", "n_events", "parameter", "truth", "mean",
                    "std", "q05", "q50", "q95", "truth_in_90"])
        w.writerows(summary)
    out_phot = os.path.join(args.outdir, "forecast_pe_photometry.csv")
    with open(out_phot, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "input", "mjd", "phase_days", "band", "mag", "mag_err",
                    "source"])
        w.writerows(phot_rows)
    print(f"\nwrote {out} and {out_phot}")


if __name__ == "__main__":
    main()
