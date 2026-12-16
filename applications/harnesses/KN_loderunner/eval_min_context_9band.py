r"""Late-time scores restricted to objects with at least N context detections.

Subsets a finished late-time eval -- eval_dense_latetime_9band.py (LodeRunner)
or unet_baseline_9band.py (U-Net, which scores itself) -- to the objects whose
eval context holds at least ``--min_context_detections`` realistic detections.
No re-inference: an object's forecast does not depend on which other objects
are scored, so the saved scored points of the kept objects ARE the eval on the
subset. CPU only, seconds per study, and every model scored on one population
gets the same objects (the count is a property of the data).

The count is both evals' context rule: realistic detections (upper limits
dropped) at phase <= the eval's late-time cutoff (from its eval_meta.json; phase
from the first detection), capped at the most recent ``--max_context_len``. The
LodeRunner's trailing context window (2 d in the 2xx recipes) ending at the last
of them already holds every detection at phase <= 2 d, so it cuts nothing.

``--calibrate_on`` picks the interval scales:

    subset (default)  refit on the validation objects that pass the same cut
                      (the full eval's calibration_split/ scored points), so
                      the band is calibrated for the population it is scored on;
    full              the full eval's scales (shows whether its band still
                      covers 90% of the >= N objects).

Per study, writes ``runs/study_<N>/dense_latetime_eval_9band_minctx<N>/`` in the
full eval's layout (scored-point CSVs, calibration_split/,
interval_calibration.json, eval_meta.json), plus the kept stem lists, so the plot
scripts read it as an eval.

The >= 4 subset is the STANDARD headline (from study 233 on):
submit_eval_seeds.sh and submit_unet_seeds.sh run this script after each eval,
and plot_seed_configs.py reads ``dense_latetime_eval_9band_minctx4`` by default
(``--eval_subdir dense_latetime_eval_9band`` for the full test set):

    python eval_min_context_9band.py --studies 2330{0..4} 9110{0..4} 9120{0..4}
    python eval_min_context_9band.py --studies 23301 --min_context_detections 6
    python plot_seed_configs.py --configs 233 911 912
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_extrapolate_9band import (  # noqa: E402
    BAND_NAMES,
    dense_depths,
    report,
)
from calibrate_intervals import apply_scales, fit_scales  # noqa: E402
from eval_dense_latetime_9band import (  # noqa: E402
    _stem_to_path,
    read_merged_stream,
)

EVAL_SUBDIR = "dense_latetime_eval_9band"
UNIFORM_CSV = "latetime_uniform_scored_points.csv"
DENSE_CSV = "latetime_scored_points.csv"
CALIBRATION_JSON = "interval_calibration.json"
META_JSON = "eval_meta.json"
CAL_SUBDIR = "calibration_split"
BAND_INDEX = {n: i for i, n in enumerate(BAND_NAMES)}


def context_count(npz_path: str, cutoff_days: float, max_context_len: int) -> int:
    """Detections in one object's eval context (phase <= cutoff, capped)."""
    t = read_merged_stream(npz_path, drop_upper_limits=True)[0]
    if t.shape[0] == 0:
        return 0
    n = int(np.sum((t - t[0]) <= cutoff_days))
    return min(n, max_context_len) if max_context_len > 0 else n


class ContextCounts:
    """Per-object context counts, cached across studies of one population."""

    def __init__(self, max_context_len: int) -> None:
        """Count with the cap ``max_context_len`` (0 = none)."""
        self.max_context_len = max_context_len
        self.maps, self.counts = {}, {}

    def __call__(self, stems: list, realistic_glob: str, cutoff_days: float) -> dict:
        """Context count of each of ``stems`` in the realistic set."""
        if realistic_glob not in self.maps:
            self.maps[realistic_glob] = _stem_to_path(realistic_glob)
        paths = self.maps[realistic_glob]
        cache = self.counts.setdefault((realistic_glob, cutoff_days), {})
        missing = [s for s in stems if s not in cache]
        for s in missing:
            if s not in paths:
                raise FileNotFoundError(f"object {s} has no file in {realistic_glob}")
            cache[s] = context_count(paths[s], cutoff_days, self.max_context_len)
        return {s: cache[s] for s in stems}


def _cal_dict(df: pd.DataFrame) -> dict:
    """``calibrate_intervals.fit_scales`` input from a scored-points frame."""
    ok = np.isfinite(df["true_mag"].to_numpy())
    return {"band": df["band"].to_numpy(dtype=object)[ok],
            "med": df["pred_mag"].to_numpy(np.float64)[ok],
            "low": df["pred_low"].to_numpy(np.float64)[ok],
            "high": df["pred_high"].to_numpy(np.float64)[ok],
            "true": df["true_mag"].to_numpy(np.float64)[ok]}


def _calibrated(df: pd.DataFrame, scales: dict) -> tuple:
    """The calibrated band of every point (k = 1 for an unfit band)."""
    k_lo = df["band"].map(lambda n: scales.get(n, {"k_lo": 1.0})["k_lo"]).to_numpy()
    k_hi = df["band"].map(lambda n: scales.get(n, {"k_hi": 1.0})["k_hi"]).to_numpy()
    return apply_scales(df["pred_mag"].to_numpy(), df["pred_low"].to_numpy(),
                        df["pred_high"].to_numpy(), k_lo, k_hi)


def _pts(df: pd.DataFrame) -> dict:
    """``baseline_extrapolate_9band.report`` input from a scored-points frame."""
    return {"stem": df["stem"].to_numpy(),
            "band": df["band"].map(BAND_INDEX).to_numpy(np.int64),
            "true": df["true_mag"].to_numpy(np.float64)}


def _summary(df: pd.DataFrame, scales: dict) -> dict:
    """Overall uniform RMSE, bias and calibrated coverage."""
    lo, hi = _calibrated(df, scales)
    true = df["true_mag"].to_numpy()
    r = df["pred_mag"].to_numpy() - true
    ok = np.isfinite(r)
    hit = (true >= np.minimum(lo, hi)) & (true <= np.maximum(lo, hi))
    return {"objects": df["stem"].nunique(), "rmse": float(np.sqrt(np.mean(r[ok] ** 2))),
            "bias": float(np.mean(r[ok])), "cov": float(np.mean(hit[ok]))}


def subset_study(study: int, args: argparse.Namespace,
                 counter: ContextCounts) -> dict | None:
    """Write one study's subset eval; returns its full / subset summary."""
    tag = f"{study:03d}"
    base = os.path.join(args.runs_root, f"study_{tag}", EVAL_SUBDIR)
    outdir = os.path.join(args.runs_root, f"study_{tag}", args.out_subdir)
    need = [os.path.join(base, f) for f in (UNIFORM_CSV, META_JSON, CALIBRATION_JSON,
                                            os.path.join(CAL_SUBDIR, UNIFORM_CSV))]
    absent = [p for p in need if not os.path.exists(p)]
    if absent:
        print(f"skip {study}: no {absent[0]} (run its eval first)")
        return None
    with open(os.path.join(base, META_JSON)) as fh:
        meta = json.load(fh)
    sig = meta["signature"]
    cutoff = float(sig.get("late_time_cutoff_days", 2.0))
    with open(os.path.join(base, CALIBRATION_JSON)) as fh:
        base_cal = json.load(fh)
    if base_cal.get("truth", "dense") != "uniform":
        print(f"NOTE {study}: the full eval's scales were fit on "
              f"{base_cal.get('truth', 'dense')} truth.")

    frames = {}
    for split, sub in (("test", ""), ("val", CAL_SUBDIR)):
        for truth, fname in (("uniform", UNIFORM_CSV), ("dense", DENSE_CSV)):
            path = os.path.join(base, sub, fname)
            if os.path.exists(path):
                frames[split, truth] = pd.read_csv(path)
    keep = {}
    for split in ("test", "val"):
        stems = sorted(frames[split, "uniform"]["stem"].unique())
        n = counter(stems, sig["realistic_glob"], cutoff)
        keep[split] = {s for s, c in n.items() if c >= args.min_context_detections}
        c = np.array(list(n.values()))
        print(f"{study} {split}: {len(keep[split])} of {len(stems)} objects have "
              f">= {args.min_context_detections} context detections (counts "
              f"median {np.median(c):g}, {np.mean(c >= args.min_context_detections):.0%}"
              " pass)")
    if not keep["test"] or (args.calibrate_on == "subset" and not keep["val"]):
        print(f"skip {study}: no object passes the cut")
        return None
    sub = {k: df[df["stem"].isin(keep[k[0]])].reset_index(drop=True)
           for k, df in frames.items()}

    interval = float(base_cal["interval"])
    if args.calibrate_on == "subset":
        scales = fit_scales(_cal_dict(sub["val", "uniform"]), interval)
    else:
        scales = base_cal["bands"]

    os.makedirs(os.path.join(outdir, CAL_SUBDIR), exist_ok=True)
    for (split, truth), df in sub.items():
        if {"pred_low_cal", "pred_high_cal"} <= set(df.columns):
            df["pred_low_cal"], df["pred_high_cal"] = _calibrated(df, scales)
            df = df.round({"pred_low_cal": 4, "pred_high_cal": 4})
        path = os.path.join(outdir, CAL_SUBDIR if split == "val" else "",
                            UNIFORM_CSV if truth == "uniform" else DENSE_CSV)
        df.to_csv(path, index=False)
    for split in ("test", "val"):
        with open(os.path.join(outdir, f"{split}_minctx"
                               f"{args.min_context_detections}.txt"), "w") as fh:
            fh.write("".join(f"{s}\n" for s in sorted(keep[split])))
    with open(os.path.join(outdir, CALIBRATION_JSON), "w") as fh:
        json.dump({"interval": interval, "truth": "uniform", "bands": scales,
                   "calibration_split": None,
                   "note": f"eval_min_context_9band.py: study {study}, >= "
                   f"{args.min_context_detections} context detections, "
                   f"calibrate_on {args.calibrate_on}"}, fh, indent=2)
    sig = dict(sig, n_stems=len(keep["test"]),
               min_context_detections=args.min_context_detections)
    sig.pop("stems_sha1", None)
    meta = dict(meta, signature=sig, subset={
        "of": os.path.realpath(base),
        "min_context_detections": args.min_context_detections,
        "max_context_len": args.max_context_len,
        "late_time_cutoff_days": cutoff,
        "calibrate_on": args.calibrate_on,
        "n_test": len(keep["test"]), "n_val": len(keep["val"])})
    with open(os.path.join(outdir, META_JSON), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Wrote {outdir}")

    if args.verbose:
        dense = sub.get(("test", "dense"))
        depths = dense_depths(_pts(dense)) if dense is not None else None
        uni = sub["test", "uniform"]
        report(f"study {study}, >= {args.min_context_detections} context "
               "detections", "uniform", _pts(uni), uni["pred_mag"].to_numpy(),
               *_calibrated(uni, scales), depths)
    return {"full": _summary(frames["test", "uniform"], base_cal["bands"]),
            "subset": _summary(sub["test", "uniform"], scales)}


def main() -> None:
    """Subset each study's eval, then print the full-vs-subset table."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--studies", type=int, nargs="+", required=True,
                   help="Evaluated studies (seed replicas: e.g. 2330{0..4}).")
    p.add_argument("--min_context_detections", type=int, default=4)
    p.add_argument("--max_context_len", type=int, default=12,
                   help="The evals' context cap (0 = none).")
    p.add_argument("--calibrate_on", choices=("subset", "full"), default="subset")
    p.add_argument("--runs_root", default="runs")
    p.add_argument("--out_subdir", default=None,
                   help=f"Default {EVAL_SUBDIR}_minctx<N>.")
    p.add_argument("--verbose", action="store_true",
                   help="Per-band uniform table of each subset.")
    args = p.parse_args()
    if args.min_context_detections < 1:
        raise SystemExit("--min_context_detections must be >= 1.")
    args.out_subdir = (args.out_subdir
                       or f"{EVAL_SUBDIR}_minctx{args.min_context_detections}")

    counter = ContextCounts(args.max_context_len)
    rows = {s: subset_study(s, args, counter) for s in args.studies}
    print(f"\nUniform truth, all bands: full test set vs >= "
          f"{args.min_context_detections} context detections (calibration "
          f"{args.calibrate_on})")
    print(f"  {'study':>6} {'objs':>6} {'RMSE':>7} {'bias':>7} {'cov':>6}   "
          f"{'objs':>6} {'RMSE':>7} {'bias':>7} {'cov':>6}")
    for s, r in rows.items():
        if r is None:
            print(f"  {s:>6}  skipped")
            continue
        f, m = r["full"], r["subset"]
        print(f"  {s:>6} {f['objects']:>6} {f['rmse']:>7.4f} {f['bias']:>+7.3f} "
              f"{f['cov']:>6.3f}   {m['objects']:>6} {m['rmse']:>7.4f} "
              f"{m['bias']:>+7.3f} {m['cov']:>6.3f}")


if __name__ == "__main__":
    main()
