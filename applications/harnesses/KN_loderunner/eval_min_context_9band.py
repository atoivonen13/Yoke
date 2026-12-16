r"""Late-time eval restricted to objects with at least N context detections.

Runs eval_dense_latetime_9band.py on the subset of the test (and, by default,
validation) split whose eval context holds at least ``--min_context_detections``
realistic detections. These are the detections the model actually sees:
phase (from the first detection) <= the late-time cutoff, inside the trailing
context window ending at the last of them, after the checkpoint's context cap
(``eval_object``'s rule, as in plot_run_report.py's context cuts). Upper limits
never count.

The checkpoint is the one the study's full eval scored the test set with
(``signature.ckpt`` in ``runs/study_<N>/dense_latetime_eval_9band/
eval_meta.json``), so run the normal eval first, or pass ``--ckpt``. There is no
``--sweep_epochs``: re-selecting the epoch on the subset would make the two
evals score different models.

``--calibrate_on`` picks the split the interval scales are fit on:

    subset (default)  the validation objects that pass the same cut, so the
                      band is calibrated for the population it is scored on;
    full              the whole validation split, i.e. the full eval's band
                      (shows whether it still covers 90% of the >= N objects).

Writes the usual eval outputs (scored CSVs, eval_meta.json, per-object plots)
to ``runs/study_<N>/dense_latetime_eval_9band_minctx<N>/``, with the filtered
stem lists next to them. Every other argument goes to the eval unchanged:

    python eval_min_context_9band.py --study 23200 \
        --test_filelist $FL/kn_lsst_500Mpc_25000_test.txt \
        --calibrate_filelist $FL/kn_lsst_500Mpc_25000_val.txt
    python eval_min_context_9band.py --study 23200 --min_context_detections 6 ...
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_dense_latetime_9band as ev  # noqa: E402
from plot_pred_diagnostics_9band import load_9band_model  # noqa: E402


def context_count(npz_path: str, cutoff_days: float, window_days: float,
                  max_context_len: int) -> int:
    """Detections in one object's eval context (cutoff, trailing window, cap)."""
    t = ev.read_merged_stream(npz_path, drop_upper_limits=True)[0]
    if t.shape[0] == 0:
        return 0
    t = t[(t - t[0]) <= cutoff_days]
    # float32 times, as _select_window compares them.
    t32 = t.astype(np.float32)
    return min(int(np.sum(t32 >= t32[-1] - window_days)), max_context_len)


def filter_split(path: str, out_path: str, real_map: dict, rule: tuple,
                 n_min: int, label: str) -> None:
    """Write the stems of ``path`` with >= ``n_min`` context detections."""
    stems = sorted(ev._read_stems(path))
    known = [s for s in stems if s in real_map]
    counts = np.array([context_count(real_map[s], *rule) for s in known])
    keep = [s for s, c in zip(known, counts) if c >= n_min]
    with open(out_path, "w") as fh:
        fh.write("".join(f"{s}\n" for s in keep))
    print(f"{label}: {len(keep)} of {len(known)} objects have >= {n_min} context "
          f"detections ({len(stems) - len(known)} listed objects have no "
          f"realistic file); counts min {counts.min()}, median "
          f"{np.median(counts):g}, max {counts.max()} -> {out_path}")
    if not keep:
        raise ValueError(f"No {label} object passes the cut.")


def main() -> None:
    """Filter the splits by context count, then run the eval on the subset."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--study", type=int, required=True)
    p.add_argument("--min_context_detections", type=int, default=4)
    p.add_argument("--calibrate_on", choices=("subset", "full"), default="subset")
    p.add_argument("--ckpt", default=None,
                   help="Default: the full eval's checkpoint (its eval_meta.json).")
    p.add_argument("--base_eval_dir", default=None,
                   help="Full eval's outdir. Default: runs/study_<N>/"
                   "dense_latetime_eval_9band.")
    p.add_argument("--outdir", default=None,
                   help="Default: <base_eval_dir>_minctx<N>.")
    p.add_argument("--test_filelist",
                   default=os.path.join(ev.FILELIST_DIR, "kn_rubin_ztf_test.txt"))
    p.add_argument("--calibrate_filelist",
                   default=os.path.join(ev.FILELIST_DIR, "kn_rubin_ztf_val.txt"))
    p.add_argument("--realistic_glob", default=None)
    p.add_argument("--late_time_cutoff_days", type=float, default=2.0)
    args, passthrough = p.parse_known_args()
    if args.min_context_detections < 1:
        raise ValueError("--min_context_detections must be >= 1.")
    if any(a.startswith("--sweep_epochs") for a in passthrough):
        raise ValueError("No --sweep_epochs: the subset eval scores the full "
                         "eval's checkpoint (or --ckpt).")

    tag = ev.study_tag(args.study)
    base = args.base_eval_dir or f"runs/study_{tag}/dense_latetime_eval_9band"
    outdir = args.outdir or f"{base}_minctx{args.min_context_detections}"
    if args.ckpt is None:
        meta_path = os.path.join(base, ev.EVAL_META_NAME)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_path} not found: run the full eval "
                                    "first, or pass --ckpt.")
        with open(meta_path) as fh:
            args.ckpt = json.load(fh)["signature"]["ckpt"]
    print(f"Checkpoint: {args.ckpt}")

    # The context rule and the realistic set both come from the checkpoint.
    model, _, _, window_days, max_context_len = load_9band_model(
        args.ckpt, torch.device("cpu"))
    if window_days is None:
        raise ValueError("Needs a time-window checkpoint (context_window_days).")
    if args.realistic_glob is None:
        args.realistic_glob = (model.train_data.get("kn_realistic_glob")
                               or ev.default_kn_glob(model.band_keys, "realistic"))
    # Run the train-overlap guard on the ORIGINAL lists: the eval looks for the
    # train list next to the test list, which will be the filtered list in outdir.
    ev.check_not_train_objects(args, model.train_data)
    del model
    print(f"Context rule: phase <= {args.late_time_cutoff_days:g} d, trailing "
          f"{window_days:g} d window, cap {max_context_len}; realistic set "
          f"{args.realistic_glob}")

    os.makedirs(outdir, exist_ok=True)
    real_map = ev._stem_to_path(args.realistic_glob)
    rule = (args.late_time_cutoff_days, window_days, max_context_len)
    n_min = args.min_context_detections
    test_list = os.path.join(outdir, f"test_minctx{n_min}.txt")
    filter_split(args.test_filelist, test_list, real_map, rule, n_min, "test")
    cal_list = args.calibrate_filelist
    if args.calibrate_on == "subset":
        cal_list = os.path.join(outdir, f"val_minctx{n_min}.txt")
        filter_split(args.calibrate_filelist, cal_list, real_map, rule, n_min,
                     "validation")

    sys.argv = [ev.__file__, "--study", str(args.study), "--ckpt", args.ckpt,
                "--outdir", outdir, "--test_filelist", test_list,
                "--calibrate_filelist", cal_list,
                "--realistic_glob", args.realistic_glob,
                "--late_time_cutoff_days", str(args.late_time_cutoff_days),
                *passthrough]
    print("Running: python " + " ".join(sys.argv), flush=True)
    ev.main()


if __name__ == "__main__":
    main()
