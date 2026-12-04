"""Dense late-time evaluation for the 9-band scalar temporal LodeRunner.

The model is trained on REALISTIC light curves (sparse, upper limits dropped),
which contain almost no late-time detections because kilonovae fade below the
detection limit. This eval measures how well the model, given a REALISTIC
observing context, forecasts the LATE-TIME behavior -- scored against a DENSE
companion set (the same objects, denser cadence, no limiting-mag cut, so all
late-time points are real detections). Realistic and dense views of an object
are paired by filename stem.

For each held-out (test-split) object:
  1. Build the model input from the realistic stream (trailing time-window
     context ending at the last realistic detection), exactly as in training.
  2. For every dense point in the late-time region (phase from the first
     realistic detection greater than ``--late_time_cutoff_days``), ask the model
     to predict all nine bands at that point's lead time and score the predicted
     magnitude of the dense point's band against the dense truth.
  3. Also sweep a smooth lead-time grid for a per-object forecast plot.

Only detections are used: realistic upper limits are dropped (matching
training); the dense set is all detections by construction.

IMPORTANT (time frames): the training dataset relativizes each stream to its own
first event, so the realistic and dense views of one object live in different
relative frames. Lead times (durations) are frame-independent and are what the
model's ``Dt`` consumes, so this script reads ABSOLUTE MJD (column 0) from the
raw npz files and works entirely in absolute-time differences.

Normalization uses the TRAIN-ONLY realistic stats the model was trained with
(``kilonova_9band_norm_stats_trainonly.npz`` by default) -- the exact encoding
the model saw. This is a read-only diagnostic: it writes plots and a CSV and
never trains.

Checkpoint selection (``--sweep_epochs``): choosing the epoch from the TEST
numbers leaks the test set into the reported score. The sweep scores each listed
checkpoint on the VALIDATION split (``--calibrate_filelist``) instead and writes
one row per checkpoint to ``<outdir>/val_sweep/checkpoint_sweep_val.csv``. Each
row has the dense and uniform RMSE/bias, the per-band uniform RMSE/bias, the
i/z/y bias, the beyond-dense-depth RMSE/bias, and the raw and cross-fitted
calibrated coverage. The sweep picks the best row by ``--select_metric`` and only
then runs the calibration and test eval, once, on that checkpoint::

    python eval_dense_latetime_9band.py --study 208 --sweep_epochs 10:300:10
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from yoke.datasets.kilonova_dataset import (
    EPS,
    default_kn_glob,
    load_or_compute_band_normalization,
    match_band_keys,
)
from yoke.utils.checkpointing import _epoch_median_val_losses

# Reuse the model loader and window/input helpers from the rollout diagnostics
# script that lives alongside this one. These harness scripts are run directly
# (not as an installed package), so make the script directory importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_pred_diagnostics_9band import (  # noqa: E402
    _select_window,
    build_context_input,
    load_9band_model,
)


matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
plt.rc("font", family="serif")
plt.rcParams["figure.figsize"] = (7, 5)


BAND_NAMES = ("ztfg", "ztfr", "ztfi", "u", "g", "r", "i", "z", "y")
BAND_COLORS = (
    "#2A9D8F", "#E63946", "#F4A261", "#457B9D", "#1B9E77",
    "#D62828", "#E9C46A", "#8338EC", "#264653",
)
VALUE_COL = 1
ERROR_COL = 2
N_BANDS = len(BAND_NAMES)
DROP_UPPER_LIMITS = True  # matches training for the realistic (context) stream
FILELIST_DIR = "/net/sescratch1/exempt/artimis/atoivonen/filelists"
# npz reader threads and how many objects they may read ahead of the model.
IO_WORKERS = 8
IO_PREFETCH = 32
# Per-split record of the inputs that produced its scored CSVs, so a re-run with
# the same checkpoint and settings reloads them instead of re-evaluating.
EVAL_META_NAME = "eval_meta.json"
BAND_INDEX = {name: b for b, name in enumerate(BAND_NAMES)}
# Rubin red bands whose pooled bias the checkpoint sweep tracks: from epoch 95
# to 145, study 206's average RMSE fell while these drifted faint (+0.10..+0.14).
RED_BANDS = ("i", "z", "y")
# Validation metrics (lower is better) --select_metric can rank checkpoints by.
SELECT_METRICS = ("uniform_rmse", "dense_rmse")
SWEEP_CSV_NAME = "checkpoint_sweep_val.csv"


def study_tag(study: int) -> str:
    """Zero-padded study id used in default paths."""
    return f"{int(study):03d}"


def resolve_best_checkpoint(run_dir: str, tag: str, max_epoch: int) -> tuple:
    """Pick the lowest-median-val-loss checkpoint at or below ``max_epoch``.

    The training loop writes a per-epoch validation record CSV
    (``validation_study{tag}_epoch{NNNN}.csv``, columns ``epoch, batch, loss``)
    and a per-epoch checkpoint (``study{tag}_modelState_epoch{NNNN}.pth``) in the
    run directory. Rather than blindly loading a fixed epoch, this ranks every
    epoch that (a) has a readable val record, (b) is ``<= max_epoch``, and (c) has
    a checkpoint on disk, by MEDIAN validation loss -- the same statistic
    ``update_best_checkpoint`` uses -- and returns the best one.

    Validation loss is the trained objective and a proxy (not identical) for the
    late-time RMSE the studies are ranked on, so this picks the best-generalizing
    epoch within the requested budget instead of the last/arbitrary one. The
    ``<= max_epoch`` cap lets a caller reproduce an earlier read or bound the
    search to a finished-training horizon.

    Args:
        run_dir (str): Directory holding the checkpoints and val record CSVs.
        tag (str): Zero-padded study id (e.g. ``"125"``).
        max_epoch (int): Only consider epochs at or below this value.

    Returns:
        tuple: ``(best_epoch, best_loss, best_ckpt_path)``, or
        ``(None, None, None)`` when no val record + checkpoint pair qualifies (the
        caller then falls back to the fixed-epoch path).
    """
    val_glob = os.path.join(run_dir, f"validation_study{tag}_epoch*.csv")
    med = _epoch_median_val_losses(val_glob)
    if not med:
        return None, None, None

    best_epoch, best_loss, best_path = None, None, None
    for ep in sorted(med):
        if ep > max_epoch:
            continue
        ckpt = os.path.join(run_dir, f"study{tag}_modelState_epoch{ep:04d}.pth")
        if not os.path.exists(ckpt):
            continue
        if best_loss is None or med[ep] < best_loss:
            best_epoch, best_loss, best_path = ep, med[ep], ckpt

    return best_epoch, best_loss, best_path


def _stem(path: str) -> str:
    """Return the object identifier: filename without directory or extension."""
    return os.path.splitext(os.path.basename(path))[0]


def read_merged_stream(
    npz_path: str, drop_upper_limits: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Read one file's merged, time-sorted event stream in ABSOLUTE MJD.

    Unlike the training dataset, times are NOT relativized here, so streams from
    two directories (realistic and dense) remain on a common absolute clock.

    Args:
        npz_path (str): Path to the light-curve npz.
        drop_upper_limits (bool): Drop non-detections (non-finite error) so the
            realistic context stream matches training. The dense set is all
            detections, so this is a no-op there. When False, upper limits are
            KEPT and flagged in the returned ``is_ul`` array (for models trained
            with ``upper_limit_channel``).

    The file's filter set (PS1/SDSS or LSST keys) is matched from its members;
    both map to the same band indices.

    Returns:
        (times, values, bands, is_ul, redshift): absolute MJD, raw magnitude,
        band index, upper-limit flag (1.0 for a non-detection); each [N] and
        sorted by time. ``redshift`` is the object's physical redshift parsed
        from ``injection_parameters`` (a per-object constant; ``nan`` if absent).
        Empty arrays (and ``nan`` redshift) if the file has no usable events.
    """
    data = np.load(npz_path, allow_pickle=True)
    redshift = np.nan
    if "injection_parameters" in data.files:
        try:
            inj = json.loads(str(data["injection_parameters"][0]))
            redshift = float(inj.get("redshift", np.nan))
        except (ValueError, KeyError, TypeError):
            redshift = np.nan
    times, values, bands, is_ul = [], [], [], []
    for band_idx, key in enumerate(match_band_keys(data.files)):
        if key not in data.files:
            continue
        arr = data[key]
        if arr.size == 0:
            continue
        detected = np.isfinite(arr[:, ERROR_COL])
        if drop_upper_limits:
            arr = arr[detected]
            detected = detected[detected]  # all True after the mask
            if arr.shape[0] == 0:
                continue
        times.append(arr[:, 0].astype(np.float64))
        values.append(arr[:, VALUE_COL].astype(np.float32))
        bands.append(np.full(arr.shape[0], band_idx, dtype=np.int64))
        is_ul.append((~detected).astype(np.float32))
    data.close()

    if not times:
        empty_f = np.empty(0, dtype=np.float64)
        return (
            empty_f,
            empty_f.astype(np.float32),
            np.empty(0, dtype=np.int64),
            empty_f.astype(np.float32),
            redshift,
        )

    times = np.concatenate(times)
    values = np.concatenate(values)
    bands = np.concatenate(bands)
    is_ul = np.concatenate(is_ul)
    order = np.argsort(times, kind="stable")
    return times[order], values[order], bands[order], is_ul[order], redshift


def _stem_to_path(data_glob: str) -> dict:
    """Map object stem -> file path for all files matched by a glob."""
    import glob

    return {_stem(f): f for f in glob.glob(data_glob)}


# Largest forward batch known to fit the backbone's 32-bit conv indexing
# (lowered by _batched_forward on overflow).
_FORWARD_BATCH_LIMIT = [256]


def _batched_forward(
    model: torch.nn.Module,
    x: torch.Tensor,
    lead_times: np.ndarray,
    device: torch.device,
    max_batch: int = 256,
    return_quantiles: bool = False,
) -> np.ndarray:
    """Predict all bands for many lead times in one (chunked) forward pass.

    The context ``x`` (shape [1, D]) is fixed; only the lead time varies. Tiling
    ``x`` to the batch dimension and passing a Dt vector runs every lead time
    together instead of one-at-a-time, which is dramatically faster on GPU and
    numerically identical to the per-point loop. Chunked at ``max_batch`` so a
    long lead-time sweep cannot exhaust GPU memory.

    Args:
        model: The 9-band scalar-temporal LodeRunner.
        x (torch.Tensor): Context input of shape [1, D].
        lead_times (np.ndarray): 1-D array of lead times (days).
        device (torch.device): Device to run on.
        max_batch (int): Maximum lead times evaluated per forward pass.
        return_quantiles (bool): When True and the model has a quantile head,
            return the FULL quantile axis [len(lead_times), n_quantiles, N_BANDS]
            instead of collapsing to the median. For a point head the axis is
            length 1. Used by the DIRECT scoring path to emit 0.1/0.9 bands; the
            curve sweep and rollout leave it False (median point forecast).

    Returns:
        np.ndarray: Normalized predictions, shape [len(lead_times), N_BANDS] when
        ``return_quantiles`` is False, else [len(lead_times), Q, N_BANDS].
    """
    lead_times = np.asarray(lead_times, dtype=np.float32)
    median_idx = getattr(model, "median_idx", 0)
    # The backbone runs on a large pseudo-image per row, so a full chunk can
    # overflow the conv's 32-bit indexing (Swin) or GPU memory (the ViT patch
    # embed alone is ~0.5 GiB per row: each channel -> 8960 x 2304 tokens). Halve
    # the chunk until it fits and remember the size that worked for later calls.
    max_batch = min(max_batch, _FORWARD_BATCH_LIMIT[0])
    chunks = []
    with torch.inference_mode():
        start = 0
        while start < lead_times.shape[0]:
            chunk = lead_times[start : start + max_batch]
            x_batch = x.expand(chunk.shape[0], -1)
            Dt = torch.tensor(chunk, dtype=torch.float32, device=device)
            oom = False
            try:
                pred = model(x_batch, in_vars=None, out_vars=None, Dt=Dt)
            except RuntimeError as err:
                oom = isinstance(err, torch.OutOfMemoryError)
                if not (oom or "canUse32BitIndexMath" in str(err)):
                    raise
                if chunk.shape[0] == 1:
                    raise
                max_batch = max(1, chunk.shape[0] // 2)
                _FORWARD_BATCH_LIMIT[0] = max_batch
            if max_batch < chunk.shape[0]:
                # Release the failed attempt's activations (freed once the
                # exception is cleared) before retrying the smaller chunk.
                if oom and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            start += chunk.shape[0]
            # Quantile head returns [B, n_quantiles, N_BANDS]; point head returns
            # [B, N_BANDS]. Normalize to a quantile axis of length >= 1 so the two
            # heads share one code path.
            if pred.dim() == 2:
                pred = pred.unsqueeze(1)  # [B, 1, N_BANDS]
            if not return_quantiles:
                pred = pred[:, median_idx : median_idx + 1, :]  # keep median only
            chunks.append(pred.detach().cpu().numpy())
    out = np.concatenate(chunks, axis=0)  # [P, Q_or_1, N_BANDS]
    if not return_quantiles:
        return out[:, 0, :]  # [P, N_BANDS] -- unchanged contract for callers
    return out  # [P, Q, N_BANDS]


def load_interval_calibration(path):
    """Load per-band interval scales written by ``calibrate_intervals.py``.

    Args:
        path (str): Calibration JSON (``{"interval", "bands": {name: {k_lo,
            k_hi}}}``).

    Returns:
        dict: ``interval`` plus ``k_lo`` / ``k_hi`` arrays in BAND_NAMES order;
        bands absent from the JSON keep a scale of 1 (raw quantiles).
    """
    with open(path) as fh:
        cal = json.load(fh)
    k_lo = np.ones(N_BANDS, dtype=np.float32)
    k_hi = np.ones(N_BANDS, dtype=np.float32)
    for b, name in enumerate(BAND_NAMES):
        if name in cal["bands"]:
            k_lo[b] = cal["bands"][name]["k_lo"]
            k_hi[b] = cal["bands"][name]["k_hi"]
    return {"interval": float(cal["interval"]), "k_lo": k_lo, "k_hi": k_hi}


def interval_bounds(q, levels, median_idx, interval):
    """Lower/upper bounds of a central ``interval`` from the quantile axis.

    When the head emits the exact ``(1 - interval) / 2`` and ``(1 + interval) / 2``
    quantiles they are returned as-is. Otherwise the outer quantiles are widened
    (or narrowed) about the median by the Gaussian ratio
    ``z_{(1+interval)/2} / z_{level}``, separately on each side so any skew in the
    learned band is kept. E.g. a (0.1, 0.5, 0.9) head plotted at 90% scales each
    half-width by 1.645 / 1.282 = 1.28. This is an approximation -- the model only
    learned the quantiles it was trained on.

    Args:
        q (np.ndarray): Predictions with the quantile axis at dim 1, [P, Q, ...].
        levels (list | None): Quantile level of each index on the Q axis.
        median_idx (int): Index of the median on the Q axis.
        interval (float): Central coverage to plot, in (0, 1).

    Returns:
        tuple: ``(low, high, exact)`` -- arrays shaped like ``q[:, 0]`` and whether
        the bounds are learned quantiles (True) or Gaussian-scaled (False).
    """
    n_q = q.shape[1]
    if n_q == 1 or levels is None:
        return q[:, 0], q[:, n_q - 1], True
    lo_p, hi_p = 0.5 * (1.0 - interval), 0.5 * (1.0 + interval)
    levels = [float(v) for v in levels]
    for i, p_lo in enumerate(levels):
        for j, p_hi in enumerate(levels):
            if abs(p_lo - lo_p) < 1e-6 and abs(p_hi - hi_p) < 1e-6:
                return q[:, i], q[:, j], True
    med = q[:, median_idx]
    z_target = NormalDist().inv_cdf(hi_p)
    k_lo = z_target / -NormalDist().inv_cdf(levels[0])
    k_hi = z_target / NormalDist().inv_cdf(levels[-1])
    low = med - k_lo * (med - q[:, 0])
    high = med + k_hi * (q[:, n_q - 1] - med)
    return low, high, False


def _rollout_scored(
    model: torch.nn.Module,
    device: torch.device,
    means: np.ndarray,
    stds: np.ndarray,
    ctx_t0: list,
    ctx_v0: list,
    ctx_b0: list,
    target_t: np.ndarray,
    target_v: np.ndarray,
    target_b: np.ndarray,
    t0: float,
    context_window_days: float,
    max_context_len: int,
    ctx_ul0: list = None,
    obj_redshift: float = np.nan,
) -> list:
    """Autoregressive late-time forecast: feed each prediction back as context.

    Steps through the chronologically-ordered late-time dense targets. At each
    step the trailing-window context is rebuilt from the growing lists, the model
    predicts all bands at the lead time ``target_t[k] - ctx_t[-1]`` (from the last
    FED event, not the fixed last realistic detection), the target band's residual
    is recorded, then the model's own NORMALIZED prediction for that band is
    appended to the context -- matching the training rollout (``pred_obs.detach()``)
    and ``get_rollout_from_stream`` (``pred_norm``). Produces the same per-point
    ``scored`` dicts as the direct path, so plotting/CSV/aggregation are unchanged.

    Args:
        model: The 9-band scalar-temporal LodeRunner.
        device (torch.device): Device to run on.
        means (np.ndarray): Per-band normalization means.
        stds (np.ndarray): Per-band normalization standard deviations.
        ctx_t0 (list): Seed context absolute times (pre-cutoff realistic).
        ctx_v0 (list): Seed context NORMALIZED values (pre-cutoff realistic).
        ctx_b0 (list): Seed context band indices (pre-cutoff realistic).
        target_t (np.ndarray): Late-time dense target absolute times, chronological.
        target_v (np.ndarray): Late-time dense target magnitudes.
        target_b (np.ndarray): Late-time dense target band indices.
        t0 (float): Phase-zero time (first realistic detection).
        context_window_days (float): Trailing lookback W.
        max_context_len (int): Padded context width M.
        ctx_ul0 (list): Seed context upper-limit flags (1.0 for a non-detection),
            or None when the model has no is_upper_limit channel. Fed-back
            predictions are appended with flag 0.0 (a prediction is a detection,
            not a bound).

    Returns:
        list: One scored dict per target (phase/lead_time/band/pred_mag/true_mag/
        residual_mag).
    """
    ul_channel = getattr(model, "upper_limit_channel", False)
    ctx_t = list(ctx_t0)
    ctx_v = list(ctx_v0)
    ctx_b = list(ctx_b0)
    ctx_ul = list(ctx_ul0) if ctx_ul0 is not None else None

    scored = []
    with torch.no_grad():
        for k in range(target_t.shape[0]):
            win = _select_window(
                ctx_t=ctx_t,
                ctx_v=ctx_v,
                ctx_b=ctx_b,
                context_window_days=context_window_days,
                max_context_len=max_context_len,
                ctx_ul=ctx_ul if ul_channel else None,
            )
            if ul_channel:
                win_v, win_t, win_b, win_ul = win
            else:
                win_v, win_t, win_b = win
                win_ul = None
            x = build_context_input(
                win_v=win_v,
                win_t=win_t,
                win_b=win_b,
                context_len=max_context_len,
                n_bands=N_BANDS,
                device=device,
                window_mode=True,
                phase_fourier_bands=getattr(model, "phase_fourier_bands", 0),
                phase0=t0,  # win_t is absolute MJD; first detection at t0
                win_ul=win_ul,
                upper_limit_channel=ul_channel,
                redshift_fourier_bands=getattr(model, "redshift_fourier_bands", 0),
                redshift=obj_redshift,
                redshift_pivot_direct=getattr(
                    model, "redshift_pivot_direct", False
                ),
            )
            # Lead time from the last FED event (the running context tip).
            dt = float(target_t[k]) - float(ctx_t[-1])
            if dt <= 0:
                # Non-increasing time; skip feeding but still score at a tiny dt.
                dt = max(dt, 1e-3)
            Dt = torch.tensor([dt], dtype=torch.float32, device=device)
            pred_t = model(x, in_vars=None, out_vars=None, Dt=Dt)
            # Quantile head returns [B, n_quantiles, N_BANDS]; take the median as
            # the point forecast. Point head returns [B, N_BANDS] (no-op).
            if pred_t.dim() == 3:
                pred_t = pred_t[:, getattr(model, "median_idx", 0), :]
            pred_all = pred_t.reshape(N_BANDS).detach().cpu().numpy()
            band = int(target_b[k])
            pred_norm = float(pred_all[band])
            pred_mag = pred_norm * (stds[band] + EPS) + means[band]
            true_mag = float(target_v[k])
            scored.append(
                {
                    "phase": float(target_t[k]) - t0,
                    "lead_time": dt,
                    "band": band,
                    "pred_mag": float(pred_mag),
                    "true_mag": true_mag,
                    "residual_mag": float(pred_mag) - true_mag,
                }
            )
            # Feed the NORMALIZED prediction back as the next context event. A
            # fed-back prediction is a (pseudo-)detection, never a bound, so its
            # is_upper_limit flag is 0.
            ctx_t.append(float(target_t[k]))
            ctx_v.append(pred_norm)
            ctx_b.append(band)
            if ctx_ul is not None:
                ctx_ul.append(0.0)

    return scored


def eval_object(
    real_stream,
    dense_stream,
    model,
    device,
    means,
    stds,
    context_window_days,
    max_context_len,
    late_time_cutoff_days,
    late_time_max_days,
    uniform_stream: tuple | None = None,
    rollout: bool = False,
    probe_dense_context: bool = False,
    plot_interval: float = 0.9,
    interval_calibration: dict | None = None,
    need_curve: bool = True,
):
    """Score one object's late-time dense truth against a realistic-context forecast.

    Returns a dict with the scored late-time points and a smooth forecast curve,
    or None if the object cannot be evaluated (no realistic context, or no dense
    points in the late-time region).

    The scored/forecast region is the phase band
    ``late_time_cutoff_days < phase <= late_time_max_days`` (phase measured from
    the first realistic detection). Points beyond ``late_time_max_days`` are
    ignored so the forecast is only judged over a horizon we care about.

    Two forecast modes:

    * DIRECT (``rollout=False``, default): the pre-cutoff realistic context is
      fixed, and every late-time point is predicted in one batched pass at its
      true lead time from the last realistic detection. No feedback -- this
      measures the model's raw Dt-conditioned response.
    * AUTOREGRESSIVE (``rollout=True``): the context grows -- at each late-time
      point (chronological order) the model predicts, and its own (normalized)
      prediction is appended to the context before the next step, exactly as the
      training rollout and ``get_rollout_from_stream`` do. Each step's ``Dt`` is
      measured from the last FED event, not the fixed last realistic detection.
      This measures the true inference path (and exposes drift).

    ``interval_calibration`` (from ``load_interval_calibration``) rescales the raw
    outer quantiles per band about the median (``calibrate_intervals.py``). When
    given, scored points gain ``pred_low_cal`` / ``pred_high_cal`` and the plotted
    band is the calibrated one (``plot_interval`` is then ignored).

    ``need_curve=False`` skips the smooth plotting curve (its ``curve_*`` keys
    are None); the scored points are unchanged. Use it for objects that will
    not be plotted.
    """
    r_t, r_v, r_b, r_ul, r_z = real_stream
    d_t, d_v, d_b, d_ul, _d_z = dense_stream

    if r_t.shape[0] < 1 or d_t.shape[0] < 1:
        return None

    # Whether the model consumes an is_upper_limit channel (set at train time).
    # When True the realistic context stream retains its upper limits (flagged);
    # when False they were already dropped at read time.
    ul_channel = getattr(model, "upper_limit_channel", False)

    # Phase zero = the first REALISTIC detection (the observed trigger). Kept as
    # the realistic trigger even under the dense-context probe, so the scored
    # late-time region (below) is IDENTICAL to the normal eval and the RMSE is
    # directly comparable -- only the context SOURCE changes.
    t0 = float(r_t[0])

    # Context source. Normally the realistic stream (matches deployment). Under
    # the dense-context ceiling probe (study 089), the context is drawn from the
    # DENSE stream instead -- the smooth, densely-sampled curve the model was
    # trained on with PROBE_DENSE_CONTEXT=True -- still truncated at the same
    # cutoff below, so it is dense-WITHIN-window, not leakage toward the scored
    # points. drop_upper_limits was already applied when the streams were read.
    if probe_dense_context:
        c_t, c_v, c_b, c_ul = d_t, d_v, d_b, d_ul
    else:
        c_t, c_v, c_b, c_ul = r_t, r_v, r_b, r_ul

    # The cutoff splits context from forecast: the model may only see context
    # detections up to the cutoff phase, and must FORECAST everything after it
    # (scored against the dense truth). Truncating the context here -- rather
    # than feeding the whole stream and only scoring late points -- makes every
    # object forecast from the same phase boundary, instead of from wherever its
    # coverage happens to end. (Without this, a bright/well-covered object whose
    # detections run to ~14 d has an almost-zero forecast horizon and the curve
    # collapses to a stub.)
    ctx_mask = (c_t - t0) <= late_time_cutoff_days
    if not np.any(ctx_mask):
        return None
    r_t_ctx = c_t[ctx_mask]
    r_v_ctx = c_v[ctx_mask]
    r_b_ctx = c_b[ctx_mask]
    r_ul_ctx = c_ul[ctx_mask]
    last_real_t = float(r_t_ctx[-1])

    # Score the forecast only within the phase band cutoff < phase <= max_days.
    d_phase = d_t - t0
    late_mask = (d_phase > late_time_cutoff_days) & (d_phase <= late_time_max_days)
    if not np.any(late_mask):
        return None

    # Seed context from the truncated context stream (realistic, or dense under
    # the probe): trailing window ending at the last pre-cutoff detection,
    # normalized as in training. build_context_input subtracts win_t[0], so
    # absolute times are fine here.
    r_v_norm = (r_v_ctx - means[r_b_ctx]) / (stds[r_b_ctx] + EPS)
    win = _select_window(
        ctx_t=list(r_t_ctx.astype(np.float32)),
        ctx_v=list(r_v_norm.astype(np.float32)),
        ctx_b=list(r_b_ctx),
        context_window_days=context_window_days,
        max_context_len=max_context_len,
        ctx_ul=list(r_ul_ctx.astype(np.float32)) if ul_channel else None,
    )
    if ul_channel:
        win_v, win_t, win_b, win_ul = win
    else:
        win_v, win_t, win_b = win
        win_ul = None
    x = build_context_input(
        win_v=win_v,
        win_t=win_t,
        win_b=win_b,
        context_len=max_context_len,
        n_bands=N_BANDS,
        device=device,
        window_mode=True,
        phase_fourier_bands=getattr(model, "phase_fourier_bands", 0),
        phase0=t0,  # win_t is absolute MJD; first realistic detection at t0
        win_ul=win_ul,
        upper_limit_channel=ul_channel,
        redshift_fourier_bands=getattr(model, "redshift_fourier_bands", 0),
        redshift=r_z,
        redshift_pivot_direct=getattr(model, "redshift_pivot_direct", False),
    )

    # Score each late-time dense point at its true lead time from the last
    # realistic detection. The context ``x`` is fixed for this object, so all
    # lead times are evaluated in a SINGLE batched forward pass (tile x to the
    # batch dimension, pass a Dt vector) instead of one forward per point --
    # numerically identical, but far faster on GPU.
    late_idx = np.nonzero(late_mask)[0]
    lead_times = (d_t[late_idx] - last_real_t).astype(np.float32)
    # Only points strictly after the last realistic detection are forecasts.
    keep = lead_times > 0
    late_idx = late_idx[keep]
    lead_times = lead_times[keep]

    if late_idx.shape[0] == 0:
        return None

    # Uniform-truth points (DIRECT only), scored below. The uniform grid shares
    # epochs across bands: forecast each unique lead time once, then pick each
    # point's band.
    u_idx = None
    if uniform_stream is not None and not rollout:
        u_t, u_v, u_b, _u_ul, _u_z = uniform_stream
        u_phase = u_t - t0
        u_lead = u_t - last_real_t
        u_mask = (
            (u_phase > late_time_cutoff_days)
            & (u_phase <= late_time_max_days)
            & (u_lead > 0)
            & np.isfinite(u_v)
        )
        if np.any(u_mask):
            u_idx = np.nonzero(u_mask)[0]
            uniq, inv = np.unique(
                u_lead[u_idx].astype(np.float32), return_inverse=True
            )

    # Smooth forecast curve lead times for plotting: 0 to the farthest scored
    # late-time point.
    lead_grid = None
    if need_curve:
        max_dt = float(lead_times.max())
        lead_grid = np.linspace(0.0, max_dt, 60).astype(np.float32)

    # Every lead time above is forecast from the SAME fixed context x, so run
    # them all in ONE batched forward and split the rows afterwards (each row
    # depends only on x and its own Dt). The rollout path builds its own
    # contexts, so only the curve comes from here.
    segments = []
    if not rollout:
        segments.append(lead_times)
    if u_idx is not None:
        segments.append(uniq)
    if lead_grid is not None:
        segments.append(lead_grid)
    all_q = None
    if segments:
        all_q = _batched_forward(
            model, x, np.concatenate(segments), device, return_quantiles=True
        )  # [sum(P), Q, N_BANDS]
    offset = 0
    if not rollout:
        pred_q = all_q[offset : offset + lead_times.shape[0]]
        offset += lead_times.shape[0]
    if u_idx is not None:
        u_q = all_q[offset : offset + uniq.shape[0]][inv]
        offset += uniq.shape[0]
    if lead_grid is not None:
        curve_q = all_q[offset : offset + lead_grid.shape[0]]

    if rollout:
        # AUTOREGRESSIVE: grow the context, feeding each (normalized) prediction
        # back before the next step. Mirrors get_rollout_from_stream and the
        # training rollout. Each step's Dt is from the last FED event's time.
        scored = _rollout_scored(
            model=model,
            device=device,
            means=means,
            stds=stds,
            ctx_t0=list(r_t_ctx.astype(np.float32)),
            ctx_v0=list(r_v_norm.astype(np.float32)),
            ctx_b0=list(r_b_ctx),
            ctx_ul0=(
                list(r_ul_ctx.astype(np.float32)) if ul_channel else None
            ),
            target_t=d_t[late_idx].astype(np.float32),
            target_v=d_v[late_idx].astype(np.float32),
            target_b=d_b[late_idx].astype(np.int64),
            t0=t0,
            context_window_days=context_window_days,
            max_context_len=max_context_len,
            obj_redshift=r_z,
        )
    else:
        # Keep the full quantile axis so the 0.1/0.9 bands can be scored/plotted.
        # For a point head Q == 1 and low/high collapse to the median (no-op).
        # pred_q [P, Q, N_BANDS] came from the shared forward above.
        median_idx = getattr(model, "median_idx", 0)
        n_q = pred_q.shape[1]
        low_idx, high_idx = 0, n_q - 1  # outer quantiles (== median when Q == 1)
        scored = []
        for j, idx in enumerate(late_idx):
            band = int(d_b[idx])
            sb = stds[band] + EPS
            pred_mag = float(pred_q[j, median_idx, band] * sb + means[band])
            pred_low = float(pred_q[j, low_idx, band] * sb + means[band])
            pred_high = float(pred_q[j, high_idx, band] * sb + means[band])
            true_mag = float(d_v[idx])
            point = {
                "phase": float(d_t[idx]) - t0,
                "lead_time": float(lead_times[j]),
                "band": band,
                "pred_mag": pred_mag,
                "pred_low": pred_low,
                "pred_high": pred_high,
                "true_mag": true_mag,
                "residual_mag": pred_mag - true_mag,
            }
            if interval_calibration is not None:
                k_lo = interval_calibration["k_lo"][band]
                k_hi = interval_calibration["k_hi"][band]
                point["pred_low_cal"] = pred_mag - k_lo * (pred_mag - pred_low)
                point["pred_high_cal"] = pred_mag + k_hi * (pred_high - pred_mag)
            scored.append(point)

    # Uniform-truth score (DIRECT only): the same forecast scored against the
    # noise-free, no-limiting-mag uniform grid over the same phase window and the
    # same lead-time rule. The dense truth is survey-depth limited, so it never
    # scores the forecast where an object has faded out of reach (e.g. faint-late
    # ZTF); this does. Diagnostic only -- the dense score stays the headline.
    uniform_scored = None
    if u_idx is not None:
        # u_q [P, Q, N_BANDS] came from the shared forward above.
        u_band = u_b[u_idx].astype(np.int64)
        rows = np.arange(u_idx.shape[0])
        sb = stds[u_band] + EPS
        mb = means[u_band]
        median_idx = getattr(model, "median_idx", 0)
        n_q = u_q.shape[1]
        uniform_scored = {
            "band": u_band,
            "phase": u_phase[u_idx].astype(np.float32),
            "lead_time": u_lead[u_idx].astype(np.float32),
            "pred_mag": u_q[rows, median_idx, u_band] * sb + mb,
            "pred_low": u_q[rows, 0, u_band] * sb + mb,
            "pred_high": u_q[rows, n_q - 1, u_band] * sb + mb,
            "true_mag": u_v[u_idx].astype(np.float32),
        }

    # Smooth forecast curve for plotting, predicting all bands at each lead
    # time of lead_grid (curve_q [60, Q, N_BANDS] from the shared forward).
    curve_phase = curve_mag = curve_low_mag = curve_high_mag = None
    interval_label = None
    if need_curve:
        median_idx = getattr(model, "median_idx", 0)
        n_q = curve_q.shape[1]
        curve = curve_q[:, median_idx, :]  # [60, N_BANDS] median point forecast
        curve_mag = curve * (stds[None, :] + EPS) + means[None, :]
        # Central-interval curves for the shaded uncertainty band (== median
        # when Q==1, so the band has zero width for a point head and nothing is
        # drawn). Only the plot uses plot_interval; the scored CSV keeps the raw
        # outer quantiles so quantile_coverage.py stays valid.
        curve_low, curve_high, interval_exact = interval_bounds(
            curve_q, getattr(model, "quantile_levels", None), median_idx,
            plot_interval,
        )
        curve_low_mag = curve_low * (stds[None, :] + EPS) + means[None, :]
        curve_high_mag = curve_high * (stds[None, :] + EPS) + means[None, :]
        interval_label = (
            f"forecast {plot_interval:.0%}"
            + ("" if interval_exact else " (Gaussian-scaled)")
        )
        if interval_calibration is not None:
            # Calibrated band: per-band scales applied to the RAW outer quantiles.
            raw_low = curve_q[:, 0, :] * (stds[None, :] + EPS) + means[None, :]
            raw_high = (curve_q[:, n_q - 1, :] * (stds[None, :] + EPS)
                        + means[None, :])
            k_lo = interval_calibration["k_lo"][None, :]
            k_hi = interval_calibration["k_hi"][None, :]
            curve_low_mag = curve_mag - k_lo * (curve_mag - raw_low)
            curve_high_mag = curve_mag + k_hi * (raw_high - curve_mag)
            interval_label = (
                f"forecast {interval_calibration['interval']:.0%} (calibrated)"
            )
        curve_phase = (last_real_t - t0) + lead_grid
        curve_mag = curve_mag.astype(np.float32)
        curve_low_mag = curve_low_mag.astype(np.float32)
        curve_high_mag = curve_high_mag.astype(np.float32)

    # Optional uniform-grid "true curve" for plotting, phase-aligned to the same
    # t0 (first realistic detection) so it overlays in the same frame. Never
    # scored or fed to the model -- it is the noise-free, no-limiting-mag target
    # curve, shown so the forecast is readable even where the survey-limited
    # dense truth goes dark.
    uniform = None
    if uniform_stream is not None:
        u_t, u_v, u_b, _u_ul, _u_z = uniform_stream
        if u_t.shape[0] > 0:
            uniform = (u_t - t0, u_v, u_b)

    return {
        "scored": scored,
        "uniform_scored": uniform_scored,
        "t0": t0,
        "last_real_t": last_real_t,
        "curve_phase": curve_phase,
        "curve_mag": curve_mag,
        "curve_low_mag": curve_low_mag,
        "curve_high_mag": curve_high_mag,
        "interval_label": interval_label,
        # Only the pre-cutoff realistic detections were shown to the model, so
        # plot those as the context (not the full realistic stream).
        "real": (r_t_ctx - t0, r_v_ctx, r_b_ctx),
        "dense": (d_t - t0, d_v, d_b),
        "uniform": uniform,
        # Right edge for plotting: the scored horizon. Beyond this the forecast
        # is unsupervised extrapolation, so it is not shown.
        "plot_max_phase": late_time_max_days,
    }


def plot_object(result, stem, outpath):
    """Plot realistic context, dense truth, and the late-time forecast per band."""
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    axes = axes.ravel()
    r_ph, r_v, r_b = result["real"]
    d_ph, d_v, d_b = result["dense"]
    uniform = result.get("uniform")
    # Show only the scored horizon; the forecast beyond it is unsupervised
    # extrapolation (where the late-time upturn artifact lives).
    plot_max = result.get("plot_max_phase")

    for b in range(N_BANDS):
        ax = axes[b]
        rm = r_b == b
        dm = d_b == b
        # Clip the dense-truth scatter to the plotted horizon as well.
        if plot_max is not None:
            dm = dm & (d_ph <= plot_max)
        if np.any(dm):
            ax.scatter(d_ph[dm], d_v[dm], s=14, c="0.6", label="dense truth")
        # Uniform-grid true curve: continuous line so forecast-vs-truth reads as
        # curve-vs-curve, including where the survey-limited dense truth has no
        # points. Clip to the plotted horizon and sort by phase for a clean line.
        if uniform is not None:
            u_ph, u_v, u_b = uniform
            um = u_b == b
            if plot_max is not None:
                um = um & (u_ph <= plot_max)
            if np.any(um):
                order = np.argsort(u_ph[um])
                ax.plot(
                    u_ph[um][order], u_v[um][order],
                    c="0.4", lw=1.0, ls="--", alpha=0.9, label="uniform truth",
                )
        if np.any(rm):
            ax.scatter(
                r_ph[rm], r_v[rm], s=26, c=BAND_COLORS[b],
                edgecolor="k", linewidth=0.4, label="realistic ctx",
            )
        # Shaded central interval (--plot_interval) when the model has a quantile
        # head. For a point head low == high == median, so skip a zero-width band.
        c_low = result.get("curve_low_mag")
        c_high = result.get("curve_high_mag")
        if (
            c_low is not None
            and c_high is not None
            and np.any(np.abs(c_high[:, b] - c_low[:, b]) > 1e-6)
        ):
            ax.fill_between(
                result["curve_phase"], c_low[:, b], c_high[:, b],
                color=BAND_COLORS[b], alpha=0.2, linewidth=0,
                label=result.get("interval_label", "forecast interval"),
            )
        ax.plot(
            result["curve_phase"], result["curve_mag"][:, b],
            c=BAND_COLORS[b], lw=1.6, label="forecast",
        )
        ax.invert_yaxis()  # magnitudes: brighter is smaller
        if plot_max is not None:
            ax.set_xlim(right=plot_max)
        ax.set_title(BAND_NAMES[b], fontsize=9)
        if b == 0:
            ax.legend(fontsize=7, loc="best")

    fig.suptitle(f"Dense late-time forecast: {stem}")
    fig.supxlabel("Phase from first realistic detection [days]")
    fig.supylabel("Magnitude")
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


def get_args():
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=int, default=24)
    p.add_argument(
        "--epoch",
        type=int,
        default=500,
        help="Epoch BUDGET. When --ckpt is not given, the eval loads the "
        "lowest-median-val-loss checkpoint at or below this epoch (see "
        "resolve_best_checkpoint), NOT necessarily this exact epoch. Pass "
        "--exact_epoch to force the literal epoch instead.",
    )
    p.add_argument(
        "--exact_epoch",
        action="store_true",
        help="Load exactly --epoch's checkpoint (the legacy behavior) instead "
        "of the best val-loss checkpoint at or below it. Ignored when --ckpt is "
        "given explicitly.",
    )
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument(
        "--use_ema",
        action="store_true",
        help="Overlay the EMA (Polyak) shadow of the trainable params instead "
        "of the raw weights. Falls back to raw weights if the checkpoint has "
        "no EMA shadow.",
    )
    p.add_argument(
        "--realistic_glob",
        type=str,
        default=None,
        help="Glob for the realistic light-curve files (observing context). "
        "Default: the realistic set of the checkpoint's band keys (rubin_ztf_* "
        "for the PS1-era models, rubin_lsst_ztf_* for LSST); likewise for "
        "--dense_glob and --uniform_glob.",
    )
    p.add_argument(
        "--dense_glob",
        type=str,
        default=None,
        help="Glob for the dense light-curve files (late-time truth). Defaults to "
        "the dense set of the checkpoint's band keys (rubin_ztf_dense_* / "
        "rubin_lsst_ztf_dense_*), whose Rubin bands reach ~11-12 d median so "
        "the 2->10 d scored region is well covered.",
    )
    p.add_argument(
        "--uniform_glob",
        type=str,
        default=None,
        help="Optional glob for a UNIFORM-grid, noise-free, no-limiting-mag "
        "companion set (same objects/seed, sampled on a dense regular phase "
        "grid). When it matches files, each per-object plot overlays this as a "
        "continuous 'true curve' line so the forecast can be read curve-vs-curve "
        "even where the survey-limited dense truth has no detections (e.g. deep "
        "late-time u/g). Also scored as a SECONDARY diagnostic (test split, "
        "DIRECT mode): uniform-truth RMSE/bias per band, split within / beyond "
        "the dense depth, plus latetime_uniform_scored_points.csv. The dense "
        "score stays the headline; never fed to the model. Silently skipped if "
        "no files match.",
    )
    p.add_argument(
        "--test_filelist",
        type=str,
        default=os.path.join(FILELIST_DIR, "kn_rubin_ztf_test.txt"),
        help="Path to the test-split stem list (one object stem per line). Pass "
        "'' to evaluate all objects present in BOTH globs (no calibration).",
    )
    p.add_argument(
        "--norm_stats_path",
        type=str,
        default=None,
        help="Train-only normalization stats the model was trained with. "
        "Default: the checkpoint's norm_stats_path (see resolve_norm_stats_path).",
    )
    p.add_argument(
        "--late_time_cutoff_days",
        type=float,
        default=2.0,
        help="Splits context from forecast. The model sees realistic detections "
        "with phase (from first realistic detection) up to this value, and "
        "forecasts all dense points after it -- the late-time region scored here. "
        "Defaults to 2.0 to match the model's trained context_window_days (a "
        "2-day trailing lookback), so the eval feeds the model the same context "
        "span it saw in training rather than a wider ->3-day slice.",
    )
    p.add_argument(
        "--late_time_max_days",
        type=float,
        default=10.0,
        help="Upper bound (phase from first realistic detection) on the scored "
        "forecast region. Dense points beyond this are ignored, so the forecast "
        "is judged only over cutoff < phase <= this horizon. Study 101: restored "
        "7 -> 10 d (TARGET_HORIZON_DAYS=8, i.e. lead 8 + 2 d context = phase 10) so "
        "the scored region is 2 < phase <= 10, matching the 080/093 champion and "
        "all studies <=094. For a 7 d-horizon model (studies 095-100) pass "
        "--late_time_max_days 7.0 to match its training horizon.",
    )
    p.add_argument("--outdir", type=str, default=None)
    p.add_argument(
        "--max_objects",
        type=int,
        default=0,
        help="Cap the number of objects evaluated (0 = all).",
    )
    p.add_argument(
        "--n_plots",
        type=int,
        default=12,
        help="Number of per-object forecast plots to write.",
    )
    p.add_argument(
        "--plot_interval",
        type=float,
        default=0.9,
        help="Central coverage of the shaded forecast band in the per-object "
        "plots. Uses the learned quantiles when the head emits them exactly; "
        "otherwise Gaussian-scales the outer quantiles about the median (e.g. a "
        "0.1/0.5/0.9 head at 0.9 -> half-widths x1.28). Plot only -- the scored "
        "CSV keeps the raw outer quantiles.",
    )
    p.add_argument(
        "--interval_calibration",
        type=str,
        default=None,
        help="Per-band interval scales JSON from calibrate_intervals.py (fit on "
        "the VALIDATION split). When given, the plots shade the calibrated band "
        "(overriding --plot_interval) and the CSV gains pred_low_cal / "
        "pred_high_cal. The median, and so RMSE, is unchanged. DIRECT mode only. "
        "Reuses a saved JSON instead of fitting (skips --calibrate_filelist).",
    )
    p.add_argument(
        "--calibrate_filelist",
        type=str,
        default=os.path.join(FILELIST_DIR, "kn_rubin_ztf_val.txt"),
        help="Calibration (VALIDATION) split stem list. By default the eval runs "
        "in one go: eval this split, fit per-band interval scales on it "
        "(calibrate_intervals.fit_scales), write <outdir>/interval_calibration."
        "json, then eval + plot the --test_filelist split with the calibrated "
        "band. Must be disjoint from --test_filelist. Skipped with "
        "--no_calibration, --interval_calibration, or --rollout.",
    )
    p.add_argument(
        "--calibration_interval",
        type=float,
        default=0.9,
        help="Target central coverage of the calibrated band.",
    )
    p.add_argument(
        "--calibration_truth",
        choices=("uniform", "dense"),
        default="uniform",
        help="Truth the interval scales are fit against on the calibration split. "
        "'uniform' (default) fits on the noise-free, no-depth-limit grid, so the "
        "band covers the TRUE curve including below the survey limit. 'dense' is "
        "the old behavior: the dense truth stops at ~23 mag in ZTF, so it only "
        "sees too-bright misses and shrinks the faint side of the ZTF band "
        "(study 136: ztfg k_hi 0.34, uniform coverage 0.69). Falls back to "
        "'dense' when --uniform_glob matches no files.",
    )
    p.add_argument(
        "--no_calibration",
        action="store_true",
        help="Skip the calibration split: test eval with the raw quantile band.",
    )
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore saved results. By default a split whose outdir holds scored "
        "CSVs from the SAME checkpoint (path and mtime) and settings is reloaded "
        "instead of re-evaluated (only the per-object plots rerun the model), "
        "and a matching <outdir>/interval_calibration.json is loaded instead of "
        "refit.",
    )
    p.add_argument(
        "--rollout",
        action="store_true",
        help="Score the AUTOREGRESSIVE forecast: feed each prediction back as "
        "context before the next late-time point (the true inference path), "
        "instead of the default DIRECT single-pass forecast from a fixed "
        "pre-cutoff context. Comparing the two isolates rollout drift.",
    )
    p.add_argument(
        "--probe_dense_context",
        action="store_true",
        help="Study 089 dense-context CEILING probe. Build the model's CONTEXT "
        "from the DENSE set (same object, dense_glob) instead of the realistic "
        "set, still truncated at --late_time_cutoff_days (dense-WITHIN-window, "
        "not leakage toward the scored points). Scoring is unchanged (dense truth "
        "at cutoff < phase <= max_days). Use this to eval a model TRAINED with "
        "PROBE_DENSE_CONTEXT=True, so train and eval both feed dense context and "
        "the number is the true dense-context ceiling. NOT the deployable path.",
    )
    p.add_argument(
        "--sweep_epochs",
        type=str,
        default=None,
        help="Select the checkpoint on the VALIDATION split instead of by val "
        "loss. Each listed epoch's checkpoint is scored on --calibrate_filelist "
        "and gets a row in <outdir>/val_sweep/checkpoint_sweep_val.csv. The best "
        "by --select_metric then gets the usual calibration + test eval, and no "
        "other checkpoint is scored on test. Spec: 'start:stop[:step]' (stop "
        "inclusive), a comma list, or both, e.g. '10:300:10' or '95,145,150:300:"
        "50'. Epochs with no checkpoint on disk are skipped. Overrides --epoch / "
        "--exact_epoch; not allowed with --ckpt or --rollout. --max_objects also "
        "caps the sweep. Each checkpoint's val results are cached in "
        "val_sweep/epochNNNN, so a re-run only scores new checkpoints.",
    )
    p.add_argument(
        "--select_metric",
        choices=SELECT_METRICS,
        default="uniform_rmse",
        help="Validation metric (lower is better) that --sweep_epochs selects "
        "on. 'uniform_rmse' (default) is the study headline; 'dense_rmse' is the "
        "survey-depth-limited score.",
    )
    p.add_argument(
        "--sweep_only",
        action="store_true",
        help="Stop after the --sweep_epochs table and selection (no test eval).",
    )
    return p.parse_args()


def _read_stems(path):
    """Stems listed one per line in ``path``."""
    with open(path) as fh:
        return {line.strip() for line in fh if line.strip()}


def check_not_train_objects(args: argparse.Namespace, train_data: dict) -> None:
    """Refuse to score a split that holds the checkpoint's training objects.

    Only applies when the eval reads the population the checkpoint was trained
    on (same realistic directory): stems name the same objects there, and the
    default lists (the 10000 sets' split) would mostly be train objects of a
    model trained on another population's split. Scoring a checkpoint on a
    different population is allowed and only noted.

    Args:
        args (argparse.Namespace): Needs ``realistic_glob``, ``test_filelist``
            and ``calibrate_filelist``.
        train_data (dict): ``model.train_data`` from ``load_9band_model``.
    """
    trained_glob = train_data.get("kn_realistic_glob")
    train_name = train_data.get("train_filelist")
    if not trained_glob or not train_name:
        return  # predates the keys: trained on the 10000 sets' default split
    if os.path.dirname(trained_glob) != os.path.dirname(args.realistic_glob):
        print(f"NOTE: scoring on {os.path.dirname(args.realistic_glob)}, not the "
              f"population the checkpoint was trained on "
              f"({os.path.dirname(trained_glob)}).")
        return
    splits = [("--test_filelist", args.test_filelist),
              ("--calibrate_filelist", args.calibrate_filelist)]
    splits = [(flag, path) for flag, path in splits if path]
    if not splits:
        return
    list_dir = os.path.dirname(splits[0][1]) or FILELIST_DIR
    train_path = os.path.join(list_dir, os.path.basename(train_name))
    if not os.path.exists(train_path):
        print(f"NOTE: the checkpoint's train list {train_path} was not found; "
              "cannot check the splits against it.")
        return
    train_stems = _read_stems(train_path)
    for flag, path in splits:
        overlap = _read_stems(path) & train_stems
        if overlap:
            stem = os.path.basename(train_name).removesuffix("_train.txt")
            raise ValueError(
                f"{len(overlap)} objects of {flag} {path} are TRAIN objects of "
                f"this checkpoint ({train_path}). Pass its own split, e.g. "
                f"--test_filelist {os.path.join(list_dir, stem + '_test.txt')} "
                f"--calibrate_filelist {os.path.join(list_dir, stem + '_val.txt')}."
            )


def _split_stems(args, real_map, dense_map, split_stems):
    """Objects a split evaluates, in eval order.

    Returns:
        tuple: (number of paired in-split objects, the stems actually evaluated
        after the ``--max_objects`` cap).
    """
    stems = sorted(set(real_map) & set(dense_map))
    if split_stems is not None:
        stems = [s for s in stems if s in split_stems]
    n_in_split = len(stems)
    if args.max_objects > 0:
        stems = stems[: args.max_objects]
    return n_in_split, stems


def _split_signature(args, stems, interval_calibration, score_uniform):
    """Everything that determines a split's scored CSVs, as a JSON-able dict.

    Saved results are reused only when this matches exactly. The checkpoint is
    identified by path, size and mtime, so a checkpoint rewritten in place
    (e.g. a re-run study) invalidates the cache.
    """
    ckpt = os.path.realpath(args.ckpt)
    cal = None
    if interval_calibration is not None:
        cal = {
            "interval": float(interval_calibration["interval"]),
            "k_lo": np.asarray(interval_calibration["k_lo"], dtype=float).tolist(),
            "k_hi": np.asarray(interval_calibration["k_hi"], dtype=float).tolist(),
        }
    sig = {
        "ckpt": ckpt,
        "ckpt_size": os.path.getsize(ckpt),
        "ckpt_mtime": os.path.getmtime(ckpt),
        "use_ema": bool(getattr(args, "use_ema", False)),
        "rollout": bool(args.rollout),
        "probe_dense_context": bool(args.probe_dense_context),
        "late_time_cutoff_days": args.late_time_cutoff_days,
        "late_time_max_days": args.late_time_max_days,
        "realistic_glob": args.realistic_glob,
        "dense_glob": args.dense_glob,
        "uniform_glob": args.uniform_glob if score_uniform else None,
        "norm_stats_path": args.norm_stats_path,
        "n_stems": len(stems),
        "stems_sha1": hashlib.sha1("\n".join(stems).encode()).hexdigest(),
        "score_uniform": bool(score_uniform),
        "interval_calibration": cal,
    }
    # Round-trip so it compares equal to a signature read back from disk.
    return json.loads(json.dumps(sig))


def _read_scored_csv(path):
    """Scored points from ``latetime_scored_points.csv`` (run_split's dicts)."""
    scored = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            s = {
                "stem": row["stem"],
                "band": BAND_INDEX[row["band"]],
                "phase": float(row["phase_days"]),
                "lead_time": float(row["lead_time_days"]),
                "pred_mag": float(row["pred_mag"]),
                "pred_low": float(row["pred_low"]),
                "pred_high": float(row["pred_high"]),
                "true_mag": float(row["true_mag"]),
                "residual_mag": float(row["residual_mag"]),
            }
            if "pred_low_cal" in row:
                s["pred_low_cal"] = float(row["pred_low_cal"])
                s["pred_high_cal"] = float(row["pred_high_cal"])
            scored.append(s)
    return scored


def _read_uniform_csv(path):
    """Flat uniform-truth arrays (``_concat_uniform`` form) from its CSV."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    cols = {"phase": "phase_days", "lead_time": "lead_time_days",
            "pred_mag": "pred_mag", "pred_low": "pred_low",
            "pred_high": "pred_high", "true_mag": "true_mag"}
    uni = {k: np.array([float(r[c]) for r in rows], dtype=np.float32)
           for k, c in cols.items()}
    uni["band"] = np.array([BAND_INDEX[r["band"]] for r in rows], dtype=np.int64)
    uni["stem"] = np.array([r["stem"] for r in rows], dtype=object)
    return uni


def _load_cached_split(outdir, signature, split_label):
    """Saved results for ``signature`` in ``outdir``, or None if absent/stale.

    Returns:
        tuple | None: (meta, scored, uni) with ``uni`` None when the split has
        no uniform CSV.
    """
    meta_path = os.path.join(outdir, EVAL_META_NAME)
    csv_path = os.path.join(outdir, "latetime_scored_points.csv")
    uni_path = os.path.join(outdir, "latetime_uniform_scored_points.csv")
    if not (os.path.exists(meta_path) and os.path.exists(csv_path)):
        return None
    with open(meta_path) as fh:
        meta = json.load(fh)
    if meta.get("signature") != signature:
        diff = sorted(k for k in signature
                      if meta.get("signature", {}).get(k) != signature[k])
        print(f"[{split_label}] Saved results in {outdir} are stale (differs in: "
              f"{', '.join(diff)}); re-evaluating.")
        return None
    if meta["has_uniform"] and not os.path.exists(uni_path):
        return None
    uni = _read_uniform_csv(uni_path) if meta["has_uniform"] else None
    return meta, _read_scored_csv(csv_path), uni


def run_split(
    args,
    model,
    device,
    means,
    stds,
    context_window_days,
    max_context_len,
    real_map,
    dense_map,
    uniform_map,
    split_stems,
    outdir,
    split_label,
    interval_calibration=None,
    n_plots=0,
    score_uniform=True,
):
    """Evaluate one split, print its summary, and write its CSV / lead plot.

    Args:
        args: Parsed CLI args (cutoffs, rollout, probe, max_objects, ...).
        model, device, means, stds, context_window_days, max_context_len: The
            loaded model and the encoding it was trained with.
        real_map, dense_map, uniform_map (dict): Stem -> npz path per set.
        split_stems (set | None): Objects to evaluate (None = every paired stem).
        outdir (str): Where the CSV, lead plot, and per-object plots go.
        split_label (str): Name printed in the summary (e.g. "test").
        interval_calibration (dict | None): Per-band scales for the band.
        n_plots (int): Number of per-object plots to write.
        score_uniform (bool): Also score against the uniform-grid truth (when
            ``uniform_map`` has the object) and write its summary and CSV.

    Returns:
        tuple | None: (scored points as dicts with ``stem``, flat uniform-truth
        arrays or None), or None if no points scored.

    Unless ``--recompute``, a split whose ``outdir`` already holds results from
    the same checkpoint and settings (``eval_meta.json``) is reloaded from its
    CSVs instead of re-evaluated; the model only reruns for missing plots.
    """
    os.makedirs(outdir, exist_ok=True)
    n_in_split, stems = _split_stems(args, real_map, dense_map, split_stems)
    print(f"\n[{split_label}] paired & in-split objects: {n_in_split}")

    # When the model was trained with the flagged-UL context channel, the
    # realistic (context) stream must KEEP upper limits so they reach the
    # flagged-context path; otherwise drop them as before. Auto-detected from
    # the checkpoint metadata so eval matches training.
    ul_channel = getattr(model, "upper_limit_channel", False)
    real_drop_ul = DROP_UPPER_LIMITS and not ul_channel

    def evaluate(plots_only=False):
        """Run the model over ``stems``; ``plots_only`` stops after the plots."""
        all_scored = []
        uniform_scored = []  # per-object dicts of arrays (uniform-truth score)
        plot_stems = []
        n_eval = 0
        # The uniform stream only feeds the uniform score and the plots, so it
        # is not read when the split needs neither (the calibration pass).
        read_uniform = score_uniform or n_plots > 0

        def read_streams(stem):
            real_stream = read_merged_stream(real_map[stem], real_drop_ul)
            dense_stream = read_merged_stream(
                dense_map[stem], drop_upper_limits=False
            )
            uniform_stream = None
            if read_uniform and stem in uniform_map:
                uniform_stream = read_merged_stream(
                    uniform_map[stem], drop_upper_limits=False
                )
            return real_stream, dense_stream, uniform_stream

        # Read the npz files on a thread pool, a bounded window ahead of the
        # model, so file IO overlaps the forward passes. Objects are still
        # consumed in stem order, so the output is unchanged.
        with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
            pending = deque()
            next_i = 0
            for stem in stems:
                if plots_only and len(plot_stems) >= n_plots:
                    for fut in pending:
                        fut.cancel()
                    break
                while next_i < len(stems) and len(pending) < IO_PREFETCH:
                    pending.append(pool.submit(read_streams, stems[next_i]))
                    next_i += 1
                real_stream, dense_stream, uniform_stream = (
                    pending.popleft().result()
                )
                result = eval_object(
                    real_stream,
                    dense_stream,
                    model,
                    device,
                    means,
                    stds,
                    context_window_days,
                    max_context_len,
                    args.late_time_cutoff_days,
                    args.late_time_max_days,
                    uniform_stream=uniform_stream,
                    rollout=args.rollout,
                    probe_dense_context=args.probe_dense_context,
                    plot_interval=args.plot_interval,
                    interval_calibration=interval_calibration,
                    # Only plotted objects need the smooth forecast curve.
                    need_curve=len(plot_stems) < n_plots,
                )
                if result is None:
                    continue
                n_eval += 1
                for s in result["scored"]:
                    s["stem"] = stem
                    all_scored.append(s)
                if score_uniform and result["uniform_scored"] is not None:
                    result["uniform_scored"]["stem"] = stem
                    uniform_scored.append(result["uniform_scored"])
                if len(plot_stems) < n_plots:
                    plot_object(
                        result, stem,
                        os.path.join(outdir, f"latetime_{stem}.png"),
                    )
                    plot_stems.append(stem)
        uni = _concat_uniform(uniform_scored) if uniform_scored else None
        return all_scored, uni, n_eval, plot_stems

    signature = _split_signature(args, stems, interval_calibration, score_uniform)
    cached = (None if args.recompute
              else _load_cached_split(outdir, signature, split_label))
    plots_regenerated = False
    if cached is not None:
        meta, all_scored, uni = cached
        n_eval = meta["n_eval"]
        plot_stems = meta["plot_stems"]
        print(f"[{split_label}] Loaded saved results for this checkpoint from "
              f"{outdir} (pass --recompute to re-evaluate).")
        # Fewer saved plots than objects means every object was plotted.
        plots_current = (
            (len(plot_stems) >= n_plots or len(plot_stems) == n_eval)
            and (n_plots == 0 or meta["plot_interval"] == args.plot_interval)
            and all(os.path.exists(os.path.join(outdir, f"latetime_{s}.png"))
                    for s in plot_stems[:n_plots])
        )
        if not plots_current:
            print(f"[{split_label}] Regenerating the {n_plots} per-object plots.")
            plot_stems = evaluate(plots_only=True)[3]
            plots_regenerated = True
        else:
            plot_stems = plot_stems[:n_plots]
    else:
        all_scored, uni, n_eval, plot_stems = evaluate()

    if not all_scored:
        print(f"[{split_label}] No late-time points scored (check the cutoff and "
              "globs).")
        return None

    # Per-band late-time error summary.
    resid = np.asarray([s["residual_mag"] for s in all_scored])
    bands = np.asarray([s["band"] for s in all_scored])
    mode = "AUTOREGRESSIVE rollout" if args.rollout else "DIRECT single-pass"
    print(f"\n[{split_label}] Forecast mode: {mode}")
    print(f"Evaluated {n_eval} objects; {len(all_scored)} late-time points "
          f"(cutoff {args.late_time_cutoff_days} d).")
    print(f"Overall late-time RMSE (mag): {np.sqrt(np.mean(resid**2)):.4f}  "
          f"MAE: {np.mean(np.abs(resid)):.4f}")
    print("Per-band late-time error (mag):")
    for b in range(N_BANDS):
        m = bands == b
        if np.any(m):
            print(f"  {BAND_NAMES[b]:>5}: n={m.sum():5d}  "
                  f"RMSE={np.sqrt(np.mean(resid[m]**2)):.4f}  "
                  f"MAE={np.mean(np.abs(resid[m])):.4f}  "
                  f"bias={np.mean(resid[m]):+.4f}")

    # Error vs lead time (binned) plot.
    lead = np.asarray([s["lead_time"] for s in all_scored])
    fig, ax = plt.subplots()
    edges = np.linspace(0, lead.max(), 11)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rmse_bin = np.full(centers.shape[0], np.nan)
    for i in range(centers.shape[0]):
        m = (lead >= edges[i]) & (lead < edges[i + 1])
        if np.any(m):
            rmse_bin[i] = np.sqrt(np.mean(resid[m] ** 2))
    ax.plot(centers, rmse_bin, "o-", label="dense truth (scored)")
    if uni is not None:
        u_resid = uni["pred_mag"] - uni["true_mag"]
        u_rmse_bin = np.full(centers.shape[0], np.nan)
        for i in range(centers.shape[0]):
            m = (uni["lead_time"] >= edges[i]) & (uni["lead_time"] < edges[i + 1])
            if np.any(m):
                u_rmse_bin[i] = np.sqrt(np.mean(u_resid[m] ** 2))
        ax.plot(centers, u_rmse_bin, "s--", label="uniform truth")
        ax.legend()
    ax.set_xlabel("Lead time from last realistic detection [days]")
    ax.set_ylabel("Late-time forecast RMSE [mag]")
    ax.set_title("Dense late-time forecast error vs lead time")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "latetime_rmse_vs_lead.png"), dpi=130)
    plt.close(fig)

    # Full per-point CSV (already on disk when the results were reloaded).
    csv_path = os.path.join(outdir, "latetime_scored_points.csv")
    uni_csv_path = os.path.join(outdir, "latetime_uniform_scored_points.csv")
    if cached is None:
        write_scored_csv(all_scored, csv_path, interval_calibration is not None)
        if uni is not None:
            write_uniform_csv(uni, uni_csv_path)
        with open(os.path.join(outdir, EVAL_META_NAME), "w") as fh:
            json.dump({
                "signature": signature,
                "n_eval": n_eval,
                "has_uniform": uni is not None,
                "plot_stems": plot_stems,
                "plot_interval": args.plot_interval,
            }, fh, indent=2)
    elif plots_regenerated:
        # Record which objects the new plots cover.
        meta["plot_stems"] = plot_stems
        meta["plot_interval"] = args.plot_interval
        with open(os.path.join(outdir, EVAL_META_NAME), "w") as fh:
            json.dump(meta, fh, indent=2)

    if interval_calibration is not None:
        # Calibrated coverage on THIS split's points (held out when the scales
        # were fit on the validation split).
        true = np.asarray([s["true_mag"] for s in all_scored])
        lo = np.asarray([s["pred_low_cal"] for s in all_scored])
        hi = np.asarray([s["pred_high_cal"] for s in all_scored])
        lo_raw = np.asarray([s["pred_low"] for s in all_scored])
        hi_raw = np.asarray([s["pred_high"] for s in all_scored])
        cov = (true >= lo) & (true <= hi)
        cov_raw = (true >= lo_raw) & (true <= hi_raw)
        if uni is not None:
            # The same scales on the uniform truth, which (unlike the dense
            # truth) reaches below the survey depth.
            k_lo = interval_calibration["k_lo"][uni["band"]]
            k_hi = interval_calibration["k_hi"][uni["band"]]
            u_lo = uni["pred_mag"] - k_lo * (uni["pred_mag"] - uni["pred_low"])
            u_hi = uni["pred_mag"] + k_hi * (uni["pred_high"] - uni["pred_mag"])
            u_true = uni["true_mag"]
            u_cov = (u_true >= u_lo) & (u_true <= u_hi)
            u_cov_raw = (u_true >= uni["pred_low"]) & (u_true <= uni["pred_high"])
            u_faint = u_true > u_hi
        print(f"\n[{split_label}] Interval coverage (target "
              f"{interval_calibration['interval']:.2f}): raw / calibrated"
              + ("  | uniform truth: raw / calibrated, calibrated misses "
                 "fainter / brighter" if uni is not None else ""))

        def _cov_line(name, m, um):
            line = f"  {name:>5}: {cov_raw[m].mean():.3f} / {cov[m].mean():.3f}"
            if uni is not None and np.any(um):
                line += (f"  | {u_cov_raw[um].mean():.3f} / {u_cov[um].mean():.3f}"
                         f"  {u_faint[um].mean():.3f} / "
                         f"{1.0 - u_cov[um].mean() - u_faint[um].mean():.3f}")
            return line

        print(_cov_line("ALL", np.ones_like(cov),
                        None if uni is None else np.ones_like(u_cov)))
        for b in range(N_BANDS):
            m = bands == b
            if np.any(m):
                print(_cov_line(BAND_NAMES[b], m,
                                None if uni is None else uni["band"] == b))

    if uni is not None:
        dense_true = np.asarray([s["true_mag"] for s in all_scored])
        report_uniform(uni, bands, dense_true, split_label)

    if cached is None:
        print(f"\n[{split_label}] Wrote {len(plot_stems)} per-object plots, the "
              f"RMSE-vs-lead plot, {csv_path}"
              + (f", {uni_csv_path}" if uni is not None else "")
              + f" in {outdir}")
    else:
        print(f"\n[{split_label}] Reused {csv_path}"
              + (f" and {uni_csv_path}" if uni is not None else "")
              + f"; {'regenerated' if plots_regenerated else 'kept'} "
              f"{len(plot_stems)} per-object plots; redrew the RMSE-vs-lead plot "
              f"in {outdir}")
    return all_scored, uni


def write_scored_csv(all_scored, csv_path, calibrated):
    """Write the per-point dense-truth score (``latetime_scored_points.csv``)."""
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        cols = ["stem", "band", "phase_days", "lead_time_days",
                "pred_mag", "pred_low", "pred_high", "true_mag", "residual_mag"]
        if calibrated:
            cols += ["pred_low_cal", "pred_high_cal"]
        w.writerow(cols)
        for s in all_scored:
            # pred_low/high present only on the DIRECT quantile path; fall back to
            # the point forecast (rollout path, or a point head) so the columns are
            # always populated.
            row = [
                s["stem"], BAND_NAMES[s["band"]], f"{s['phase']:.4f}",
                f"{s['lead_time']:.4f}", f"{s['pred_mag']:.4f}",
                f"{s.get('pred_low', s['pred_mag']):.4f}",
                f"{s.get('pred_high', s['pred_mag']):.4f}",
                f"{s['true_mag']:.4f}", f"{s['residual_mag']:.4f}",
            ]
            if calibrated:
                row += [f"{s['pred_low_cal']:.4f}", f"{s['pred_high_cal']:.4f}"]
            w.writerow(row)


def _concat_uniform(per_object):
    """Concatenate per-object uniform-truth score dicts into flat arrays."""
    keys = ("band", "phase", "lead_time", "pred_mag", "pred_low", "pred_high",
            "true_mag")
    out = {k: np.concatenate([o[k] for o in per_object]) for k in keys}
    out["stem"] = np.concatenate(
        [np.full(o["band"].shape[0], o["stem"], dtype=object) for o in per_object]
    )
    return out


def dense_depth(dense_true_band: np.ndarray) -> float:
    """One band's dense depth: the 99th percentile of its scored dense truth."""
    return float(np.percentile(dense_true_band, 99))


def report_uniform(uni, dense_bands, dense_true, split_label):
    """Print the uniform-truth score, split at each band's dense-truth depth.

    The dense truth only scores points brighter than the survey depth, so the
    headline RMSE is blind to a forecast that stops fading once an object drops
    out of reach. Scoring against the noise-free uniform grid over the same
    window shows that error. Each band's "dense depth" is the 99th percentile of
    the scored dense truth magnitudes; uniform points fainter than it fall where
    the dense metric has (almost) no points.

    Args:
        uni (dict): Flat uniform-truth arrays from ``_concat_uniform``.
        dense_bands, dense_true (np.ndarray): Band / truth of the dense scored
            points (sets the per-band depth).
        split_label (str): Split name for the printout.
    """
    resid = uni["pred_mag"] - uni["true_mag"]
    print(f"\n[{split_label}] UNIFORM-truth late-time error (same window and lead "
          f"rule; noise-free, no depth limit): {resid.shape[0]} points, "
          f"{np.unique(uni['stem']).shape[0]} objects")
    print(f"Overall uniform RMSE (mag): {np.sqrt(np.mean(resid**2)):.4f}  "
          f"MAE: {np.mean(np.abs(resid)):.4f}  bias: {np.mean(resid):+.4f}")

    def _stats(r):
        if r.shape[0] == 0:
            return f"{'-':>7}{'-':>8}"
        return f"{np.sqrt(np.mean(r**2)):>7.3f}{np.mean(r):>+8.3f}"

    print("Per band: all | within dense depth | beyond dense depth "
          "(RMSE, bias; + = forecast too faint)")
    print(f"  {'band':>5}{'depth':>7}{'n':>8}{'RMSE':>7}{'bias':>8}"
          f"{'n_in':>8}{'RMSE':>7}{'bias':>8}{'n_out':>8}{'RMSE':>7}{'bias':>8}")
    for b in range(N_BANDS):
        m = uni["band"] == b
        dm = dense_bands == b
        if not np.any(m) or not np.any(dm):
            continue
        depth = dense_depth(dense_true[dm])
        beyond = m & (uni["true_mag"] > depth)
        within = m & ~beyond
        print(f"  {BAND_NAMES[b]:>5}{depth:>7.2f}{m.sum():>8d}{_stats(resid[m])}"
              f"{within.sum():>8d}{_stats(resid[within])}"
              f"{beyond.sum():>8d}{_stats(resid[beyond])}")


def write_uniform_csv(uni, csv_path):
    """Write the per-point uniform-truth score."""
    resid = uni["pred_mag"] - uni["true_mag"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stem", "band", "phase_days", "lead_time_days", "pred_mag",
                    "pred_low", "pred_high", "true_mag", "residual_mag"])
        for i in range(resid.shape[0]):
            w.writerow([
                uni["stem"][i], BAND_NAMES[uni["band"][i]],
                f"{uni['phase'][i]:.4f}", f"{uni['lead_time'][i]:.4f}",
                f"{uni['pred_mag'][i]:.4f}", f"{uni['pred_low'][i]:.4f}",
                f"{uni['pred_high'][i]:.4f}", f"{uni['true_mag'][i]:.4f}",
                f"{resid[i]:.4f}",
            ])
    print(f"Wrote {csv_path}")


def load_saved_calibration(path, split_signature, interval):
    """A calibration JSON previously fit on the same split, or None.

    Only JSONs written by ``fit_calibration_from_scored`` qualify: they record
    the calibration split's signature (checkpoint, settings, objects). Refitting
    from the reloaded CSV instead could shift the scales in the last digit (the
    CSV is rounded), which would needlessly invalidate the saved test split.
    """
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        cal = json.load(fh)
    if (cal.get("calibration_split") != split_signature
            or float(cal["interval"]) != float(interval)):
        print(f"Saved {path} does not match this checkpoint/settings; refitting.")
        return None
    print(f"Loaded saved interval calibration {path} (pass --recompute to refit).")
    return load_interval_calibration(path)


def fit_calibration_from_scored(scored, interval, out_path, split_signature=None,
                                uni=None):
    """Fit per-band interval scales on scored points and write the JSON.

    Args:
        scored (list): Scored points from ``run_split`` on the CALIBRATION split.
        interval (float): Target central coverage.
        out_path (str): Calibration JSON to write.
        split_signature (dict | None): The calibration split's signature, saved
            so ``load_saved_calibration`` can reuse the JSON.
        uni (dict | None): The split's flat uniform-truth arrays. When given the
            scales are fit on them instead of the dense points.

    Returns:
        dict | None: The calibration in ``load_interval_calibration`` form, or
        None when the checkpoint has no quantile head (nothing to calibrate).
    """
    from calibrate_intervals import fit_scales, report

    if "pred_low" not in scored[0]:
        print("Checkpoint has no quantile head; skipping interval calibration.")
        return None
    if uni is not None:
        d = {
            "band": np.array(BAND_NAMES, dtype=object)[uni["band"]],
            "med": uni["pred_mag"].astype(np.float64),
            "low": uni["pred_low"].astype(np.float64),
            "high": uni["pred_high"].astype(np.float64),
            "true": uni["true_mag"].astype(np.float64),
        }
    else:
        d = {
            "band": np.array([BAND_NAMES[s["band"]] for s in scored],
                             dtype=object),
            "med": np.array([s["pred_mag"] for s in scored]),
            "low": np.array([s["pred_low"] for s in scored]),
            "high": np.array([s["pred_high"] for s in scored]),
            "true": np.array([s["true_mag"] for s in scored]),
        }
    truth = "uniform" if uni is not None else "dense"
    scales = fit_scales(d, interval)
    report(d, scales, f"Calibration split, {truth} truth (in-sample -- cov cal "
           "~target by construction)")
    with open(out_path, "w") as fh:
        json.dump({"interval": interval, "truth": truth, "bands": scales,
                   "calibration_split": split_signature}, fh, indent=2)
    print(f"Wrote {out_path}")
    return load_interval_calibration(out_path)


def load_eval_inputs(args: argparse.Namespace, device: torch.device) -> dict:
    """Load ``args.ckpt`` and the data it is scored on, as ``run_split`` kwargs.

    Globs and the norm-stats path left unset default to the checkpoint's (and
    are written back to ``args``, so a sweep scores every checkpoint on the
    same files).

    Args:
        args (argparse.Namespace): Parsed CLI args; ``args.ckpt`` must be set.
        device (torch.device): Device the model runs on.

    Returns:
        dict: ``args``, ``model``, ``device``, ``means``, ``stds``,
        ``context_window_days``, ``max_context_len``, ``real_map``,
        ``dense_map`` and ``uniform_map``.
    """
    (
        model,
        _context_len,
        _n_bands,
        context_window_days,
        max_context_len,
    ) = load_9band_model(args.ckpt, device, use_ema=getattr(args, "use_ema", False))

    if context_window_days is None:
        raise ValueError(
            "This eval requires a time-window checkpoint (context_window_days "
            "set); the loaded checkpoint is fixed-count."
        )

    # Data sets and stats follow the checkpoint (the sets it was trained on, else
    # its filter set's 10000 sets) unless given.
    for kind in ("realistic", "dense", "uniform"):
        if getattr(args, f"{kind}_glob") is None:
            setattr(args, f"{kind}_glob",
                    model.train_data.get(f"kn_{kind}_glob")
                    or default_kn_glob(model.band_keys, kind))
    check_not_train_objects(args, model.train_data)
    if args.norm_stats_path is None:
        args.norm_stats_path = model.norm_stats_path
    print(f"Globs: realistic {args.realistic_glob}; dense {args.dense_glob}; "
          f"uniform {args.uniform_glob}")

    # Load the TRAIN-ONLY stats the model was trained with (loaded if present;
    # no eval-set recomputation).
    means, stds = load_or_compute_band_normalization(
        stats_path=args.norm_stats_path,
        band_keys=model.band_keys,
        value_col=VALUE_COL,
        error_col=ERROR_COL,
        drop_upper_limits=DROP_UPPER_LIMITS,
    )
    means = np.asarray(means, dtype=np.float32)
    stds = np.asarray(stds, dtype=np.float32)

    # Pair realistic and dense objects by stem; each split filters these.
    real_map = _stem_to_path(args.realistic_glob)
    dense_map = _stem_to_path(args.dense_glob)

    # Optional uniform-grid plotting companion (same stems). Absent files are
    # fine: the overlay just doesn't appear.
    uniform_map = _stem_to_path(args.uniform_glob) if args.uniform_glob else {}
    if uniform_map:
        print(f"Uniform-grid overlay files: {len(uniform_map)}")
    print(f"Realistic files: {len(real_map)}; dense files: {len(dense_map)}")

    return dict(
        args=args, model=model, device=device, means=means, stds=stds,
        context_window_days=context_window_days, max_context_len=max_context_len,
        real_map=real_map, dense_map=dense_map, uniform_map=uniform_map,
    )


def parse_epoch_spec(spec: str) -> list[int]:
    """Epochs listed by a ``--sweep_epochs`` spec, sorted and de-duplicated.

    Args:
        spec (str): Comma-separated items, each an epoch (``"95"``) or an
            inclusive range ``"start:stop"`` / ``"start:stop:step"``.

    Returns:
        list[int]: The epochs, ascending.
    """
    epochs = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            epochs.add(int(part))
            continue
        fields = [int(x) for x in part.split(":")]
        if len(fields) not in (2, 3) or (len(fields) == 3 and fields[2] <= 0):
            raise ValueError(f"Bad --sweep_epochs range {part!r}; use start:stop:step.")
        step = fields[2] if len(fields) == 3 else 1
        epochs.update(range(fields[0], fields[1] + 1, step))
    if not epochs:
        raise ValueError(f"--sweep_epochs {spec!r} lists no epochs.")
    return sorted(epochs)


def _rmse(r: np.ndarray) -> float:
    """Root mean square of ``r`` (NaN when empty)."""
    return float(np.sqrt(np.mean(r**2))) if r.size else float("nan")


def _mean(r: np.ndarray) -> float:
    """Mean of ``r`` (NaN when empty)."""
    return float(np.mean(r)) if r.size else float("nan")


def _crossfit_coverage(uni: dict, interval: float) -> float:
    """Calibrated uniform-truth coverage with the scales fit out of sample.

    In-sample calibrated coverage is ~``interval`` by construction, so it cannot
    rank checkpoints. Here the val objects are split into two folds by stem;
    each fold is scored with per-band scales fit on the other fold (the same
    ``fit_scales`` the one-shot calibration uses).

    Args:
        uni (dict): Flat uniform-truth arrays from ``_concat_uniform``.
        interval (float): Target central coverage.

    Returns:
        float: Pooled coverage over both folds.
    """
    from calibrate_intervals import apply_scales, fit_scales

    fold_of = {s: i % 2 for i, s in enumerate(sorted(set(uni["stem"])))}
    fold = np.array([fold_of[s] for s in uni["stem"]])
    names = np.array(BAND_NAMES, dtype=object)[uni["band"]]
    med = uni["pred_mag"].astype(np.float64)
    low = uni["pred_low"].astype(np.float64)
    high = uni["pred_high"].astype(np.float64)
    true = uni["true_mag"].astype(np.float64)
    covered = np.zeros(true.shape[0], dtype=bool)
    for k in (0, 1):
        fit, ev = fold != k, fold == k
        if not np.any(fit) or not np.any(ev):
            return float("nan")
        scales = fit_scales({"band": names[fit], "med": med[fit], "low": low[fit],
                             "high": high[fit], "true": true[fit]}, interval)
        ones = {"k_lo": 1.0, "k_hi": 1.0}
        k_lo = np.array([scales.get(n, ones)["k_lo"] for n in names[ev]])
        k_hi = np.array([scales.get(n, ones)["k_hi"] for n in names[ev]])
        lo, hi = apply_scales(med[ev], low[ev], high[ev], k_lo, k_hi)
        covered[ev] = (true[ev] >= lo) & (true[ev] <= hi)
    return float(np.mean(covered))


def checkpoint_metrics(scored: list, uni: dict | None, interval: float) -> dict:
    """Scalar val-split metrics of one checkpoint, for the sweep table.

    Residuals are pred - true (+ = forecast too faint). "Beyond depth" pools
    the uniform points fainter than their band's dense depth (``dense_depth``,
    as in the ``report_uniform`` table): the region the dense score cannot see,
    where a forecast that stops fading shows up as a bright bias.

    Args:
        scored (list): Dense-truth scored points from ``run_split``.
        uni (dict | None): Flat uniform-truth arrays, or None when the split has
            no uniform files (the uniform columns are then NaN).
        interval (float): Target coverage of the cross-fitted calibrated band.

    Returns:
        dict: Metric name -> float. The same keys whether or not ``uni`` is
        given, so every sweep row has the same columns.
    """
    nan = float("nan")
    resid = np.asarray([s["residual_mag"] for s in scored])
    bands = np.asarray([s["band"] for s in scored])
    dense_true = np.asarray([s["true_mag"] for s in scored])
    red = np.isin(bands, [BAND_INDEX[b] for b in RED_BANDS])
    row = {
        "n_objects": len({s["stem"] for s in scored}),
        "n_dense": int(resid.shape[0]),
        "dense_rmse": _rmse(resid),
        "dense_bias": _mean(resid),
        "dense_izy_bias": _mean(resid[red]),
    }
    uniform_keys = ["n_uniform", "uniform_rmse", "uniform_bias", "uniform_izy_bias",
                    "within_rmse", "within_bias", "beyond_frac", "beyond_rmse",
                    "beyond_bias", "cov_raw_uniform", "cov_cal_uniform_crossfit"]
    for name in BAND_NAMES:
        uniform_keys += [f"uniform_rmse_{name}", f"uniform_bias_{name}",
                         f"beyond_rmse_{name}", f"beyond_bias_{name}"]
    row.update(dict.fromkeys(uniform_keys, nan))
    if uni is None:
        return row

    u_resid = (uni["pred_mag"] - uni["true_mag"]).astype(np.float64)
    beyond = np.zeros(u_resid.shape[0], dtype=bool)
    has_depth = np.zeros(u_resid.shape[0], dtype=bool)
    for b, name in enumerate(BAND_NAMES):
        m = uni["band"] == b
        dm = bands == b
        row[f"uniform_rmse_{name}"] = _rmse(u_resid[m])
        row[f"uniform_bias_{name}"] = _mean(u_resid[m])
        if not np.any(m) or not np.any(dm):
            continue
        has_depth |= m
        mb = m & (uni["true_mag"] > dense_depth(dense_true[dm]))
        beyond |= mb
        row[f"beyond_rmse_{name}"] = _rmse(u_resid[mb])
        row[f"beyond_bias_{name}"] = _mean(u_resid[mb])
    within = has_depth & ~beyond
    u_red = np.isin(uni["band"], [BAND_INDEX[b] for b in RED_BANDS])
    row.update({
        "n_uniform": int(u_resid.shape[0]),
        "uniform_rmse": _rmse(u_resid),
        "uniform_bias": _mean(u_resid),
        "uniform_izy_bias": _mean(u_resid[u_red]),
        "within_rmse": _rmse(u_resid[within]),
        "within_bias": _mean(u_resid[within]),
        "beyond_frac": (float(beyond.sum() / has_depth.sum())
                        if has_depth.any() else nan),
        "beyond_rmse": _rmse(u_resid[beyond]),
        "beyond_bias": _mean(u_resid[beyond]),
    })
    # A point head has no band to cover with; leave the coverage NaN.
    if "pred_low" in scored[0]:
        row["cov_raw_uniform"] = float(np.mean(
            (uni["true_mag"] >= uni["pred_low"])
            & (uni["true_mag"] <= uni["pred_high"])
        ))
        row["cov_cal_uniform_crossfit"] = _crossfit_coverage(uni, interval)
    return row


def write_sweep_csv(rows: list, csv_path: str) -> None:
    """Write the per-checkpoint sweep rows (rewritten after every checkpoint)."""
    cols = list(rows[0])
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v)
                        for k, v in r.items()})


def print_sweep_table(rows: list, best_epoch: int, metric: str) -> None:
    """Print the headline sweep columns, marking the selected checkpoint."""
    cols = [("val_loss", "val_loss", "10.4f"), ("dense_rmse", "dense", "10.4f"),
            ("uniform_rmse", "uniform", "10.4f"),
            ("uniform_bias", "u_bias", "+10.3f"),
            ("uniform_izy_bias", "izy_bias", "+10.3f"),
            ("beyond_rmse", "beyond", "10.3f"), ("beyond_bias", "b_bias", "+10.3f"),
            ("cov_raw_uniform", "cov_raw", "10.3f"),
            ("cov_cal_uniform_crossfit", "cov_cal", "10.3f")]
    print(f"\nValidation-split checkpoint sweep (selected on {metric}, * = "
          "selected; uniform truth unless noted; + = forecast too faint; "
          "beyond = fainter than the band's dense depth; cov_cal cross-fitted)")
    print(f"  {'epoch':>6}" + "".join(f"{h:>10}" for _, h, _ in cols))
    for r in rows:
        mark = "*" if r["epoch"] == best_epoch else " "
        cells = "".join(
            f"{'-':>10}" if np.isnan(r[k]) else f"{r[k]:{fmt}}"
            for k, _, fmt in cols
        )
        print(f" {mark}{r['epoch']:>6}{cells}")


def sweep_checkpoints(
    args: argparse.Namespace,
    device: torch.device,
    run_dir: str,
    tag: str,
    val_filelist: str | None,
    test_stems: set | None,
) -> dict:
    """Score each ``--sweep_epochs`` checkpoint on the validation split.

    Writes ``<outdir>/val_sweep/checkpoint_sweep_val.csv`` (one row per
    checkpoint, from ``checkpoint_metrics``) and ``selection.json``, prints the
    table, and returns the row with the lowest ``--select_metric``. Nothing is
    scored on the test split here.

    Args:
        args (argparse.Namespace): Parsed CLI args. ``args.ckpt`` is set to each
            checkpoint in turn (the caller sets the selected one afterwards).
        device (torch.device): Device the models run on.
        run_dir (str): Directory holding the per-epoch checkpoints and val
            record CSVs.
        tag (str): Zero-padded study id.
        val_filelist (str | None): Validation-split stem list (the
            ``--calibrate_filelist`` as given, before calibration is resolved).
        test_stems (set | None): Test-split stems, to check the validation
            split is disjoint from them.

    Returns:
        dict: The selected row (``epoch``, ``ckpt`` and the metrics).
    """
    if not val_filelist or not os.path.exists(val_filelist):
        raise FileNotFoundError(
            "--sweep_epochs scores the validation split given by "
            f"--calibrate_filelist, which was not found: {val_filelist!r}"
        )
    val_stems = _read_stems(val_filelist)
    if test_stems is not None and val_stems & test_stems:
        raise ValueError(
            f"{len(val_stems & test_stems)} objects are in both "
            "--calibrate_filelist and --test_filelist; the sweep must select on "
            "objects disjoint from test."
        )
    metric = args.select_metric
    epochs = parse_epoch_spec(args.sweep_epochs)
    val_loss = _epoch_median_val_losses(
        os.path.join(run_dir, f"validation_study{tag}_epoch*.csv")
    )
    sweep_dir = os.path.join(args.outdir, "val_sweep")
    os.makedirs(sweep_dir, exist_ok=True)
    csv_path = os.path.join(sweep_dir, SWEEP_CSV_NAME)
    print(f"Checkpoint sweep on the validation split {val_filelist}: "
          f"epochs {epochs[0]}..{epochs[-1]} ({len(epochs)} listed), selecting on "
          f"{metric}.")

    rows = []
    for ep in epochs:
        ckpt = os.path.join(run_dir, f"study{tag}_modelState_epoch{ep:04d}.pth")
        if not os.path.exists(ckpt):
            print(f"[sweep] epoch {ep}: no checkpoint at {ckpt}; skipping.")
            continue
        print(f"\n[sweep] epoch {ep}: {ckpt}")
        args.ckpt = ckpt
        inputs = load_eval_inputs(args, device)
        result = run_split(
            **inputs, split_stems=val_stems,
            outdir=os.path.join(sweep_dir, f"epoch{ep:04d}"),
            split_label=f"val epoch {ep}", n_plots=0, score_uniform=True,
        )
        # Free this checkpoint before the next one loads.
        del inputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if result is None:
            continue
        scored, uni = result
        rows.append({"epoch": ep, "ckpt": ckpt,
                     "val_loss": float(val_loss.get(ep, float("nan"))),
                     **checkpoint_metrics(scored, uni, args.calibration_interval)})
        write_sweep_csv(rows, csv_path)

    if not rows:
        raise ValueError(f"No --sweep_epochs checkpoint scored any point in {run_dir}.")
    ranked = [r for r in rows if not np.isnan(r[metric])]
    if not ranked:
        raise ValueError(
            f"--select_metric {metric} is NaN for every checkpoint (no uniform "
            "files?); use --select_metric dense_rmse."
        )
    best = min(ranked, key=lambda r: r[metric])
    print_sweep_table(rows, best["epoch"], metric)
    print(f"\nSelected epoch {best['epoch']} ({metric} {best[metric]:.4f} on the "
          f"validation split): {best['ckpt']}")
    print(f"Wrote {csv_path}")
    if best["epoch"] == rows[-1]["epoch"]:
        print("Note: the selected checkpoint is the LAST one swept, so the val "
              "metric may still be improving.")
    with open(os.path.join(sweep_dir, "selection.json"), "w") as fh:
        json.dump({"select_metric": metric, "epoch": best["epoch"],
                   "value": best[metric], "ckpt": best["ckpt"],
                   "validation_filelist": val_filelist,
                   "swept_epochs": [r["epoch"] for r in rows]}, fh, indent=2)
    return best


def main():
    """Run the dense late-time evaluation.

    By default the whole post-training pass runs in one go on ONE checkpoint:
    pick it (best val loss unless --exact_epoch / --ckpt), eval the calibration
    (validation) split, fit per-band interval scales on it, then eval + plot the
    test split with the calibrated band. With --sweep_epochs the checkpoint is
    instead the best of the listed epochs on validation-split metrics
    (``sweep_checkpoints``). Steps already done for the same checkpoint and
    settings are loaded from disk (``--recompute`` redoes them).
    """
    args = get_args()
    tag = study_tag(args.study)
    run_dir = f"runs/study_{tag}"
    if args.sweep_epochs is not None:
        if args.ckpt is not None:
            raise ValueError("--sweep_epochs selects the checkpoint; drop --ckpt.")
        if args.rollout:
            raise ValueError("--sweep_epochs scores the DIRECT forecast only.")
    elif args.ckpt is None:
        fixed_ckpt = os.path.join(
            run_dir, f"study{tag}_modelState_epoch{args.epoch:04d}.pth"
        )
        if args.exact_epoch:
            args.ckpt = fixed_ckpt
            print(f"Using exact epoch {args.epoch}: {args.ckpt}")
        else:
            best_epoch, best_loss, best_path = resolve_best_checkpoint(
                run_dir, tag, args.epoch
            )
            if best_path is not None:
                args.ckpt = best_path
                print(
                    f"Best val-loss checkpoint at or below epoch {args.epoch}: "
                    f"epoch {best_epoch} (median val loss {best_loss:.6f}) -> "
                    f"{args.ckpt}"
                )
            else:
                # No usable val records (e.g. records not co-located, or an old
                # run): fall back to the literal epoch so the eval still runs.
                args.ckpt = fixed_ckpt
                print(
                    f"No val records found under {run_dir}; falling back to the "
                    f"exact epoch {args.epoch}: {args.ckpt}"
                )
    if args.outdir is None:
        args.outdir = f"runs/study_{tag}/dense_latetime_eval_9band"
    os.makedirs(args.outdir, exist_ok=True)

    if not args.test_filelist:
        args.test_filelist = None
    # The sweep always selects on the validation split, even when the interval
    # calibration below is switched off.
    val_filelist = args.calibrate_filelist
    if args.rollout and args.interval_calibration is not None:
        raise ValueError("--interval_calibration applies to DIRECT mode only.")
    # One-shot calibration is the default; a reused JSON, --no_calibration, the
    # rollout path (no quantile band), or an unrestricted test set turn it off.
    if (args.no_calibration or args.interval_calibration is not None
            or args.rollout or args.test_filelist is None
            or not args.calibrate_filelist):
        args.calibrate_filelist = None
    elif not os.path.exists(args.calibrate_filelist):
        raise FileNotFoundError(
            f"--calibrate_filelist {args.calibrate_filelist} not found (pass "
            "--no_calibration to skip calibration)."
        )
    print("Calibration split: "
          + (args.calibrate_filelist or "none (raw quantile band)"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_stems = (_read_stems(args.test_filelist)
                  if args.test_filelist is not None else None)

    if args.sweep_epochs is not None:
        best = sweep_checkpoints(args, device, run_dir, tag, val_filelist,
                                 test_stems)
        args.ckpt = best["ckpt"]
        if args.sweep_only:
            return
        print(f"\nRunning the calibration + test eval on the selected epoch "
              f"{best['epoch']} only.")

    common = load_eval_inputs(args, device)
    real_map, dense_map = common["real_map"], common["dense_map"]
    uniform_map = common["uniform_map"]
    if args.probe_dense_context:
        print(
            "PROBE_DENSE_CONTEXT: model CONTEXT drawn from the DENSE set "
            f"(truncated at {args.late_time_cutoff_days} d), scored against dense "
            "truth. Dense-context CEILING probe -- NOT the deployable path."
        )

    interval_calibration = None
    if args.calibrate_filelist is not None:
        cal_stems = _read_stems(args.calibrate_filelist)
        overlap = cal_stems & test_stems
        if overlap:
            raise ValueError(
                f"{len(overlap)} objects are in both --calibrate_filelist and "
                "--test_filelist; the calibration split must be disjoint."
            )
        cal_uniform = args.calibration_truth == "uniform"
        if cal_uniform and not uniform_map:
            print("--calibration_truth uniform: --uniform_glob matched no files; "
                  "fitting the interval scales on the dense truth instead.")
            cal_uniform = False
        print(f"Interval scales fit on the {'uniform' if cal_uniform else 'dense'} "
              "truth of the calibration split.")
        cal_json = os.path.join(args.outdir, "interval_calibration.json")
        cal_signature = _split_signature(
            args, _split_stems(args, real_map, dense_map, cal_stems)[1],
            None, score_uniform=cal_uniform,
        )
        if not args.recompute:
            interval_calibration = load_saved_calibration(
                cal_json, cal_signature, args.calibration_interval
            )
        if interval_calibration is None:
            cal_result = run_split(
                **common, split_stems=cal_stems,
                outdir=os.path.join(args.outdir, "calibration_split"),
                split_label="calibration", n_plots=0, score_uniform=cal_uniform,
            )
            if cal_result is None:
                raise ValueError("Calibration split scored no points.")
            cal_scored, cal_uni = cal_result
            if cal_uniform and cal_uni is None:
                print("No calibration object has a uniform file; fitting the "
                      "interval scales on the dense truth instead.")
            interval_calibration = fit_calibration_from_scored(
                cal_scored, args.calibration_interval, cal_json,
                split_signature=cal_signature, uni=cal_uni,
            )
    elif args.interval_calibration is not None:
        interval_calibration = load_interval_calibration(args.interval_calibration)

    if interval_calibration is not None:
        print(
            f"\nInterval calibration ({interval_calibration['interval']:.0%}): "
            + ", ".join(
                f"{BAND_NAMES[b]} {interval_calibration['k_lo'][b]:.2f}/"
                f"{interval_calibration['k_hi'][b]:.2f}"
                for b in range(N_BANDS)
            )
        )

    run_split(
        **common, split_stems=test_stems, outdir=args.outdir, split_label="test",
        interval_calibration=interval_calibration, n_plots=args.n_plots,
    )
    print(f"\nCheckpoint: {args.ckpt}")


if __name__ == "__main__":
    main()
