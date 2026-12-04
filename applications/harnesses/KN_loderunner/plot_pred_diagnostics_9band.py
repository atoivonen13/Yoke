"""Autoregressive rollout diagnostics for the 9-band scalar temporal LodeRunner.

This is the 9-band analogue of ``plot_pred_diagnostics_gri.py``. Rather than
scoring a single next-event prediction, it produces an autoregressive forecast of
the next several observations and feeds the model's own predictions back into the
context, exactly like the g/r/i rollout.

The 9-band data is a merged, time-sorted event stream where each observation
belongs to a single filter. The model, however, emits a prediction for ALL nine
bands at any requested lead time. So a rollout proceeds as:

  1. Start from a context window of ``context_len`` true events.
  2. Predict all 9 bands at the next event's lead time Dt.
  3. The next true event is in one filter; take the model's prediction for that
     filter as the forecast value, append it (with the event's true time and
     band) back into the context, and drop the oldest event.
  4. Repeat for ``n_future_steps``, so later predictions are conditioned on
     earlier predictions.

Because the observation schedule (times + which filter is seen next) is taken
from the truth while the values are fed back from the model, this measures how
well the model forecasts future observations in each filter over a rollout.

At every step the model emits a prediction for ALL nine bands, including bands
with no context and bands not observed at that step. The per-series plots show
this full all-band forecast, overlaid with truth wherever an observation exists.
Only the observed band is fed back into the context and scored against truth.
"""

import argparse
import csv
import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from yoke.models.vit.swin.bomberman import (
    LodeRunner,
    LodeRunnerViT,
    ScalarTemporalConditionedLodeRunner_9band,
)
from yoke.datasets.kilonova_dataset import (
    EPS,
    NINE_BAND_KEYS,
    Kilonova_lc_scalar_context_DataSet_9band,
    default_kn_glob,
    detect_band_keys,
    load_or_compute_band_normalization,
    resolve_norm_stats_path,
)
from yoke.utils.context_selection import window_select_positions
from yoke.utils.ema import ParamEMA
from pub_style import (
    add_style_args,
    pub_band_colors,
    pub_colors,
    pub_dpi,
    pub_fs,
    pub_layout,
    pub_size,
    rc_lw,
    rc_ms,
    styled,
    use_pub_style,
)


matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
plt.rc("font", family="serif")
plt.rcParams["figure.figsize"] = (7, 5)


BAND_NAMES = ("ztfg", "ztfr", "ztfi", "u", "g", "r", "i", "z", "y")
# A list, restyled in place by ``main`` (one style hue per filter).
BAND_COLORS = [
    "#2A9D8F",  # ztfg
    "#E63946",  # ztfr
    "#F4A261",  # ztfi
    "#457B9D",  # u
    "#1B9E77",  # g
    "#D62828",  # r
    "#E9C46A",  # i
    "#8338EC",  # z
    "#264653",  # y
]
VALUE_COL = 1
ERROR_COL = 2
N_BANDS = len(BAND_NAMES)

# Match training: drop upper-limit (non-detection) observations, flagged by a
# non-finite uncertainty in ERROR_COL.
DROP_UPPER_LIMITS = True


def study_tag(study):
    return f"{int(study):03d}"


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Autoregressive rollout diagnostics for the scalar temporal "
            "LodeRunner 9-band model."
        )
    )

    parser.add_argument("--study", type=int, default=24)
    parser.add_argument("--epoch", type=int, default=500)
    parser.add_argument("--ckpt", type=str, default=None)

    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Overlay the EMA (Polyak) shadow of the trainable params instead "
        "of the raw weights. Falls back to raw weights if the checkpoint has "
        "no EMA shadow.",
    )

    parser.add_argument(
        "--N_imgs",
        type=int,
        default=50,
        help="Number of light-curve files to load into the eval dataset.",
    )
    parser.add_argument(
        "--n_future_steps",
        type=int,
        default=15,
        help="Number of future events to forecast autoregressively per series.",
    )
    parser.add_argument(
        "--n_series",
        type=int,
        default=10,
        help="Number of light curves to roll out.",
    )
    parser.add_argument(
        "--teacher_forced",
        action="store_true",
        help="Also compute a teacher-forced rollout (true values fed back "
        "instead of predictions) and overlay it on the free-running rollout to "
        "diagnose compounding rollout error. Off by default.",
    )

    parser.add_argument("--outdir", type=str, default=None)
    parser.add_argument(
        "--fixed_forecast_max_days",
        type=float,
        default=8.0,
        help="Cap on the smooth fixed-context forecast sweep, measured as LEAD "
        "TIME (days past the last context event / anchor) -- NOT phase from "
        "trigger. The sweep would otherwise extend to the last true event of each "
        "curve, well into the unsupervised tail. Relates to the eval's "
        "--late_time_max_days (which is phase-from-trigger) by the context window: "
        "phase = lead + CONTEXT_WINDOW_DAYS. Study 101: default 8 (lead) matches "
        "the 10 d phase horizon (8 + 2 d context) and the model's "
        "TARGET_HORIZON_DAYS=8. For a 7 d-horizon model (095-100) pass 5.",
    )
    parser.add_argument(
        "--norm_stats_path",
        type=str,
        default=None,
        help="Train-only normalization stats the model was trained with. Must "
        "match training so plots use the exact encoding the model saw. Default: "
        "the checkpoint's norm_stats_path (see resolve_norm_stats_path).",
    )
    parser.add_argument(
        "--data_glob",
        type=str,
        default=None,
        help="Glob for the realistic light-curve files to diagnose. Default: the "
        "realistic set of the checkpoint's band keys (rubin_ztf_* for the "
        "PS1-era models, rubin_lsst_ztf_* for LSST).",
    )
    parser.add_argument(
        "--test_filelist",
        type=str,
        default=None,
        help="Path to the test-split stem list (one object stem per line). When "
        "set, diagnostics run ONLY on held-out test objects, so plots are not "
        "leaked by training data. Omit to run over every object in --data_glob.",
    )
    add_style_args(parser)

    return parser.parse_args()


def resolve_paths(args):
    tag = study_tag(args.study)

    if args.ckpt is None:
        args.ckpt = (
            f"runs/study_{tag}/study{tag}_modelState_epoch{args.epoch:04d}.pth"
        )

    if args.outdir is None:
        args.outdir = f"runs/study_{tag}/autoreg_diagnostics_9band"

    return tag


def strip_ddp_prefix(state_dict):
    if any(k.startswith("module.") for k in state_dict.keys()):
        return {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
        }
    return state_dict


def load_9band_model(ckpt_path, device, use_ema: bool = False):
    ckpt = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=False,
    )

    model_args = ckpt["model_args"]
    context_len = ckpt.get("context_len", 5)

    n_bands = ckpt.get("n_bands", N_BANDS)
    backbone_channels = ckpt.get("backbone_channels", 8)
    hidden = ckpt.get("hidden", 64)
    noise_scale = ckpt.get("noise_scale", 0.0)

    # Time-window context mode. When set, the model's first layer is sized by the
    # padded width (max_context_len) and each event carries an extra validity
    # flag. Legacy fixed-count checkpoints fall through to None.
    context_window_days = ckpt.get("context_window_days", None)
    if context_window_days is not None:
        max_context_len = ckpt.get("max_context_len", context_len)
    else:
        max_context_len = context_len

    # 0 for legacy checkpoints (no key) -> Fourier Dt disabled -> matches saved
    # weights so strict load succeeds.
    dt_fourier_bands = ckpt.get("dt_fourier_bands", 0)
    # False for legacy checkpoints (no key) -> absolute head. Adds no params, so
    # it only changes forward() behavior, never the state_dict shape.
    predict_delta = ckpt.get("predict_delta", False)
    # False/3 for legacy checkpoints (no key) -> flat-hold anchor. Derived from
    # x/Dt, so it only changes forward() behavior, never the state_dict shape.
    trend_decay_anchor = ckpt.get("trend_decay_anchor", False)
    trend_slope_k = ckpt.get("trend_slope_k", 3)
    trend_max_offset = ckpt.get("trend_max_offset", None)
    trend_fade_only = ckpt.get("trend_fade_only", False)
    # "mean" for legacy checkpoints (no key) -> global average pool, matching the
    # saved output_head first-layer shape (backbone_channels + dt_extra). The
    # "meanstdmax" head triples the pooled width (3 * backbone_channels), so this
    # MUST match the training config or the strict load fails on output_head.0.
    pool_mode = ckpt.get("pool_mode", "mean")
    # 1 for legacy checkpoints (no key) -> point head. > 1 rebuilds the wider
    # quantile head; the median is extracted downstream as the point forecast.
    n_quantiles = ckpt.get("n_quantiles", 1)
    bypass_backbone = ckpt.get("bypass_backbone", False)
    # None for legacy checkpoints (no key) -> waist == backbone_channels. When
    # set (bypass-only), it widens the trainable "waist", so it changes the
    # conditioner last-layer + output_head first-layer shapes and MUST match.
    bypass_channels = ckpt.get("bypass_channels", None)
    # 0 for legacy checkpoints (no key) -> no phase input. > 0 widens the
    # conditioner first-layer (input_dim + dt_extra + phase_extra), so it MUST
    # match the training config or the strict load fails on conditioner.0.
    phase_fourier_bands = ckpt.get("phase_fourier_bands", 0)
    # False for legacy checkpoints (no key) -> tile+global-pool path with a
    # conditioner/output_head. True (Study 086) uses render + gather + read_head,
    # a DIFFERENT trainable-module set (no conditioner/output_head keys), so this
    # MUST match the training config or the strict load fails.
    spatial_render = ckpt.get("spatial_render", False)
    render_context_days = ckpt.get("render_context_days", None)
    render_horizon_days = ckpt.get("render_horizon_days", 8.0)
    render_splat = ckpt.get("render_splat", 5)
    gather_rows_k = ckpt.get("gather_rows_k", 5)

    # Study 116: whether the color-anchored SED-bottleneck head was used (shared
    # pivot + low-rank color code instead of the flat per-band Linear). Default
    # False so pre-116 checkpoints reconstruct the legacy head byte-identically.
    color_anchored_head = ckpt.get("color_anchored_head", False)
    color_sed_rank = ckpt.get("color_sed_rank", 2)
    color_sed_dt_independent = ckpt.get("color_sed_dt_independent", False)
    color_ztf_tie_twins = ckpt.get("color_ztf_tie_twins", False)

    # Study 123: redshift conditioning scalar. 0 for pre-123 checkpoints (no
    # key) -> no redshift input. > 0 widens the conditioner first-layer, so it
    # MUST match the training config or the strict load fails.
    redshift_fourier_bands = ckpt.get("redshift_fourier_bands", 0)
    redshift_mean = ckpt.get("redshift_mean", 0.0142)
    redshift_std = ckpt.get("redshift_std", 0.00365)
    # Study 125: pivot-direct redshift level term. False for pre-125 checkpoints.
    redshift_pivot_direct = ckpt.get("redshift_pivot_direct", False)

    print("Loaded checkpoint:", ckpt_path)
    print("model_class:", ckpt.get("model_class", "unknown"))
    print("backbone_class:", ckpt.get("backbone_class", "LodeRunner"))
    print("target_type:", ckpt.get("target_type", "unknown"))
    print("context_len:", context_len)
    print("context_window_days:", context_window_days)
    print("max_context_len:", max_context_len)
    print("n_bands:", n_bands)
    band_keys = tuple(ckpt.get("band_keys", NINE_BAND_KEYS))
    print("band_keys:", list(band_keys))
    print("backbone_channels:", backbone_channels)
    print("hidden:", hidden)
    print("dt_fourier_bands:", dt_fourier_bands)
    print("predict_delta:", predict_delta)
    print("trend_decay_anchor:", trend_decay_anchor)
    print("trend_max_offset:", trend_max_offset)
    print("trend_fade_only:", trend_fade_only)
    print("pool_mode:", pool_mode)
    print("n_quantiles:", n_quantiles)
    print("bypass_backbone:", bypass_backbone)
    print("bypass_channels:", bypass_channels)
    print("phase_fourier_bands:", phase_fourier_bands)
    print("redshift_fourier_bands:", redshift_fourier_bands)
    print("redshift_pivot_direct:", redshift_pivot_direct)
    print("spatial_render:", spatial_render)
    print("event_tokens:", ckpt.get("event_tokens", False))
    print("color_anchored_head:", color_anchored_head)
    print("color_sed_rank:", color_sed_rank)
    print("color_sed_dt_independent:", color_sed_dt_independent)
    print("color_ztf_tie_twins:", color_ztf_tie_twins)

    # "LodeRunnerViT" for Study 145+ checkpoints; "LodeRunner" (Swin) otherwise.
    backbone_cls = (
        LodeRunnerViT
        if ckpt.get("backbone_class", "LodeRunner") == "LodeRunnerViT"
        else LodeRunner
    )
    backbone = backbone_cls(**model_args).to(device)
    backbone.noise_scale = noise_scale

    model = ScalarTemporalConditionedLodeRunner_9band(
        backbone=backbone,
        context_len=max_context_len,
        n_bands=n_bands,
        image_size=model_args["image_size"],
        backbone_channels=backbone_channels,
        hidden=hidden,
        context_window_days=context_window_days,
        dt_fourier_bands=dt_fourier_bands,
        predict_delta=predict_delta,
        trend_decay_anchor=trend_decay_anchor,
        trend_slope_k=trend_slope_k,
        trend_max_offset=trend_max_offset,
        trend_fade_only=trend_fade_only,
        pool_mode=pool_mode,
        n_quantiles=n_quantiles,
        bypass_backbone=bypass_backbone,
        bypass_channels=bypass_channels,
        phase_fourier_bands=phase_fourier_bands,
        redshift_fourier_bands=redshift_fourier_bands,
        redshift_mean=redshift_mean,
        redshift_std=redshift_std,
        redshift_pivot_direct=redshift_pivot_direct,
        spatial_render=spatial_render,
        render_context_days=render_context_days,
        render_horizon_days=render_horizon_days,
        render_splat=render_splat,
        gather_rows_k=gather_rows_k,
        color_anchored_head=color_anchored_head,
        color_sed_rank=color_sed_rank,
        color_sed_dt_independent=color_sed_dt_independent,
        color_ztf_tie_twins=color_ztf_tie_twins,
        backbone_dt_in=ckpt.get("backbone_dt_in", 0.25),
        event_tokens=ckpt.get("event_tokens", False),
        event_token_readout=ckpt.get("event_token_readout", 8),
        event_token_no_summary=ckpt.get("event_token_no_summary", False),
    ).to(device)

    state_dict = strip_ddp_prefix(ckpt["model_state_dict"])

    missing, unexpected = model.load_state_dict(state_dict, strict=True)

    print("Loaded ScalarTemporalConditionedLodeRunner_9band checkpoint")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    # Optionally overlay the EMA (Polyak) shadow of the trainable params. The
    # shadow covers only conditioner + output_head, so this is a PARTIAL overlay
    # (never a strict load). Falls back to the raw weights, with a notice, when
    # the checkpoint predates EMA or has none.
    if use_ema:
        ema_sd = ckpt.get("ema_state_dict")
        if ema_sd is None:
            print("--use_ema requested but checkpoint has no ema_state_dict; "
                  "using raw weights.")
        else:
            ema = ParamEMA(
                (
                    (n, p)
                    for n, p in model.named_parameters()
                    if p.requires_grad
                ),
                decay=ckpt.get("ema_decay", 0.99),
            )
            ema.load_state_dict(ema_sd)
            ema.copy_to(model.named_parameters())
            print(f"Overlaid EMA weights ({len(ema_sd)} tensors, "
                  f"decay={ckpt.get('ema_decay', 0.99)}).")
    else:
        print("Using raw (non-EMA) weights.")

    # Quantile levels of the head's output axis, for plotting intervals at the
    # right coverage. Checkpoints that predate the key but have a 3-quantile
    # head were all trained with (0.1, 0.5, 0.9).
    default_levels = [0.1, 0.5, 0.9] if n_quantiles == 3 else None
    model.quantile_levels = ckpt.get("quantile_levels", default_levels)

    # The filter set the model was trained on and its train-only normalization
    # cache (checkpoints that predate the keys are PS1-era).
    model.band_keys = band_keys
    model.norm_stats_path = resolve_norm_stats_path(
        ckpt_path, ckpt.get("norm_stats_path"), band_keys
    )
    print("norm_stats_path:", model.norm_stats_path)
    # The light-curve sets and split it was trained on (None in checkpoints
    # that predate the keys, which all used the 10000 sets).
    model.train_data = {
        k: ckpt.get(k)
        for k in ("kn_realistic_glob", "kn_dense_glob", "kn_uniform_glob",
                  "train_filelist", "validation_filelist")
    }

    model.eval()

    return model, context_len, n_bands, context_window_days, max_context_len


def make_eval_dataset(
    args,
    context_len,
    context_window_days=None,
    max_context_len=None,
    append_redshift=False,
    band_keys=NINE_BAND_KEYS,
):
    # Normalization is the model's (its training filter set); the dataset reads
    # whichever filter set the files carry (same band order in both).
    band_means, band_stds = load_or_compute_band_normalization(
        stats_path=args.norm_stats_path,
        band_keys=band_keys,
        value_col=VALUE_COL,
        error_col=ERROR_COL,
        drop_upper_limits=DROP_UPPER_LIMITS,
    )

    print("Using band normalization:")
    print("band_means:", band_means)
    print("band_stds:", band_stds)

    # Restrict to held-out test objects when a split list is given, so the
    # diagnostics are not leaked by training data.
    object_ids = None
    if getattr(args, "test_filelist", None):
        with open(args.test_filelist) as fh:
            object_ids = {line.strip() for line in fh if line.strip()}
        print(f"Restricting diagnostics to {len(object_ids)} test-split objects.")

    data_files = sorted(glob.glob(args.data_glob))
    if not data_files:
        raise FileNotFoundError(f"--data_glob {args.data_glob!r} matched no files.")
    data_keys = detect_band_keys(data_files[0])
    if data_keys != tuple(band_keys):
        print(f"NOTE: data band keys {list(data_keys)} differ from the model's "
              f"{list(band_keys)}.")

    dataset = Kilonova_lc_scalar_context_DataSet_9band(
        N_imgs=args.N_imgs,
        context_len=context_len,
        band_keys=data_keys,
        value_col=VALUE_COL,
        error_col=ERROR_COL,
        drop_upper_limits=DROP_UPPER_LIMITS,
        means=band_means,
        stds=band_stds,
        context_window_days=context_window_days,
        max_context_len=max_context_len,
        data_glob=args.data_glob,
        object_ids=object_ids,
        append_redshift=append_redshift,
    )

    return dataset, np.asarray(band_means), np.asarray(band_stds)


def build_context_input(
    win_v,
    win_t,
    win_b,
    context_len,
    n_bands,
    device,
    window_mode=False,
    phase_fourier_bands=0,
    phase0=None,
    win_ul=None,
    upper_limit_channel=False,
    redshift_fourier_bands=0,
    redshift=None,
    redshift_pivot_direct=False,
):
    """Build the flattened per-event context input for the model.

    Fixed-count mode (``window_mode=False``): layout per event is
    ``[value, rel_t, one_hot_band(n_bands)]`` (width ``2 + n_bands``), with
    ``rel_t`` measured from the first event in the window and exactly
    ``context_len`` real events, matching the fixed-count dataset path.

    Time-window mode (``window_mode=True``): the (real) events are padded to
    ``context_len`` (= ``max_context_len``) rows and each event gains a validity
    flag, giving ``[value, rel_t, valid, one_hot_band(n_bands)]`` (width
    ``3 + n_bands``). Real events fill the leading rows in time order with
    ``rel_t`` relative to the first real event; padded rows are all-zero with
    ``valid = 0``. This matches ``_getitem_window`` in the dataset.

    Upper-limit channel (``upper_limit_channel=True``, window mode only): an
    ``is_upper_limit`` flag is inserted after ``valid``, giving
    ``[value, rel_t, valid, is_upper_limit, one_hot_band]`` (width ``4 + n_bands``)
    and shifting the band one-hot by one. ``win_ul`` (per-event 0/1) supplies the
    flag; if None it is treated as all-zero. Matches ``_getitem_window`` under
    ``ul_as_flagged_context``.

    Absolute phase (``phase_fourier_bands > 0``): append one trailing scalar,
    the anchor phase in days since the curve's first detection, computed as
    ``win_t[-1] - phase0``. ``phase0`` is REQUIRED when the feature is enabled
    (no default) so no caller can silently pass an absolute-MJD time frame; it
    is the curve's first-detection time in ``win_t``'s own frame (``0.0`` when
    the stream has been relativized, the tracked ``t0`` when it has not). This
    matches the ``anchor_t`` append in ``_getitem_window``.
    """
    win_v = np.asarray(win_v, dtype=np.float32)
    win_t = np.asarray(win_t, dtype=np.float32)
    win_b = np.asarray(win_b, dtype=np.int64)

    if window_mode and upper_limit_channel:
        n_real = win_v.shape[0]
        rel_t = (win_t - win_t[0]).astype(np.float32)
        win_ul = (
            np.zeros(n_real, dtype=np.float32)
            if win_ul is None
            else np.asarray(win_ul, dtype=np.float32)
        )

        per_event = np.zeros((context_len, 4 + n_bands), dtype=np.float32)
        per_event[:n_real, 0] = win_v
        per_event[:n_real, 1] = rel_t
        per_event[:n_real, 2] = 1.0  # validity flag for real events
        per_event[:n_real, 3] = win_ul  # 1.0 for upper limits (bounds)
        per_event[np.arange(n_real), 4 + win_b] = 1.0
    elif window_mode:
        n_real = win_v.shape[0]
        rel_t = (win_t - win_t[0]).astype(np.float32)

        per_event = np.zeros((context_len, 3 + n_bands), dtype=np.float32)
        per_event[:n_real, 0] = win_v
        per_event[:n_real, 1] = rel_t
        per_event[:n_real, 2] = 1.0  # validity flag for real events
        per_event[np.arange(n_real), 3 + win_b] = 1.0
    else:
        rel_t = (win_t - win_t[0]).astype(np.float32)

        band_onehot = np.zeros((context_len, n_bands), dtype=np.float32)
        band_onehot[np.arange(context_len), win_b] = 1.0

        per_event = np.concatenate(
            [win_v[:, None], rel_t[:, None], band_onehot],
            axis=1,
        )

    x_flat = per_event.reshape(-1)
    if phase_fourier_bands > 0:
        if phase0 is None:
            raise ValueError(
                "phase0 is required when phase_fourier_bands > 0; pass the "
                "curve's first-detection time in win_t's frame (0.0 if the "
                "stream is relativized, the tracked t0 otherwise)."
            )
        phase = np.float32(win_t[-1] - phase0)
        x_flat = np.concatenate([x_flat, np.array([phase], dtype=np.float32)])

    # Study 123: append raw physical redshift as the SECOND trailing scalar
    # (fixed order [events, phase, redshift]), matching _getitem_window. The
    # model standardizes it internally, so pass it un-normalized here. Study 125:
    # the pivot-direct level term consumes the SAME trailing scalar with the
    # Fourier bank off, so append whenever EITHER redshift feature is active.
    if redshift_fourier_bands > 0 or redshift_pivot_direct:
        if redshift is None:
            raise ValueError(
                "redshift is required when redshift_fourier_bands > 0; pass "
                "the object's physical redshift (dataset emits it raw)."
            )
        # Mirror the dataset: substitute 0.0 for a missing/non-finite redshift
        # so a file without injection_parameters can't inject NaN into the model.
        z = np.float32(redshift)
        if not np.isfinite(z):
            z = np.float32(0.0)
        x_flat = np.concatenate([x_flat, np.array([z], dtype=np.float32)])

    return torch.tensor(
        x_flat,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)


# Largest forward batch known to fit on the GPU (lowered by _batched_forward on OOM).
_FORWARD_BATCH_LIMIT = [256]


def _batched_forward(model, x, lead_times, n_bands, device, max_batch=256):
    """Predict all bands for many lead times in one (chunked) forward pass.

    The context ``x`` (shape [1, D]) is fixed; only the lead time varies. Tiling
    ``x`` to the batch dimension and passing a Dt vector runs every lead time
    together instead of one-at-a-time, which is dramatically faster on GPU and
    numerically identical to the per-lead-time loop. Chunked at ``max_batch`` so
    a long lead-time sweep cannot exhaust GPU memory.

    Args:
        model: The 9-band scalar-temporal LodeRunner.
        x (torch.Tensor): Context input of shape [1, D].
        lead_times (np.ndarray): 1-D array of lead times (days).
        n_bands (int): Number of bands the model emits.
        device (torch.device): Device to run on.
        max_batch (int): Maximum lead times evaluated per forward pass.

    Returns:
        np.ndarray: Predictions of shape [len(lead_times), n_bands] (normalized).
    """
    lead_times = np.asarray(lead_times, dtype=np.float32)
    out = np.zeros((lead_times.shape[0], n_bands), dtype=np.float32)
    median_idx = getattr(model, "median_idx", 0)
    # A ViT backbone (~0.5 GiB of patch tokens per row) can run out of GPU memory
    # at the full chunk; halve until it fits and remember the size for later calls.
    max_batch = min(max_batch, _FORWARD_BATCH_LIMIT[0])
    with torch.no_grad():
        start = 0
        while start < lead_times.shape[0]:
            chunk = lead_times[start : start + max_batch]
            x_batch = x.expand(chunk.shape[0], -1)
            Dt = torch.tensor(chunk, dtype=torch.float32, device=device)
            try:
                pred = model(x_batch, in_vars=None, out_vars=None, Dt=Dt)
            except torch.OutOfMemoryError:
                if chunk.shape[0] == 1:
                    raise
                max_batch = max(1, chunk.shape[0] // 2)
                _FORWARD_BATCH_LIMIT[0] = max_batch
            if max_batch < chunk.shape[0]:
                torch.cuda.empty_cache()
                continue
            # Quantile head returns [B, n_quantiles, n_bands]; take the median as
            # the point forecast. Point head returns [B, n_bands] (no-op).
            if pred.dim() == 3:
                pred = pred[:, median_idx, :]
            out[start : start + chunk.shape[0]] = (
                pred.reshape(chunk.shape[0], n_bands).detach().cpu().numpy()
            )
            start += chunk.shape[0]
    return out


def _select_window(
    ctx_t, ctx_v, ctx_b, context_window_days, max_context_len, ctx_ul=None
):
    """Select the trailing time-window subset of a growing context.

    Mirrors ``_getitem_window`` in the dataset: keep every event within
    ``context_window_days`` of the most recent context event, then keep the most
    recent ``max_context_len`` if more qualify. Returns (win_v, win_t, win_b) as
    lists in time order (oldest first), or (win_v, win_t, win_b, win_ul) when
    ``ctx_ul`` is provided (upper-limit flag per event, threaded for models built
    with ``upper_limit_channel``).
    """
    ct = np.asarray(ctx_t, dtype=np.float32)
    cv = np.asarray(ctx_v, dtype=np.float32)
    cb = np.asarray(ctx_b, dtype=np.int64)

    anchor_t = ct[-1]
    lo = anchor_t - context_window_days
    sel_idx = np.nonzero(ct >= lo)[0]
    # Anchor-pinned subsample (earliest + anchor always kept) when the window
    # over-fills M -- matches window_select_positions in the dataset/training.
    sel_idx = sel_idx[window_select_positions(sel_idx.shape[0], max_context_len)]

    if ctx_ul is not None:
        cu = np.asarray(ctx_ul, dtype=np.float32)
        return (
            list(cv[sel_idx]),
            list(ct[sel_idx]),
            list(cb[sel_idx]),
            list(cu[sel_idx]),
        )

    return (
        list(cv[sel_idx]),
        list(ct[sel_idx]),
        list(cb[sel_idx]),
    )


def get_rollout_from_stream(
    times,
    values,
    bands,
    model,
    device,
    start_idx,
    n_future_steps,
    context_len,
    n_bands,
    means,
    stds,
    teacher_forced=False,
    window_mode=False,
    context_window_days=None,
    max_context_len=None,
    fixed_forecast_max_days=None,
    obj_redshift=np.nan,
):
    """Autoregressively forecast the next events of one merged event stream.

    Args:
        times (np.ndarray): Relative event times for the file [N].
        values (np.ndarray): Normalized event values [N].
        bands (np.ndarray): Band index per event [N].
        start_idx (int): Index of the first context event.
        n_future_steps (int): Number of future events to forecast.
        context_len (int): Context window length.
        n_bands (int): Number of bands.
        means, stds (np.ndarray): Per-band normalization for denormalizing.
        teacher_forced (bool): If True, feed the TRUE observed value back into
            the context at each step instead of the model's own prediction. This
            isolates one-step-ahead skill from compounding rollout error: a model
            that tracks truth when teacher-forced but drifts when free-running is
            suffering from exposure bias, not a failure to learn the dynamics.

    Returns:
        dict describing the rollout (context, per-step forecasts, per-band MSE).
    """
    t_ref = float(times[start_idx])

    # Anchor phase = days since the curve's first detection. events_per_file
    # times are file-relative (times -= times.min()), so this stream's frame
    # already has first-detection at 0.0 -> phase0 = 0.0.
    phase_fourier_bands = getattr(model, "phase_fourier_bands", 0)
    phase0 = 0.0
    redshift_fourier_bands = getattr(model, "redshift_fourier_bands", 0)
    redshift_pivot_direct = getattr(model, "redshift_pivot_direct", False)

    # Number of true events used to warm-start the running context. In window
    # mode we seed up to max_context_len so the trailing-W-days selection has
    # enough events to draw from; otherwise the fixed count. Clamp so at least
    # one true event remains past the seed for a future step (lets short curves,
    # now trainable in window mode, still roll out).
    requested_seed = max_context_len if window_mode else context_len
    seed_len = min(requested_seed, len(times) - start_idx - 1)
    seed_len = max(1, seed_len)

    # Running context window; values are fed back from predictions as we roll
    # out, while times and band identities follow the true observation schedule.
    ctx_t = list(times[start_idx : start_idx + seed_len].astype(np.float32))
    ctx_v = list(values[start_idx : start_idx + seed_len].astype(np.float32))
    ctx_b = list(bands[start_idx : start_idx + seed_len].astype(np.int64))

    context = {
        "t_rel": np.asarray(ctx_t, dtype=np.float32) - t_ref,
        "v_norm": np.asarray(ctx_v, dtype=np.float32),
        "band": np.asarray(ctx_b, dtype=np.int64),
    }

    steps = []
    band_sq_err = [[] for _ in range(n_bands)]

    with torch.no_grad():
        for step in range(n_future_steps):
            target_idx = start_idx + seed_len + step

            if target_idx >= len(times):
                break

            if window_mode:
                # Time-window context: trailing W days of all events observed
                # so far, padded to max_context_len (matches _getitem_window).
                win_v, win_t, win_b = _select_window(
                    ctx_t=ctx_t,
                    ctx_v=ctx_v,
                    ctx_b=ctx_b,
                    context_window_days=context_window_days,
                    max_context_len=max_context_len,
                )
                build_width = max_context_len
            else:
                win_v = ctx_v[-context_len:]
                win_t = ctx_t[-context_len:]
                win_b = ctx_b[-context_len:]
                build_width = context_len

            x = build_context_input(
                win_v=win_v,
                win_t=win_t,
                win_b=win_b,
                context_len=build_width,
                n_bands=n_bands,
                device=device,
                window_mode=window_mode,
                phase_fourier_bands=phase_fourier_bands,
                phase0=phase0,
                redshift_fourier_bands=redshift_fourier_bands,
                redshift=obj_redshift,
                redshift_pivot_direct=redshift_pivot_direct,
            )

            # Lead time from the last context event to the next true event.
            Dt = torch.tensor(
                [float(times[target_idx]) - win_t[-1]],
                dtype=torch.float32,
                device=device,
            )

            pred_all = model(x, in_vars=None, out_vars=None, Dt=Dt)
            # Quantile head returns [B, n_quantiles, n_bands]; take the median as
            # the point forecast. Point head returns [B, n_bands] (no-op).
            if pred_all.dim() == 3:
                pred_all = pred_all[:, getattr(model, "median_idx", 0), :]
            pred_all = pred_all.reshape(n_bands).detach().cpu().numpy()

            # The model predicts every band at this lead time, including bands
            # with no context and bands not observed at this step. Keep the full
            # 9-band prediction (normalized and denormalized) for plotting.
            pred_all_norm = pred_all.astype(np.float32)
            pred_all_mag = (
                pred_all_norm * (stds + EPS) + means
            ).astype(np.float32)

            target_band = int(bands[target_idx])

            pred_norm = float(pred_all[target_band])
            true_norm = float(values[target_idx])
            residual = pred_norm - true_norm

            pred_mag = pred_norm * (stds[target_band] + EPS) + means[target_band]
            true_mag = true_norm * (stds[target_band] + EPS) + means[target_band]

            band_sq_err[target_band].append(residual**2)

            steps.append(
                {
                    "step": step,
                    "t_rel": float(times[target_idx]) - t_ref,
                    "band": target_band,
                    "pred_norm": pred_norm,
                    "true_norm": true_norm,
                    "pred_mag": float(pred_mag),
                    "true_mag": float(true_mag),
                    "residual": residual,
                    # Full all-band prediction at this step's lead time.
                    "pred_all_norm": pred_all_norm,
                    "pred_all_mag": pred_all_mag,
                }
            )

            # Feed the newest context event, following the true schedule (time +
            # band) for the observation just forecast. Free-running rollout feeds
            # the model's own prediction back in; teacher forcing feeds the true
            # value instead, so errors do not compound down the rollout.
            ctx_t.append(float(times[target_idx]))
            ctx_v.append(true_norm if teacher_forced else pred_norm)
            ctx_b.append(target_band)

    residuals = np.asarray([s["residual"] for s in steps], dtype=np.float32)
    total_mse = float(np.mean(residuals**2)) if len(residuals) else np.nan

    band_mse = np.full(n_bands, np.nan, dtype=np.float32)
    for b in range(n_bands):
        if band_sq_err[b]:
            band_mse[b] = float(np.mean(band_sq_err[b]))

    # Smooth "forecast from now": hold the initial context window fixed and sweep
    # a monotonic lead-time grid, predicting all bands at each lead time. This is
    # the physically meaningful forecast (matches infer_9band.py) and, unlike the
    # per-step autoregressive predictions, does not sawtooth, because the lead
    # time increases monotonically instead of oscillating with the true event
    # cadence. Computed only for the free-run rollout (teacher forcing has no
    # meaning without feedback).
    fixed_forecast = None
    if not teacher_forced and steps:
        win_t0 = times[start_idx : start_idx + seed_len].astype(np.float32)
        win_v0 = values[start_idx : start_idx + seed_len].astype(np.float32)
        win_b0 = bands[start_idx : start_idx + seed_len].astype(np.int64)

        if window_mode:
            # Trailing W days of the seeded context, padded to max_context_len.
            win_v0, win_t0, win_b0 = _select_window(
                ctx_t=win_t0,
                ctx_v=win_v0,
                ctx_b=win_b0,
                context_window_days=context_window_days,
                max_context_len=max_context_len,
            )
            build_width0 = max_context_len
        else:
            build_width0 = context_len

        x0 = build_context_input(
            win_v=win_v0,
            win_t=win_t0,
            win_b=win_b0,
            context_len=build_width0,
            n_bands=n_bands,
            device=device,
            window_mode=window_mode,
            phase_fourier_bands=phase_fourier_bands,
            phase0=phase0,
            redshift_fourier_bands=redshift_fourier_bands,
            redshift=obj_redshift,
            redshift_pivot_direct=redshift_pivot_direct,
        )

        last_ctx_t_rel = float(win_t0[-1]) - t_ref
        max_step_t_rel = max(s["t_rel"] for s in steps)
        horizon = max(1e-3, max_step_t_rel - last_ctx_t_rel)

        # Cap the smooth sweep at the horizon we care about (measured as lead
        # time past the last context event), so it doesn't run into the
        # unsupervised late tail. Matches the eval's --late_time_max_days.
        if fixed_forecast_max_days is not None:
            horizon = min(horizon, float(fixed_forecast_max_days))

        n_lead = 60
        lead_times = np.linspace(0.0, horizon, n_lead).astype(np.float32)

        # Context x0 is fixed; only the lead time varies. Evaluate the whole
        # sweep in a single batched forward pass (tile x0 to the batch dim, pass
        # a Dt vector) instead of one forward per lead time -- numerically
        # identical, but far faster on GPU.
        preds_norm = _batched_forward(model, x0, lead_times, n_bands, device)

        preds_mag = preds_norm * (stds[None, :] + EPS) + means[None, :]

        fixed_forecast = {
            "t_rel": last_ctx_t_rel + lead_times,
            "preds_mag": preds_mag.astype(np.float32),
        }

    return {
        "start_idx": start_idx,
        "context": context,
        "steps": steps,
        "mse": total_mse,
        "band_mse": band_mse,
        "n_steps": len(steps),
        "fixed_forecast": fixed_forecast,
    }


def select_series(
    dataset,
    context_len,
    n_future_steps,
    n_series,
    seed_len=None,
):
    """Pick files with enough events for a rollout, longest first.

    Returns a list of (times, values, bands, redshift, start_idx) tuples.
    """
    # In window mode the context is seeded with up to max_context_len events
    # (passed as seed_len); otherwise the fixed count. Either way we need at
    # least one event past the seed for a future step.
    warm = seed_len if seed_len is not None else context_len
    min_events = warm + 1  # need at least one future step

    # redshift_per_file is parallel to events_per_file (Study 123); fall back to
    # nan when the dataset was built without append_redshift so a non-redshift
    # model's diagnostics are unchanged.
    redshifts = getattr(dataset, "redshift_per_file", None)

    eligible = []
    for idx, (times, values, bands) in enumerate(dataset.events_per_file):
        if len(times) >= min_events:
            z = float(redshifts[idx]) if redshifts is not None else np.nan
            eligible.append((times, values, bands, z))

    # Prefer the longest streams so rollouts have the most future steps.
    eligible.sort(key=lambda tvbz: len(tvbz[0]), reverse=True)

    selected = []
    for times, values, bands, z in eligible[:n_series]:
        # Start at the beginning; the rollout naturally stops at the end of the
        # stream if fewer than n_future_steps events remain.
        selected.append((times, values, bands, z, 0))

    return selected


def _band_forecast_curve(steps, band_idx):
    """Return (t_rel, pred_mag) for a band across all steps, sorted by time."""
    t_all = np.asarray([s["t_rel"] for s in steps])
    pred_all = np.asarray([s["pred_all_mag"][band_idx] for s in steps])
    order = np.argsort(t_all)
    return t_all[order], pred_all[order]


def plot_series_lightcurves(rollout, means, stds, outpath, tf_rollout=None):
    """Plot one rollout's context, truth, and forecast per band (3x3 grid).

    If ``tf_rollout`` (the teacher-forced rollout for the same series) is given,
    its forecast is overlaid so free-running vs teacher-forced can be compared
    directly: divergence between the two indicates compounding rollout error
    (exposure bias) rather than a failure to learn one-step dynamics.
    """
    fig, axes = plt.subplots(3, 3, figsize=pub_size((14, 12)))
    axes = axes.flatten()
    # Marker areas (s) scale with the marker size squared.
    area = rc_ms(1) ** 2
    tf_color = pub_colors(("tab:gray", "tab:purple"))[1]

    context = rollout["context"]
    steps = rollout["steps"]
    tf_steps = tf_rollout["steps"] if tf_rollout is not None else None
    fixed_forecast = rollout.get("fixed_forecast")

    for band_idx in range(N_BANDS):
        ax = axes[band_idx]
        color = BAND_COLORS[band_idx]

        def denorm(v):
            return v * (stds[band_idx] + EPS) + means[band_idx]

        # Context observations that belong to this band.
        ctx_mask = context["band"] == band_idx
        if np.any(ctx_mask):
            ax.scatter(
                context["t_rel"][ctx_mask],
                denorm(context["v_norm"][ctx_mask]),
                s=30 * area,
                color=color,
                marker="o",
                label="context",
            )

        # Headline forecast: smooth "forecast from now" over a monotonic lead
        # time grid, holding the initial context fixed. This replaces the old
        # per-step connected curve, whose sawtooth was an artifact of the lead
        # time Dt oscillating with the true (nightly-clustered) event cadence
        # rather than any model instability.
        if fixed_forecast is not None:
            ax.plot(
                fixed_forecast["t_rel"],
                fixed_forecast["preds_mag"][:, band_idx],
                "-",
                color="k",
                linewidth=rc_lw(1.8),
                alpha=0.85,
                label="forecast (fixed context)",
            )

        # Per-step autoregressive predictions as UNCONNECTED markers. Each is
        # made at that step's own lead time, so connecting them produces the
        # sawtooth; shown as points they still reveal free-run bias vs truth
        # without the misleading zigzag line.
        if steps:
            t_all, pred_all = _band_forecast_curve(steps, band_idx)
            ax.scatter(
                t_all,
                pred_all,
                s=22 * area,
                linewidths=rc_lw(1.0),
                facecolors="none",
                edgecolors="k",
                alpha=0.6,
                label="per-step pred (free-run)",
            )

        # Teacher-forced per-step predictions, also as unconnected markers.
        if tf_steps:
            t_tf, pred_tf = _band_forecast_curve(tf_steps, band_idx)
            ax.scatter(
                t_tf,
                pred_tf,
                s=22 * area,
                linewidths=rc_lw(1.0),
                marker="^",
                facecolors="none",
                edgecolors=tf_color,
                alpha=0.6,
                label="per-step pred (teacher-forced)",
            )

        # Truth for this band, at the steps where it was actually observed.
        b_steps = [s for s in steps if s["band"] == band_idx]
        if b_steps:
            t = np.asarray([s["t_rel"] for s in b_steps])
            true_mag = np.asarray([s["true_mag"] for s in b_steps])

            order = np.argsort(t)
            t = t[order]
            true_mag = true_mag[order]

            ax.plot(
                t, true_mag, "-o", color=color, alpha=0.8, label="truth (obs)",
                ms=rc_ms(6), lw=rc_lw(1.5),
            )

        ax.axvline(0.0, color="gray", linewidth=rc_lw(1), linestyle=":", alpha=0.7)
        ax.invert_yaxis()
        if not styled():
            ax.set_xlabel("Relative time (days)")
            ax.set_ylabel("Magnitude")
        ax.set_title(BAND_NAMES[band_idx])

        # Only add a legend if this band actually plotted labeled artists
        # (styled: one shared legend below the grid instead).
        if ax.get_legend_handles_labels()[1] and not styled():
            ax.legend(fontsize=7, loc="best")

    title = (f"Autoregressive forecast (start_idx={rollout['start_idx']}, "
             f"{rollout['n_steps']} steps)")
    if styled():
        # Legend entries from every band (a band lacks e.g. context), de-duplicated
        # by label; the band's own color stands for all bands' context/truth.
        handles = {}
        for ax in axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        fig.legend(handles.values(), handles.keys(), ncol=3, loc="outside lower center")
        fig.supxlabel("Relative time (days)", fontsize=pub_fs(None, "axes.labelsize"))
        fig.supylabel("Magnitude", fontsize=pub_fs(None, "axes.labelsize"))
        fig.suptitle(title, fontsize=pub_fs(None, "axes.titlesize"))
    else:
        fig.suptitle(title, y=1.01)
    pub_layout(fig)
    fig.savefig(outpath, dpi=pub_dpi(200), bbox_inches="tight")
    plt.close(fig)


def plot_residuals_vs_step(rollouts, outpath):
    """Residual vs autoregressive step, colored by band, across all series."""
    # Styled: one column and a half wide (a 9-entry legend sits below).
    plt.figure(figsize=pub_size((10, 6), cols=1.5))

    for band_idx in range(N_BANDS):
        xs = []
        ys = []
        for rollout in rollouts:
            for s in rollout["steps"]:
                if s["band"] == band_idx:
                    xs.append(s["step"])
                    ys.append(s["residual"])
        if xs:
            plt.scatter(
                xs,
                ys,
                s=20 * rc_ms(1) ** 2,
                alpha=0.6,
                # Styled, ZTF and LSST share a hue per filter: ZTF as triangles.
                marker="^" if styled() and BAND_NAMES[band_idx].startswith("ztf") else "o",
                color=BAND_COLORS[band_idx],
                label=BAND_NAMES[band_idx],
            )

    plt.axhline(0.0, linestyle="--", linewidth=rc_lw(1), color="k")
    plt.xlabel("Autoregressive step")
    plt.ylabel("pred - truth (normalized)")
    plt.title("Autoregressive residuals vs step, by band")
    if styled():
        plt.gcf().legend(ncol=5, loc="outside lower center")
    else:
        plt.legend(fontsize=7, ncol=3, loc="best")
    pub_layout(plt.gcf())
    plt.savefig(outpath, dpi=pub_dpi(200), bbox_inches="tight")
    plt.close()


def _per_band_mse(rollouts):
    """Aggregate per-band MSE over all steps and series."""
    band_sq = [[] for _ in range(N_BANDS)]
    for rollout in rollouts:
        for s in rollout["steps"]:
            band_sq[s["band"]].append(s["residual"] ** 2)
    return np.asarray(
        [float(np.mean(band_sq[b])) if band_sq[b] else 0.0 for b in range(N_BANDS)]
    )


def plot_band_mse_bar(rollouts, outpath, tf_rollouts=None):
    """Per-band MSE aggregated over all rollout steps and series.

    If ``tf_rollouts`` is given, free-running and teacher-forced MSE are shown as
    grouped bars per band. A large free-run bar next to a small teacher-forced
    bar is the signature of compounding rollout error (exposure bias).
    """
    mses = _per_band_mse(rollouts)

    plt.figure(figsize=pub_size((10, 5), cols=1.5))
    x = np.arange(N_BANDS)

    if tf_rollouts is not None:
        tf_mses = _per_band_mse(tf_rollouts)
        width = 0.4
        c_free, c_tf = pub_colors(("tab:gray", "tab:purple"))
        plt.bar(x - width / 2, mses, width, color=c_free, label="free-run")
        plt.bar(
            x + width / 2,
            tf_mses,
            width,
            color=c_tf,
            label="teacher-forced",
        )
        plt.legend(fontsize=pub_fs(9))
    else:
        plt.bar(x, mses, color=list(BAND_COLORS))

    plt.xticks(x, list(BAND_NAMES))
    if styled():
        # Categorical axis: no minor ticks between the bands.
        plt.tick_params(axis="x", which="minor", bottom=False, top=False)
    plt.ylabel("Autoregressive MSE (normalized)")
    plt.xlabel("Band")
    plt.title("Per-band autoregressive rollout MSE")
    pub_layout(plt.gcf())
    plt.savefig(outpath, dpi=pub_dpi(200))
    plt.close()


def save_mse_csv(rollouts, outpath):
    with open(outpath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["series", "start_idx", "n_steps", "mse_total"]
            + [f"mse_{n}" for n in BAND_NAMES]
        )
        for i, rollout in enumerate(rollouts):
            writer.writerow(
                [i, rollout["start_idx"], rollout["n_steps"], rollout["mse"]]
                + [rollout["band_mse"][b] for b in range(N_BANDS)]
            )


def save_step_csv(rollouts, outpath):
    with open(outpath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "series",
                "start_idx",
                "step",
                "t_rel",
                "band_idx",
                "band_name",
                "pred_norm",
                "true_norm",
                "pred_mag",
                "true_mag",
                "residual",
            ]
            # Full all-band predicted magnitude at this step's lead time.
            + [f"pred_mag_{n}" for n in BAND_NAMES]
        )
        for i, rollout in enumerate(rollouts):
            for s in rollout["steps"]:
                writer.writerow(
                    [
                        i,
                        rollout["start_idx"],
                        s["step"],
                        s["t_rel"],
                        s["band"],
                        BAND_NAMES[s["band"]],
                        s["pred_norm"],
                        s["true_norm"],
                        s["pred_mag"],
                        s["true_mag"],
                        s["residual"],
                    ]
                    + [float(s["pred_all_mag"][b]) for b in range(N_BANDS)]
                )


def main():
    args = get_args()
    use_pub_style(args.style, args.font_dir)
    BAND_COLORS[:] = pub_band_colors(BAND_COLORS)
    run_id = resolve_paths(args)

    os.makedirs(args.outdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    (
        model,
        context_len,
        n_bands,
        context_window_days,
        max_context_len,
    ) = load_9band_model(args.ckpt, device, use_ema=getattr(args, "use_ema", False))

    window_mode = context_window_days is not None
    seed_len = max_context_len if window_mode else context_len
    if args.norm_stats_path is None:
        args.norm_stats_path = model.norm_stats_path
    if args.data_glob is None:
        args.data_glob = default_kn_glob(model.band_keys)

    eval_dataset, means, stds = make_eval_dataset(
        args=args,
        context_len=context_len,
        context_window_days=context_window_days,
        max_context_len=max_context_len if window_mode else None,
        append_redshift=(
            getattr(model, "redshift_fourier_bands", 0) > 0
            or getattr(model, "redshift_pivot_direct", False)
        ),
        band_keys=model.band_keys,
    )

    print("Dataset files with events:", len(eval_dataset.events_per_file))

    series = select_series(
        dataset=eval_dataset,
        context_len=context_len,
        n_future_steps=args.n_future_steps,
        n_series=args.n_series,
        seed_len=seed_len,
    )

    if not series:
        raise RuntimeError(
            "No eval series with enough events for a rollout. Check data path, "
            "N_imgs, and context_len."
        )

    print(f"Rolling out {len(series)} series, up to {args.n_future_steps} "
          f"steps each.")

    teacher_forced = args.teacher_forced

    rollouts = []
    tf_rollouts = [] if teacher_forced else None
    for i, (times, values, bands, obj_z, start_idx) in enumerate(series):
        rollout = get_rollout_from_stream(
            times=times,
            values=values,
            bands=bands,
            model=model,
            device=device,
            start_idx=start_idx,
            n_future_steps=args.n_future_steps,
            context_len=context_len,
            n_bands=n_bands,
            means=means,
            stds=stds,
            teacher_forced=False,
            window_mode=window_mode,
            context_window_days=context_window_days,
            max_context_len=max_context_len,
            fixed_forecast_max_days=args.fixed_forecast_max_days,
            obj_redshift=obj_z,
        )
        rollouts.append(rollout)

        if teacher_forced:
            tf_rollout = get_rollout_from_stream(
                times=times,
                values=values,
                bands=bands,
                model=model,
                device=device,
                start_idx=start_idx,
                n_future_steps=args.n_future_steps,
                context_len=context_len,
                n_bands=n_bands,
                means=means,
                stds=stds,
                teacher_forced=True,
                window_mode=window_mode,
                context_window_days=context_window_days,
                max_context_len=max_context_len,
                obj_redshift=obj_z,
            )
            tf_rollouts.append(tf_rollout)

            print(
                f"  series {i + 1}/{len(series)}: {rollout['n_steps']} steps, "
                f"free-run mse={rollout['mse']:.4g}, "
                f"teacher-forced mse={tf_rollout['mse']:.4g}",
                flush=True,
            )
        else:
            print(
                f"  series {i + 1}/{len(series)}: {rollout['n_steps']} steps, "
                f"mse={rollout['mse']:.4g}",
                flush=True,
            )

    # Per-series forecast light curves.
    for i, rollout in enumerate(rollouts):
        series_path = os.path.join(
            args.outdir,
            f"study{run_id}_9band_autoreg_series{i:02d}.png",
        )
        tf_rollout = tf_rollouts[i] if teacher_forced else None
        plot_series_lightcurves(
            rollout, means, stds, series_path, tf_rollout=tf_rollout
        )

    residual_path = os.path.join(
        args.outdir, f"study{run_id}_9band_autoreg_residuals_vs_step.png"
    )
    mse_bar_path = os.path.join(
        args.outdir, f"study{run_id}_9band_autoreg_band_mse.png"
    )
    mse_csv_path = os.path.join(
        args.outdir, f"study{run_id}_9band_autoreg_mse_by_series.csv"
    )
    step_csv_path = os.path.join(
        args.outdir, f"study{run_id}_9band_autoreg_step_predictions.csv"
    )

    plot_residuals_vs_step(rollouts, residual_path)
    plot_band_mse_bar(rollouts, mse_bar_path, tf_rollouts=tf_rollouts)
    save_mse_csv(rollouts, mse_csv_path)
    save_step_csv(rollouts, step_csv_path)

    if teacher_forced:
        tf_mse_csv_path = os.path.join(
            args.outdir, f"study{run_id}_9band_autoreg_mse_by_series_tf.csv"
        )
        save_mse_csv(tf_rollouts, tf_mse_csv_path)

        overall_free = np.nanmean([r["mse"] for r in rollouts])
        overall_tf = np.nanmean([r["mse"] for r in tf_rollouts])
        print(
            f"Overall free-run MSE: {overall_free:.4g}  |  "
            f"teacher-forced MSE: {overall_tf:.4g}",
            flush=True,
        )

    print("Saved:")
    print("  per-series light curves in", args.outdir)
    print(" ", residual_path)
    print(" ", mse_bar_path)
    print(" ", mse_csv_path)
    print(" ", step_csv_path)


if __name__ == "__main__":
    main()
