import os
import glob
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import ConcatDataset

from yoke.models.vit.swin.bomberman import (
    LodeRunner,
    LodeRunnerViT,
    ScalarTemporalConditionedLodeRunner_9band,
)
from yoke.datasets.kilonova_dataset import (
    BAND_KEY_SETS,
    KN_DEFAULT_DATASET,
    Kilonova_lc_scalar_context_DataSet_9band,
    band_set_name,
    default_kn_glob,
    default_norm_stats_path,
    detect_band_keys,
    load_or_compute_band_normalization,
)
from yoke.utils.training.epoch.loderunner import (
    train_DDP_scalar_temporal_loderunner_epoch_9band,
    train_DDP_scalar_temporal_loderunner_epoch_9band_rollout,
    PinballLoss,
)
from yoke.utils.ema import ParamEMA
from yoke.harnesses.base import HarnessStudy
from yoke.utils.dataload import make_distributed_dataloader
from yoke.utils.checkpointing import load_model_and_optimizer
from yoke.utils.checkpointing import save_model_and_optimizer
from yoke.utils.checkpointing import load_direct_loderunner_checkpoint_9band
from yoke.utils.checkpointing import build_finetune_optimizer
from yoke.utils.checkpointing import update_best_checkpoint
from yoke.utils.checkpointing import prune_epoch_checkpoints
from yoke.utils.parallel import setup_distributed, cleanup_distributed
from yoke.lr_schedulers import CosineWithWarmupScheduler
from yoke.helpers import cli

def _read_stem_list(path: str) -> set:
    """Read an object-stem split file (one stem per line) into a set.

    Deterministic and RNG-free, so every DDP rank builds the identical set.
    """
    with open(path) as fh:
        return {line.strip() for line in fh if line.strip()}


def _check_dataset(data_glob: str, band_keys: tuple, stems: set) -> str:
    """Sanity-check a light-curve set before building datasets from it.

    The dataset silently skips a missing band key, and the cross-stream parts
    silently skip objects with no file in the target set, so a set written with
    different band names or object stems would quietly change the training.
    Raises if the first file lacks any of ``band_keys`` or no file matches
    ``stems``.

    Returns:
        str: A one-line summary of how many of ``stems`` the set covers.
    """
    files = sorted(glob.glob(data_glob))
    if not files:
        return f"{data_glob!r}: no files"
    with np.load(files[0], allow_pickle=True) as data:
        missing = [k for k in band_keys if k not in data.files]
    if missing:
        raise KeyError(
            f"{files[0]} (from {data_glob!r}) lacks band keys {missing}; "
            f"expected {list(band_keys)}."
        )
    n_hit = len(stems & {os.path.splitext(os.path.basename(f))[0] for f in files})
    if n_hit == 0:
        raise ValueError(f"No train object stem has a file in {data_glob!r}.")
    return f"{data_glob!r}: {len(files)} files, {n_hit}/{len(stems)} train objects"


#############################################
# Inputs
#############################################
descr_str = (
    "Uses DDP to train LodeRunner architecture on single-timstep input and output "
    "of the lsc240420 per-material density fields."
)
parser = argparse.ArgumentParser(
    prog="DDP LodeRunner Training", description=descr_str, fromfile_prefix_chars="@"
)
parser = cli.add_default_args(parser=parser)
parser = cli.add_filepath_args(parser=parser)
parser = cli.add_computing_args(parser=parser)
parser = cli.add_model_args(parser=parser)
parser = cli.add_training_args(parser=parser)
parser = cli.add_cosine_lr_scheduler_args(parser=parser)

# DPOT‐style noise parameter
parser.add_argument(
    "--noise_scale",
    type=float,
    default=0.0,
    help="Relative magnitude ε for Gaussian noise injection (e.g. 5e-5).",
)

# Multi-step rollout training (scheduled sampling) to address exposure bias.
parser.add_argument(
    "--n_rollout_steps",
    type=int,
    default=1,
    help="Number of future events supervised per sample. 1 uses the standard "
    "single-step teacher-forced training; >1 enables scheduled-sampling "
    "rollout training.",
)
parser.add_argument(
    "--tf_start",
    type=float,
    default=1.0,
    help="Teacher-forcing ratio at epoch 0 (probability of feeding the true "
    "value back at each rollout step). Only used when --n_rollout_steps > 1.",
)
parser.add_argument(
    "--tf_end",
    type=float,
    default=0.0,
    help="Teacher-forcing ratio the schedule anneals down to. Only used when "
    "--n_rollout_steps > 1.",
)
parser.add_argument(
    "--tf_ramp_epochs",
    type=int,
    default=50,
    help="Number of epochs over which the teacher-forcing ratio decays linearly "
    "from --tf_start to --tf_end. Only used when --n_rollout_steps > 1.",
)
parser.add_argument(
    "--tf_ramp_start_epoch",
    type=int,
    default=0,
    help="Absolute epoch at which the teacher-forcing anneal begins. Because "
    "epoch numbering continues across restarts, set this to the checkpoint "
    "epoch when starting rollout training as a continuation (e.g. 50 when "
    "continuing from epoch 50) so the ramp is measured from there rather than "
    "from epoch 0. Only used when --n_rollout_steps > 1.",
)

# Per-step weight EMA (Polyak averaging) of the trainable params (conditioner +
# output_head). A shadow average that survives the cycle_epochs=1 process restart
# through the checkpoint. Smooths the jagged per-batch trajectory; eval can opt in
# via --use_ema.
parser.add_argument(
    "--ema_decay",
    type=float,
    default=0.99,
    help="EMA decay for the trainable-parameter shadow (Polyak averaging), "
    "updated after each optimizer step. Higher = slower/smoother; the averaging "
    "window is ~1/(1-decay) steps. 0.99 ~= 100 steps ~= 1.2 epochs at "
    "NTRN_BATCH=84, matched to the 40-epoch run so the shadow tracks the "
    "trajectory instead of lagging toward the initial weights. Set 0 to "
    "disable EMA entirely.",
)

# Paired-dataset globs. The realistic set is always used; the dense set (same
# objects, denser cadence, no limiting-mag cut) is optional and concatenated onto
# the realistic training data when present. Both are filtered to the object-level
# split (see --train_filelist / --validation_filelist below).
# Studies 142-144: all three switched to the rubin_lsst_ztf_* sets (true LSST
# ugrizy filters; the band keys are detected from the files); through 141 they
# were rubin_ztf_* (SDSS u + PanSTARRS grizy stand-ins).
parser.add_argument(
    "--kn_realistic_glob",
    type=str,
    default=(
        "/net/sescratch1/exempt/artimis/atoivonen/data/KN_lightcurves/"
        "rubin_lsst_ztf_10000_dataset_same_seed/lc_*.npz"
    ),
    help="Glob for the realistic light-curve files (primary training data).",
)
parser.add_argument(
    "--kn_dense_glob",
    type=str,
    default=(
        "/net/sescratch1/exempt/artimis/atoivonen/data/KN_lightcurves/"
        "rubin_lsst_ztf_dense_10000_dataset_same_seed/lc_*.npz"
    ),
    help="Optional glob for the dense light-curve files. When set (and it "
    "matches files), the dense TRAIN objects are concatenated onto the "
    "realistic TRAIN objects to supervise late-time behavior. Validation and "
    "the primary metric stay realistic-only.",
)
parser.add_argument(
    "--kn_uniform_glob",
    type=str,
    default=(
        "/net/sescratch1/exempt/artimis/atoivonen/data/KN_lightcurves/"
        "rubin_lsst_ztf_uniform_10000_dataset_same_seed/lc_*.npz"
    ),
    help="Glob for the uniform-grid light-curve files (same objects, noise-free, "
    "no limiting magnitude: the true light curve). Used as the cross-stream "
    "TARGET set when UNIFORM_CROSSSTREAM_TARGET is True.",
)

# Seed replicas. The per-study recipe below is selected by study number
# (``if studyIDX in (...)``), so a replica run under a NEW studyIDX names the
# study whose recipe it copies via --config_study. --seed fixes the torch init,
# the DataLoader worker RNG and the DistributedSampler shuffle order (through
# 216 that order was the sampler default seed 0 in EVERY run, so replicas only
# varied init). -1 / unset = legacy behavior (unseeded init, sampler seed 0).
# The val draws (VAL_DRAW_SEED) and the test set stay fixed across seeds.
parser.add_argument(
    "--config_study",
    type=int,
    default=-1,
    help="Study number whose hard-coded recipe this run uses. -1 = studyIDX.",
)
parser.add_argument(
    "--seed",
    type=int,
    default=-1,
    help="Replica seed (torch init, worker RNG, sampler order). -1 = unseeded.",
)

# Change some default filepaths. The KN split lists hold object stems (one per
# line), shared across the realistic and dense directories; see
# make_kn_object_lists.py.
parser.set_defaults(
    train_filelist="kn_rubin_ztf_train.txt",
    validation_filelist="kn_rubin_ztf_val.txt",
    test_filelist="kn_rubin_ztf_test.txt",
)


def main(args, rank, world_size, local_rank, device):
    #############################################
    # Process Inputs
    #############################################
    # Study ID. RUN_STUDY names the files (checkpoints, records, resubmits);
    # studyIDX selects the recipe and is the --config_study for a seed replica.
    RUN_STUDY = args.studyIDX
    studyIDX = args.config_study if args.config_study >= 0 else RUN_STUDY
    SEED = args.seed if args.seed >= 0 else None
    if rank == 0:
        print(
            f"Run study {RUN_STUDY}: recipe of study {studyIDX}, seed {SEED}",
            flush=True,
        )

    # Resources
    Ngpus = args.Ngpus
    Knodes = args.Knodes

    # Population. Studies 223 / 224 / 228 - 234 (and their
    # --config_study replicas) train on the 20-500 Mpc, 25000-object sets with
    # their own object split, made by
    #   make_kn_object_lists.py --prefix kn_lsst_500Mpc_25000 (20000/2500/2500).
    # Set by recipe so the input deck's globs and lists (the 10000 sets) are
    # overridden; every other study keeps the CLI values.
    KN_DATASET = (
        "500Mpc_25000"
        if studyIDX in (223, 224, 228, 229, 230, 231, 232, 233, 234)
        else KN_DEFAULT_DATASET
    )
    if KN_DATASET != KN_DEFAULT_DATASET:
        lsst = BAND_KEY_SETS["lsst"]
        args.kn_realistic_glob = default_kn_glob(lsst, "realistic", KN_DATASET)
        args.kn_dense_glob = default_kn_glob(lsst, "dense", KN_DATASET)
        args.kn_uniform_glob = default_kn_glob(lsst, "uniform", KN_DATASET)
        args.train_filelist = f"kn_lsst_{KN_DATASET}_train.txt"
        args.validation_filelist = f"kn_lsst_{KN_DATASET}_val.txt"
    if rank == 0:
        print(
            f"Population {KN_DATASET}: realistic {args.kn_realistic_glob}; "
            f"dense {args.kn_dense_glob}; uniform {args.kn_uniform_glob}; "
            f"lists {args.train_filelist} / {args.validation_filelist}",
            flush=True,
        )

    # Data Paths. The KN train/val/test lists hold object stems (one per line);
    # the same stems select objects in both the realistic and dense directories,
    # so an object is entirely in train or entirely in val/test in both views.
    train_filelist = args.FILELIST_DIR + args.train_filelist
    validation_filelist = args.FILELIST_DIR + args.validation_filelist
    train_stems = _read_stem_list(train_filelist)
    val_stems = _read_stem_list(validation_filelist)

    # Model Parameters
    embed_dim = args.embed_dim
    block_structure = tuple(args.block_structure)

    # Training Parameters
    anchor_lr = args.anchor_lr
    num_cycles = args.num_cycles
    min_fraction = args.min_fraction
    terminal_steps = args.terminal_steps
    warmup_steps = args.warmup_steps
    noise_scale = args.noise_scale

    # Number of workers controls how batches of data are prefetched and,
    # possibly, pre-loaded onto GPUs. If the number of workers is large they
    # will swamp memory and jobs will fail.
    num_workers = args.num_workers

    # Epoch Parameters
    batch_size = args.batch_size
    total_epochs = args.total_epochs
    cycle_epochs = args.cycle_epochs
    train_batches = args.train_batches
    val_batches = args.val_batches
    train_per_val = args.TRAIN_PER_VAL
    trn_rcrd_filename = args.trn_rcrd_filename
    val_rcrd_filename = args.val_rcrd_filename
    # Fixed-difficulty train diagnostic record file. Derived from the validation
    # filename (same dir + epoch templating) so no new CLI arg is needed. The
    # recorded train loss is on a moving target (scheduled sampling), so it looks
    # flat; this free-run pass over TRAIN data descends with real skill and is
    # directly comparable to validation. Plotted as "Train (free-run diag)".
    traindiag_rcrd_filename = val_rcrd_filename.replace(
        "validation_study", "traindiag_study"
    )
    CONTINUATION = args.continuation
    checkpoint = args.checkpoint

    #############################################
    # Model Arguments for Dynamic Reconstruction
    #############################################
    # Dictionary of available models.
    available_models = {
        "LodeRunner": LodeRunner,
        "LodeRunnerViT": LodeRunnerViT,
    }

    # Model arguments for LodeRunner.
    model_args = {
        "default_vars": [
            "density_case",
            "density_cushion",
            "density_maincharge",
            "density_outside_air",
            "density_striker",
            "density_throw",
            "Uvelocity",
            "Wvelocity",
        ],
        "image_size": (1120, 400),
        "patch_size": (10, 5),
        "embed_dim": embed_dim,
        "emb_factor": 2,
        "num_heads": 8,
        "block_structure": block_structure,
        "window_sizes": [(8, 8), (8, 8), (4, 4), (2, 2)],
        "patch_merge_scales": [(2, 2), (2, 2), (2, 2)],
        #"noise_scale": noise_scale,
    }

    # Study 145+: backbone architecture. "swin" = the Swin U-Net LodeRunner
    # pretrained as ddp_ldr_prod_250721/study005 (every study through 144).
    # "vit" = Kyle's LodeRunnerViT (plain ViT, 2-D RoPE, parallel attn + SwiGLU,
    # 2-in/1-out), loaded from the ch_ldrViT study002 epoch-100 EMA weights. The
    # ViT config below is fixed by that checkpoint (320.5M params; strict load),
    # so do not edit it without a matching checkpoint. --embed_dim and
    # --block_structure are Swin-only and ignored under "vit".
    # 142-144 stay "swin" so their rows in ddp_production.csv still reproduce.
    BACKBONE_ARCH = "swin" if studyIDX <= 144 else "vit"

    # Plain state_dict written by yoke.utils.ema.save_ema_checkpoint. Override
    # with $KN_VIT_PRETRAINED; the default is a placeholder cluster location.
    VIT_PRETRAINED_CHECKPOINT = os.environ.get(
        "KN_VIT_PRETRAINED",
        "/users/atoivonen/data/kyle_vit/"
        "study002_modelState_epoch0100_ema_weights.pth",
        #"/usr/projects/artimis/mpmm/pretrained_models/ldrViT/"
        #"study002_modelState_epoch0100_ema_weights.pth",
    )

    # The 2-frame ViT wants (x_{t-1}, x_t) and (dt_in, dt_out). The wrapper has a
    # single pseudo-image, so it is fed as both frames with dt_in fixed to this
    # value (0.25 = the pretraining dt_in: 0.25 * gap with MAX_TIME_OFFSET=1).
    BACKBONE_DT_IN = 0.25

    if BACKBONE_ARCH == "vit":
        model_args = {
            "default_vars": model_args["default_vars"],
            "image_size": (1120, 400),
            "patch_size": (10, 5),
            "embed_dim": 2304,
            "num_heads": 8,
            "num_attention_heads": 12,
            "attention_head_dim": 192,
            "num_layers": 6,
            "rope_theta": 10000,
            "rope_scale": (80, 224),
            "mlp_ratio": 1.0,
            "concat_mlp": True,
            "verbose": False,
            "num_input_frames": 2,
            "eps": 1e-7,
            "bias": True,
        }
    elif BACKBONE_ARCH != "swin":
        raise ValueError(
            f"BACKBONE_ARCH must be 'swin' or 'vit', got {BACKBONE_ARCH!r}."
        )


    CONTEXT_LEN = 5 #3
    # Conditioner/head MLP width. Bumped 64 -> 128 alongside BYPASS_CHANNELS: under
    # bypass the trainable path is a pure MLP, so both the hidden width and the
    # emitted "waist" are the real capacity knobs. Changing this alters every
    # conditioner/head Linear shape, so start a fresh (epoch-0) study; the value
    # round-trips via the "hidden" checkpoint key so cycle restarts rebuild it.
    HIDDEN_CHANNELS = 128

    # Output-head spatial pooling. The backbone emits a [B, 8, H, W] image that
    # is collapsed to the 8-scalar summary the head consumes. "mean" (legacy) is
    # a global average that discards all spatial structure -- byte-identical to
    # old checkpoints. "meanstdmax" concatenates the per-channel spatial mean,
    # std, and max, tripling the head's real input (8 -> 24 backbone dims) so it
    # surfaces the structure the mean throws away, at near-zero cost. This CHANGES
    # the output_head's first-layer shape, so it is NOT compatible with a "mean"
    # checkpoint; start it as a fresh (epoch-0) study. The flag round-trips via
    # the checkpoint so the cycle_epochs=1 restarts rebuild the matching head.
    POOL_MODE = "meanstdmax"

    # Quantile (probabilistic) output head. When 1 (default) the model is a point
    # regressor trained with Huber loss -- byte-identical to old checkpoints. When
    # > 1 the head predicts QUANTILE_LEVELS per band (monotone via cumulative
    # softplus), trained with the pinball loss; the median is the point forecast
    # and the outer quantiles express the irreducible per-band scatter (viewing
    # angle / ejecta-mass spread that a short early-time context cannot resolve).
    # This CHANGES the output_head's LAST-layer width, so it is NOT compatible
    # with a point checkpoint; start it as a fresh (epoch-0) study. Both the count
    # and the levels round-trip via the checkpoint so cycle_epochs=1 restarts and
    # eval loaders rebuild the matching head and loss.
    # Study 079: quantiles ON as a diagnostic. The rising/fading residual split on
    # 075 showed the late-time error is ~86% variance in the fading bulk (bias only
    # -0.27), i.e. a variance floor a short context cannot resolve. The 0.1/0.9
    # bands quantify that floor. NOTE: the median (q=0.5) is trained by the q=0.5
    # pinball term = 0.5*|e| -> it targets the conditional MEDIAN (L1), not the
    # mean (L2), so the reported point-forecast RMSE is expected to shift vs 075's
    # 1.84 (MAE should improve). This run is NOT RMSE-comparable to 075 by design.
    # Fresh study: the head's last-layer width changes with N_QUANTILES, so start
    # at epoch 0 -- do NOT restart from a point (N_QUANTILES=1) checkpoint.
    # Study 098: 1 -- point head + Huber (LOSS_TYPE below). Reverts the quantile
    # head that made 080 champion (its 0.5-pinball collapsed the blue-band bias),
    # so RMSE may regress; the point of the run is a diagnostic on the objective,
    # not a champion attempt. NOT RMSE-comparable to the quantile studies (080-097).
    # Study 100: 3 -- back to the quantile/pinball head (the champion objective).
    # 098's point+Huber confirmed the log's prediction (blue biases returned, RMSE
    # ~0.09 worse @100), so return to the pinball head whose 0.5 term controls the
    # blue-band bias. LOSS_TYPE below is ignored when N_QUANTILES > 1.
    # Study 131: outer levels 0.1/0.9 -> 0.05/0.95 so the head emits a true 90%
    # interval (the plot previously showed 80%). Sole change vs the 129 champion.
    # NOT a pure relabel: the color-anchored head shares one per-band color across
    # all quantiles (the scatter lives only in the pivot), so the outer pinball
    # terms pull on the same colors the median uses -- moving them into the tails
    # can shift the per-band median. Pinball loss values are not comparable to
    # prior studies; compare late RMSE @1000 only.
    # Study 132: back to (0.1, 0.5, 0.9) so 132 (MAX_CONTEXT_LEN 24) is a sole
    # change vs the 129 champion; 131 carries the 0.05/0.95 test on its own.
    # After 131 (1.2377, seed-level tie with 129) the recipe keeps (0.05, 0.5, 0.95)
    # for a true 90% band; per-band width is fixed post hoc (calibrate_intervals.py).
    N_QUANTILES = 3
    QUANTILE_LEVELS = (0.05, 0.5, 0.95)

    # Per-quantile weights for the pinball combine (normalized to sum to 1 inside
    # PinballLoss, so the loss scale / effective LR is unchanged; only RELATIVE
    # emphasis shifts). None = the legacy equal (mean) reduction. RMSE is L2/mean
    # and is driven by the MEDIAN (index n_quantiles//2), but the equal-weight
    # combine spends 2/3 of the gradient positioning the q10/q90 band we don't
    # score. Study 111: up-weight the median 3x vs each outer quantile
    # (weights (1,3,1) -> normalized (0.2,0.6,0.2)) so more capacity goes to the
    # point forecast. Sole change vs the 106 champion. Read @1000; a Δ ≲0.03 is
    # inside the ±0.02 seed floor and needs a re-run to confirm.
    QUANTILE_WEIGHTS = (1.0, 3.0, 1.0)

    # Point-forecast loss. "huber" (delta=0.1) matches study 44 but implicitly
    # down-weights every residual > 0.1 -- i.e. exactly the large-residual tail
    # that dominates RMSE, so the objective is close to L1/median while the
    # metric is L2/mean. "mse" is the RMSE-optimal objective (targets the
    # conditional mean); it is untested cleanly (the delta=1.0 trial was
    # confounded by a smaller effective batch and is still not L2). Ignored when
    # N_QUANTILES > 1 (the pinball loss is used instead). Recorded loss values
    # are not comparable across loss types -- start an "mse" run as a fresh study.
    LOSS_TYPE = "huber"  # "huber" | "mse"  (Study 098: huber, delta=0.1)

    # Global grad-norm clip applied before optimizer.step(). Huber(delta=0.1)
    # implicitly bounded per-sample gradients; MSE does not, so its ~3-sigma
    # outliers produce ~30x larger gradients and a single outlier-heavy batch can
    # spike the update. Clipping the STEP (not the loss) keeps the objective
    # mean-optimal while avoiding blow-ups. None disables it (legacy behavior).
    GRAD_CLIP_NORM = 1.0

    # Study 137: run-long LR schedule. The cosine scheduler computed its LR from
    # _step_count, which PyTorch resets whenever the scheduler is rebuilt -- and
    # cycle_epochs=1 rebuilds it every epoch. So through study 136 the schedule
    # replayed from step 1 each epoch: a 20-step warmup + 30-step cosine to
    # MIN_FRACTION (TERMINAL_STEPS=50 == NTRN_BATCH), an identical per-epoch
    # sawtooth in [0.5, 1.0]x anchor with no run-level anneal, whatever
    # total_epochs was. True = compute the LR from the restored global step, so
    # WARMUP_STEPS / TERMINAL_STEPS count steps over the whole run (set
    # TERMINAL_STEPS = total_epochs * NTRN_BATCH for a single anneal ending on
    # the last step). False = the legacy per-epoch sawtooth.
    LR_GLOBAL_STEP = True

    # Diagnostic baseline. When True, the frozen backbone is skipped in forward()
    # and the tiled conditioner output feeds pooling+head directly, turning the
    # trainable path into a pure MLP (conditioner -> pool -> head). Adds no params
    # and changes no shapes, so checkpoints stay interchangeable with the full
    # model. Run as a SEPARATE study (new studyIDX/rundir) to compare its RMSE
    # against the full model -- if they match, the frozen backbone is dead weight.
    # Study 081: backbone ON (un-bypassed), still frozen. The train==test result
    # (train 1.869 vs test 1.858, no gap) proved the model is not data-limited;
    # this run tests whether routing the conditioner output THROUGH the frozen
    # Swin backbone (vs the pure-MLP bypass path that produced 071-080) changes
    # RMSE. If it matches ~1.86, the frozen backbone is confirmed dead weight on
    # the current quantile+phase architecture and the only remaining capacity
    # lever is UNFREEZING it (a separate, larger study). Requires BYPASS_CHANNELS
    # = None: the non-bypass path feeds the backbone, which needs exactly
    # backbone_channels=8, so the model rejects a decoupled waist here.
    #
    # RESULT: 081 (frozen, waist 8) regressed to 2.02; 082 (tail unfrozen, waist
    # 8) recovered to 1.85 -- backbone path was capacity-limited, not dead weight,
    # but only TIED the 080 bypass champion (1.86 @ 1000 obj) at higher cost. 083
    # (bypass, waist 64) also tied -> waist saturates by 32; ~1.86 is the aleatoric
    # floor for single-task RMSE.
    #
    # Study 084: GOAL SHIFT. The backbone is wanted as a SHARED asset reused across
    # many multiphysics applications, so "backbone ON ties the bespoke MLP" is the
    # transferability result we WANT, not a reason to drop it. 082 only fine-tuned
    # the thin OUTPUT TAIL and left the bottleneck + up_stage1's 2 decoder blocks
    # frozen. 084 keeps the ENCODER frozen (the shared feature extractor, identical
    # across apps) and fine-tunes the WHOLE bottleneck + decoder at 0.1x LR --
    # a clean shared-encoder / per-task-decoder split. -> BYPASS_BACKBONE = False.
    #
    # Study 087 (bypass control for 086): TRUE. The no-backbone A/B against 086's
    # spatial-render path. Must be paired with SPATIAL_RENDER=False (render REQUIRES
    # the backbone). BACKBONE_TAIL_LR_MULT stays 0.0 (nothing to unfreeze).
    # Study 088 (render + trend anchor + tail unfrozen): FALSE -- run the backbone.
    # Study 089 (dense-context probe, bypass): TRUE -- bypass MLP path (fast, clean
    # "is there late-time signal to extract from dense context at all?" test).
    # Study 104: FALSE -- backbone ON, tail unfrozen (082/085 mode) re-tested against
    # the new 1.46 floor. Waist is forced to 8 (BYPASS_CHANNELS=None), so the clean
    # A/B partner is 103 (bypass, waist 8) -- NOT the waist-32 champion 101. Compare
    # 104 vs 103 to isolate the backbone at matched waist. Requires SPATIAL_RENDER
    # =False and BACKBONE_TAIL_LR_MULT=0.1 (scope="tail") below.
    # Study 141: TRUE (vs 138; run in parallel with 140's full-scope test). Does
    # the fine-tuned backbone still earn its cost on the 138 recipe? Last checked
    # as 103 (bypass, waist 8) 1.4978 vs 104 (backbone, tail) 1.4287, under the
    # per-epoch LR sawtooth and the old training task. Waist stays 8
    # (BYPASS_CHANNELS=None) to match 138, so the backbone is the only change;
    # BACKBONE_TAIL_LR_MULT -> 0.0 below (bypass has nothing to unfreeze).
    # 141 RESULT: uniform 1.3452 vs 138's 1.2365 (+0.109), every band worse ->
    # the backbone earns its place. Restored to FALSE (the 138 value).
    BYPASS_BACKBONE = False

    # Study 086 (spatial render). ROOT CAUSE of the 080-tie: the non-bypass path
    # tiled the conditioner's [B, 8] vector into a spatially-CONSTANT image and
    # global-pooled the backbone output, forcing the vision transformer to behave
    # as a frozen per-channel MLP -- the same job the bypass MLP does, so it ties
    # by construction. SPATIAL_RENDER replaces that with a hand-rendered 2D field
    # (rows = time, columns = band; bilinear tent splat per event) + a coordinate
    # gather that reads the prediction at the target's (row(Dt), band-column)
    # location. This finally exercises the backbone's 2D windowed attention on
    # STRUCTURED input. The renderer has no params (the conditioner is dropped); a
    # small read_head maps the gathered per-band backbone-channel summary ->
    # n_quantiles. The output contract [B, n_quantiles, n_bands] is unchanged, so
    # the rollout drivers + eval need no change. Requires BYPASS_BACKBONE=False and
    # BYPASS_CHANNELS=None (waist pinned to backbone_channels=8). Drops the
    # conditioner/output_head params -> FRESH study; round-trips via the loaders.
    #   086a: SPATIAL_RENDER + backbone frozen  (BACKBONE_TAIL_LR_MULT = 0.0)
    #   086b: SPATIAL_RENDER + tail @ 0.1x LR   (BACKBONE_TAIL_LR_MULT = 0.1)
    # Study 087: FALSE -- bypass-MLP control (080 path), BYPASS_BACKBONE=True above.
    # Study 088: TRUE -- render + backbone, with TREND_DECAY_ANCHOR on and the
    # decoder tail unfrozen (BACKBONE_TAIL_LR_MULT=0.1) so the backbone can adapt
    # its readout (086a frozen collapsed to persistence at 2.94).
    # Study 089: FALSE -- bypass MLP for the dense-context ceiling probe.
    SPATIAL_RENDER = False
    # Bilinear tent splat full width (px) per event and vertical half-window (px)
    # pooled around the target row at readout. render_context/horizon default to
    # CONTEXT_WINDOW_DAYS / TARGET_HORIZON_DAYS below.
    RENDER_SPLAT = 5
    GATHER_ROWS_K = 5

    # Color-anchored SED-bottleneck output head (Study 116). When True the flat
    # per-band head (independent Linear read per band) is replaced by a shared
    # abstract pivot + a low-rank (COLOR_SED_RANK) color code, so every band's
    # prediction lives in a (rank+1)-dim SED subspace. A band with no faint
    # detections (ztfg past ZTF's ~21 floor) is then pinned by the code inferred
    # from the deep bands that DO stay measurable, instead of plateauing. The
    # rank is architectural (not a tunable loss weight) -- it cannot be tuned
    # away like the reverted UL hinge. Fresh study: new head params, cannot load
    # champion-111 head weights (backbone still loads as always). See memory
    # kn-color-coupling-greenlit (color-correlation test: ztfg 1.9 -> 0.80 ceiling).
    COLOR_ANCHORED_HEAD = True
    COLOR_SED_RANK = 2
    # Study 118: when True the SED-code branch sees ONLY the pooled backbone
    # summary (not the Fourier Dt encoding), so the per-object color is fixed
    # across lead time. Study 117 (Dt-dependent code) regressed +0.054: the
    # rank-2 code, free across Dt, let ztfg's color un-fade as the pivot faded and
    # reproduced the plateau (bias signature: 8 bands over-fade, ztfg alone under).
    # Forcing one per-object color makes the fade flow through the shared pivot,
    # which the deep bands' targets pin. Sole change vs 117.
    COLOR_SED_DT_INDEPENDENT = False
    # Study 126: hard-tie the ztf bands' SED-slope rows to their near-identical
    # Rubin twins (ztfg<->ps1_g, ztfr<->ps1_r, ztfi<->ps1_i). The dense plots for
    # 125 show ztfg/r/i plateau ~2-8 mag too bright at late times while their
    # Rubin twins (nearly the same passband) track the fade correctly -- the ztf
    # bands lose their faint detections to ZTF's ~21 floor, so training never
    # supervises the faint ztf tail and its free W_band slope row decouples. The
    # tie aliases W_band[ztf] := W_band[twin] so color[ztf] = color[twin] +
    # (b_ztf - b_twin): the ztf band inherits the twin's fade shape plus a free
    # per-band zero-point (b_band stays free). Architectural, ztf-specific (not a
    # global lever). Sole change vs 125. See memory kn-anchor-wrong-granularity
    # (faint-ztfg fix must be ztfg-ONLY per-band, not a global head/anchor/loss
    # lever) -- this is exactly per-band.
    #
    # STUDY 126 RESULT: FAILED, reverted to False. @1000 = 1.3445 (+0.082 vs 125's
    # 1.2628, +0.092 vs 123 champion) -- a broad REGRESSION. ztfg (the target)
    # barely moved (RMSE 1.78->1.75) while 8/9 bands got WORSE, INCLUDING the
    # three twins g/r/i (g 1.60->1.70, i 1.10->1.21, r 1.39->1.42). Mechanism
    # backfired: aliasing W_band[ztf]:=W_band[twin] made the twin's slope row take
    # gradient from BOTH bands, which are supervised on different phase ranges (ztf
    # mostly early, Rubin keeps late) -> the shared row averages the two and fits
    # neither, corrupting the calibrated twin instead of lifting ztfg to it. Third
    # confirmation that faint-ztfg resists structural sharing (117/118/126 all die
    # on the same trade). Machinery kept (default False, harmless).
    COLOR_ZTF_TIE_TWINS = False

    # Waist width under bypass (Lever 3, capacity). When the backbone is skipped
    # the trainable path funnels ALL information through the conditioner's emitted
    # channel count, which is sized for the (now-skipped) frozen backbone
    # (backbone_channels=8) -- the real bottleneck. Setting this decouples that
    # emitted width from the backbone: the conditioner emits BYPASS_CHANNELS
    # scalars and the (meanstdmax) pool + head widen to match. Only valid with
    # BYPASS_BACKBONE=True (the non-bypass path calls the frozen backbone, which
    # needs exactly backbone_channels). None -> waist == backbone_channels (legacy
    # width). Changes conditioner/head shapes -> fresh study; round-trips via the
    # "bypass_channels" checkpoint key.
    #
    # MUST be None for study 081 (BYPASS_BACKBONE=False): the non-bypass path feeds
    # the frozen backbone, which needs exactly backbone_channels=8, so the model
    # rejects a decoupled waist (bomberman.py raises on channels-set + bypass-off).
    # This means 081's trainable waist is 8, not the 32 that 080 used -- so 081 is
    # NOT a clean bypass-vs-nonbypass A/B (it also narrows the waist). It answers
    # "does the frozen backbone help at the width it requires?", which is the
    # relevant question, but keep the confound in mind reading the result.
    #
    # Study 084: MUST be None. The non-bypass path feeds the frozen backbone, which
    # needs exactly backbone_channels=8, so bomberman.py raises on a decoupled waist
    # with the backbone on. Waist returns to 8 (the pretrained input width).
    #
    # Study 091: 32 to match the 080 champion. Valid only with BYPASS_BACKBONE=True
    # (set above). 089/090 left this None (waist 8) which confounded the dense-context
    # probe with a capacity drop; 091 restores 32 so context source is the sole delta.
    # Study 103: None (waist 8) -- the WAIST-8 BYPASS CONTROL. Backbone-on forces
    # waist 8 (bomberman.py raises on a decoupled waist with the backbone on), so
    # before re-testing the backbone we need its same-waist bypass baseline. 103 is
    # the 101 champion with ONLY the waist dropped 32->8; the next run turns the
    # backbone on at waist 8, and (backbone-run vs 103) then isolates the backbone
    # cleanly -- avoiding the 081 confound where backbone-on AND waist-drop moved
    # together. Compare 103 to 101 (1.4640) to read the pure waist 32->8 cost.
    BYPASS_CHANNELS = None

    # Study 082 (backbone capacity test). When > 0, the OUTPUT-PROXIMAL decoder
    # tail of the frozen Swin U-Net (final PatchExpand + final up_connect +
    # backbone.linear4unpatch) is UNFROZEN and trained at this fraction of the head
    # LR. With block_structure=(1,1,3,1) the up_stage2/up_stage3 SwinEncoder loops
    # are empty, so these three modules are the last parameter-bearing stages the
    # backbone runs before meanstdmax pooling -- the capacity closest to the loss.
    # 0.1 = 10x smaller LR than the head, standard discriminative fine-tuning of
    # pretrained weights on a small (~8k-object) set. Set to 0.0 to keep the whole
    # backbone frozen (studies 071-081 regime; single-group optimizer). Requires
    # BYPASS_BACKBONE=False (the bypass path never runs the backbone, so unfreezing
    # its tail would have no effect).
    #
    # MUST be 0.0 under bypass (study 083, BYPASS_BACKBONE=True): the backbone never
    # runs, so unfreezing its tail leaves those params unused -- build_finetune_
    # optimizer raises to prevent the silent-waste / DDP-unused-param failure.
    #
    # Study 084: 0.1 (backbone ON). WHICH modules this unfreezes is set by
    # BACKBONE_FINETUNE_SCOPE below.
    #
    # Study 086a: 0.0 -- SPATIAL_RENDER with the backbone FULLY FROZEN. The cleanest
    # transfer test: does the pretrained spatial prior alone, given real structure,
    # beat the bypass head? Only the read_head trains. Flip to 0.1 for 086b (tail
    # unfrozen @ 0.1x LR, scope="tail") to let the backbone adapt its readout.
    #
    # Study 088: 0.1 -- SPATIAL_RENDER with the decoder tail unfrozen (scope="tail")
    # so the backbone can adapt its readout of the rendered field, instead of the
    # frozen encoder collapsing to persistence as it did in 086a (2.94).
    # Study 089: 0.0 -- bypass path never runs the backbone, so nothing to unfreeze.
    # Study 104: 0.1 -- backbone ON, output-proximal tail unfrozen @ 0.1x head LR
    # (scope="tail" below). The 082/085 fine-tune mode re-tested at the new floor.
    # Study 108 (sole change 0.1->0.03): 106 (decoder scope) champion with the
    # backbone group LR mult lowered 0.1->0.03. Motivation: 107 showed the pretrained
    # weights OVER-move at 0.1x (bias flipped under->over-fade when the encoder was
    # unfrozen); this tests whether the decoder itself also wants a slower rate. The
    # head (conditioner + output_head) still trains at full anchor_lr; only the
    # unfrozen pretrained decoder slows to 0.03x. Read the @1000 eval, not @100.
    # Study 110 restores 0.1 (the 106 champion value) so the EMA change is the SOLE
    # variable vs the champion; 108's 0.03 @1000 is still pending, so we do NOT
    # stack the unproven LR change under the EMA test.
    # Study 141: 0.0 -- BYPASS_BACKBONE=True, so the backbone never runs and
    # build_finetune_optimizer raises on a nonzero mult. Restored to 0.1 (the 138
    # value) with the backbone back on.
    BACKBONE_TAIL_LR_MULT = 0.1

    # Study 084 (fine-tune scope). When BACKBONE_TAIL_LR_MULT > 0, this selects
    # which backbone modules the second (low-LR) optimizer group unfreezes:
    #   "tail"    -- study 082's thin output-proximal tail (final PatchExpand +
    #                final up_connect + linear4unpatch).
    #   "decoder" -- study 084's whole bottleneck + decoder (bottleneck_stage4 +
    #                up_stage1/2/3 + all up_connect + all PatchExpand +
    #                linear4unpatch), leaving the ENCODER frozen as the shared
    #                feature extractor reused across multiphysics apps.
    # Not a saved checkpoint key: the cycle_epochs=1 restart re-reads it from this
    # config (like BACKBONE_TAIL_LR_MULT), so it MUST stay consistent across the
    # run or the rebuilt optimizer's param groups won't match the saved state.
    #
    # Study 084 (scope="decoder") REGRESSED to 1.9350 @ 100 obj (vs 080=1.8318,
    # 082=1.8492) -- but 084 ran at BATCH_SIZE=2 (effective 8) to fit the full
    # decoder's activations in VRAM, while 080/082/083 ran at BATCH_SIZE=5
    # (effective 20). That confounds scope with batch. Study 085 is the clean
    # control: the batch-2 TWIN of 082 (scope="tail", backbone ON, mult 0.1). A
    # batch-2-vs-batch-2 tail-vs-decoder comparison isolates the fine-tune scope
    # from the batch/LR regime -> "does unfreezing the whole decoder beat
    # unfreezing just the tail?" Tail scope retains almost no backbone activations,
    # so batch 2 fits with wide headroom (no OOM risk).
    #
    # Study 106: "decoder" -- re-tests scope against the 104 champion (1.4287) at
    # BATCH_SIZE=5, delta/anchor/rollout off, waist 8. Clean single-variable A/B vs
    # 104 (sole change is tail->decoder): does unfreezing the bottleneck + the 8
    # up_stage1 attention blocks beat the thin tail now that the backbone
    # demonstrably HELPS? The only prior data point (085 tail 1.8939 beat 084
    # decoder 1.9350 at batch 2) says tail is the sweet spot, but it was confounded
    # (batch 2, delta-on, old floor) -- 106 confirms or overturns it cleanly.
    # NOTE: decoder scope keeps the full decoder's activations, so watch VRAM at
    # batch 5; if it OOMs, this is the one run that may need batch 2 (a confound to
    # note, not the 104-matched read).
    # Unfreeze scope ladder SETTLED: tail (104, 1.4287) -> decoder (106, 1.4178,
    # CHAMPION) -> full (107, 1.4279, regressed). Unfreezing the shared encoder at
    # 0.1x hurt (bias flipped under->over-fade); the encoder is best left frozen as
    # a feature extractor. Restored to the champion "decoder" scope. "full" remains
    # wired in checkpointing.py if a lower encoder-only LR is ever tried (3rd group).
    # Study 140: "full" (sole change vs 138). 107's loss to decoder (+0.010, inside
    # noise) was under the per-epoch LR sawtooth (warmup back to 1.0x every epoch),
    # on dense truth, and on the old training task. Re-tested on the 138 recipe
    # with the run-long anneal. Encoder trains at the same 0.1x mult as the decoder.
    # Study 141: back to "decoder" (the 138 value). Inert under bypass
    # (BACKBONE_TAIL_LR_MULT=0.0); 140 keeps its own "full" copy of this script.
    # 140 RESULT: "full" 1.2758 vs "decoder" 1.2365 (+0.039, inside seed noise,
    # mixed per band, no over-fade flip) -> keep "decoder" (cheaper, shared
    # encoder). Scope ladder closed.
    BACKBONE_FINETUNE_SCOPE = "decoder"

    # Studies 142-144: 138 / 140 / 141 re-run on the rubin_lsst_ztf realistic,
    # dense and uniform sets (the --kn_*_glob defaults). All three
    # launch from this one script, so the 140 / 141 variant is picked by study
    # number instead of by editing the knobs above between launches.
    if studyIDX == 143:  # = 140: shared encoder fine-tuned too
        BACKBONE_FINETUNE_SCOPE = "full"
    elif studyIDX == 144:  # = 141: backbone bypassed (nothing to unfreeze)
        BYPASS_BACKBONE = True
        BACKBONE_TAIL_LR_MULT = 0.0
    elif studyIDX == 201:  # = 200 with the whole ViT fine-tuned (as 143 vs 142)
        BACKBONE_FINETUNE_SCOPE = "full"
    elif studyIDX in (202, 205, 212, 231):  # = 200 with the ViT bypassed (as 144 vs 142)
        # 205 = the no-backbone leg of the 203/204 event-token triplet. The
        # token readout is zero-init, so 203/204 start AT this model; 205 is a
        # same-config re-seed of 202.
        # 212 = 205 run to 300 epochs (total_epochs set below): the head-only
        # arm on the same anneal as 208/209/211 (TERMINAL_STEPS = 15000).
        # 231 = 212 on the 20-500 Mpc, 25000-object population at 1000 epochs
        # (TERMINAL_STEPS = 50000): the head-only arm of the 228 / 229 / 230
        # ablation, on their schedule.
        BYPASS_BACKBONE = True
        BACKBONE_TAIL_LR_MULT = 0.0

    # Study 203: event tokens. 200-202 tied because the constant pseudo-image
    # makes every ViT token identical, so attention mixes nothing. EVENT_TOKENS
    # runs the pretrained ViT blocks on a token SET instead: one token per valid
    # context event and one query per band at the target Dt. RoPE positions are
    # (band column, time row) in the render layout. The 9 query outputs are read
    # out to EVENT_TOKEN_READOUT channels each and appended to the bypass head
    # input. The readout is zero-init, so the model starts as exactly 202 and
    # the backbone can only add a residual. Decoder scope = last 2 blocks.
    # Study 204: = 203 with all 6 blocks fine-tuned (as 201 vs 200). On the token
    # path "full" = the transformer blocks only (the image embeds never run).
    # Study 206: = 203 re-seeded (torch init is unseeded) and run to 150 epochs
    # instead of the input file's 100, since 203's best val was its last epoch.
    # TERMINAL_STEPS stays 10000 (= 200 epochs x 50 batches), so epochs 1-100 get
    # the same LR as 203: the epoch-100 checkpoint is a pure re-seed, and epochs
    # 101-150 continue the same anneal (LR 0.57x anchor at epoch 100 -> 0.24x).
    # Study 207: = 204 with the ViT at RANDOM init (the checkpoint is not loaded).
    # Separates "the pretrained hydro attention helps" from "any attention over
    # event tokens helps". Full scope, because frozen random blocks would only
    # test random features. The backbone LR mult stays 0.1, so weights are the
    # only change vs 204. (The block peak LR is 0.1 x the ~2.2e-4 head anchor =
    # ~2.2e-5, not the 2e-4 an earlier note here claimed; see Study 210.) Read
    # it vs 203/204 (1.1529/1.1849). If it ties, the pretraining is not the
    # cause; if it regresses, an LR-mult follow-up separates LR from pretraining.
    # Study 208: = 206 (event tokens, decoder scope, mult 0.1) run to 300 epochs,
    # since 206's val loss was still at its minimum at epoch 140-145. A fresh run,
    # not a resume of 206: the CSV row sets TERMINAL_STEPS = 15000 (= 300 epochs
    # x 50 batches), so the cosine anneal reaches MIN_FRACTION on the last epoch
    # instead of stopping part-way down (206 ended at 0.24x anchor).
    # Study 209: = 207 (random-init ViT, event tokens, full scope) run to 300
    # epochs with 208's schedule (TERMINAL_STEPS = 15000). From-scratch blocks
    # may need more steps than pretrained ones, so 207 @100 alone could
    # under-credit random init. Read vs 208 (the same schedule with pretrained
    # weights, decoder scope).
    # Study 210: = 209 with the ViT blocks at the FULL head LR
    # (BACKBONE_TAIL_LR_MULT 0.1 -> 1.0; sole change). The 0.1x mult was tuned in
    # 082-108 to keep PRETRAINED weights from over-moving; 209's blocks are random,
    # so there is nothing to protect, and all 6 blocks (~255M params) trained at 0.1x
    # (peak ~2.2e-5 vs the head's ~2.2e-4 = 2e-3 x sqrt(20) / 40). 209's val loss
    # was still creeping down as the anneal hit its floor. Same 300-epoch schedule
    # (TERMINAL_STEPS = 15000, 250 warmup steps). Read vs 209 (0.8581 uniform).
    # If val loss spikes or goes NaN early, fall back to 0.3.
    # 210 RESULT: 1.0245 uniform, +0.166 vs 209 (mostly spread) -> keep 0.1.
    # Study 211: PRETRAINED ViT, event tokens, FULL scope, mult 0.1, 300 epochs
    # (= 204 run to 300 epochs; = 208 with full scope; = 209 with Kyle's
    # weights). The missing arm of the 208/209 comparison: 208 vs 209 changed
    # init AND scope, so 211 vs 209 isolates init and 211 vs 208 isolates scope,
    # both on the same 300-epoch anneal (TERMINAL_STEPS = 15000).
    # Study 217: = 203 (PRETRAINED ViT, event tokens, decoder scope = last 2
    # blocks, mult 0.1) run to 300 epochs (TERMINAL_STEPS = 15000), redshift off.
    # That is 208 with pivot-direct off: 208 predates the w_z optimizer fix, so its
    # redshift term was exactly zero; turning it off keeps 217 the same model now
    # that w_z trains. Only run as seed replicas (make_seed_sweep --configs 217
    # -> 21700-21704), the pretrained-decoder arm vs the 213 sweep.
    # Study 218: = 213 (fresh-full event tokens, 300 ep, no redshift) with the
    # conditioner (the context summary MLP) removed: the heads see only the token
    # readout + the Dt encoding. Asks whether the summary path carries anything
    # the transformer does not. Read vs 213 / the 21300 sweep (seed floor ~0.05).
    # 218 RESULT: 0.8411 uniform, tie with 213 (0.8515) -> summary dropped.
    # Studies 219 / 220: the pretrained arms on the 218 architecture (no summary),
    # so every ViT arm of the ablation shares one model. 219 = 211 (PRETRAINED,
    # full scope) without the summary; 220 = 217 (PRETRAINED, decoder scope) without
    # it. Both: event tokens, mult 0.1, 300 ep, redshift off. Only run as seed
    # replicas (make_seed_sweep --configs 219 220 -> 21900-, 22000-), read vs the
    # 21800 sweep. The head-only arm (212) keeps its summary: with the ViT bypassed
    # the summary is the only path that sees the context.
    # Study 222: = 218 run to 1000 epochs with the anneal stretched to match
    # (TERMINAL_STEPS = 50000). 213 -> 216 (300 -> 500 ep) gained 0.024, inside
    # seed; 222 asks whether a much longer schedule still pays. Read vs 218/221.
    # Studies 223 / 224: = 218 (300 ep) / 222 (1000 ep) on the 20-500 Mpc,
    # 25000-object population (KN_DATASET above). An epoch is a fixed 50 batches,
    # so at 300 ep each train object is drawn ~15 times vs ~37 on the 10000 set.
    # Not comparable to <= 222 (a fainter population); read 224 vs 223 for the
    # schedule, and 221 scored on the new test split as the before-retrain number.
    # 222 RESULT: 0.7234 uniform (-0.118 vs 218), best epoch 960, val still falling.
    # Study 225: = 222 run to 2000 epochs (TERMINAL_STEPS = 100000), 10000 set.
    # Asks whether 1000 ep is converged or the schedule still pays. Read vs 222.
    # Studies 226 / 227: = 219 (pretrained, full) / 220 (pretrained, decoder) at
    # 2000 epochs, so with 225 (= 218, fresh) the three ViT ablation arms share
    # the 2000-ep schedule. Seed replicas: make_seed_sweep --configs 225 226 227.
    # Studies 228 / 229 / 230: = 225 / 226 / 227 (fresh full / pretrained full /
    # pretrained decoder) on the 20-500 Mpc, 25000-object population at 1000 ep
    # (TERMINAL_STEPS = 50000), so 228 = 224's recipe. 223 -> 224 (300 -> 1000
    # ep) gained 0.067 there, half the 10000 set's 218 -> 222, so 1000 is the
    # schedule; 225 vs 222 tests 2000. Seed replicas: make_seed_sweep --configs
    # 228 229 230; read with 224 as a sixth fresh-weights run.
    # Study 232: = 228 with 2.5x the batches per epoch (NTRN_BATCH 125,
    # TERMINAL_STEPS = 125000), still 1000 epochs. 228 draws each train object
    # ~50 times (1000 ep x 50 batches x 20 samples / 20000), the 911 U-Net 200,
    # and 228 tied 911 with 3 of 5 seeds selecting epoch 1000. 232 asks whether
    # the ViT is under-trained on this set. Read vs 22800 (both seed 0).
    # Study 233: = 232 run to 1500 epochs (TERMINAL_STEPS = 187500), 1.5x 232's
    # samples (~190 draws per train object). 23200's train / val loss was still
    # falling at epoch 1000 with no gap. Launch with --cycle_epochs 100 (a 232
    # job took 6-8 min for 20 epochs). keep_every is 15 at 1500 epochs, so
    # sweep 900:1500:30. Read vs 23200.
    # Study 234: = 229 (PRETRAINED ViT, full scope) on 233's schedule (NTRN_BATCH
    # 125, 1500 epochs, TERMINAL_STEPS = 187500): the full fine-tune at the
    # headline exposure, so 234 vs 233 is init alone. Seed replicas only
    # (make_seed_sweep --configs 234 -> 23400-23404), --cycle_epochs 100 as 233.
    EVENT_TOKENS = False
    EVENT_TOKEN_READOUT = 8
    EVENT_TOKEN_NO_SUMMARY = False
    VIT_RANDOM_INIT = False
    if studyIDX in (
        203, 204, 206, 207, 208, 209, 210, 211, 213, 215, 216, 217, 218, 219, 220,
        222, 223, 224, 225, 226, 227, 228, 229, 230, 232, 233, 234,
    ):
        EVENT_TOKENS = True
    if studyIDX in (
        218, 219, 220, 222, 223, 224, 225, 226, 227, 228, 229, 230, 232, 233, 234,
    ):
        EVENT_TOKEN_NO_SUMMARY = True
    if studyIDX in (
        204, 207, 209, 210, 211, 213, 215, 216, 218, 219, 222, 223, 224, 225, 226,
        228, 229, 232, 233, 234,
    ):
        BACKBONE_FINETUNE_SCOPE = "full"
    if studyIDX == 206:
        total_epochs = 150
    if studyIDX in (
        207, 209, 210, 213, 215, 216, 218, 222, 223, 224, 225, 228, 232, 233,
    ):
        VIT_RANDOM_INIT = True
    if studyIDX == 210:
        BACKBONE_TAIL_LR_MULT = 1.0
    # Study 212: = 205 (ViT bypassed, head only) run to 300 epochs, so all four
    # arms of the 209 / 208 / 211 / 212 comparison share one schedule.
    # Study 216: = 213 (the champion, no redshift) run to 500 epochs with the
    # anneal stretched to match (TERMINAL_STEPS = 25000). 207 -> 209 (100 -> 300
    # ep) gained 0.106; 216 asks whether the schedule is still the lever.
    if studyIDX in (
        208, 209, 210, 211, 212, 213, 215, 216, 217, 218, 219, 220, 222, 223, 224,
        225, 226, 227, 228, 229, 230, 231, 232, 233, 234,
    ):
        total_epochs = {
            216: 500, 222: 1000, 224: 1000, 225: 2000, 226: 2000, 227: 2000,
            228: 1000, 229: 1000, 230: 1000, 231: 1000, 232: 1000, 233: 1500,
            234: 1500,
        }.get(studyIDX, 300)
        # Guard the CSV row: a stale TERMINAL_STEPS would silently cut the
        # anneal short (or leave it flat past the end).
        if terminal_steps != total_epochs * train_batches:
            raise ValueError(
                f"Study {studyIDX} expects TERMINAL_STEPS = {total_epochs} x "
                f"{train_batches} = {total_epochs * train_batches} so the anneal "
                f"spans the whole run; got {terminal_steps}."
            )
    # Study 200: = 142 (decoder scope, mult 0.1) with the LodeRunnerViT backbone.
    # For the ViT, "decoder" = the last 2 of 6 transformer blocks + linear4unpatch;
    # "full" = patch/var/agg/time embeds, temporal_fusion, all 6 blocks and
    # linear4unpatch; see vit_backbone_scope_modules in checkpointing.py.
    if rank == 0:
        print(f"Study {studyIDX}: BACKBONE_ARCH={BACKBONE_ARCH!r}", flush=True)
        print(
            f"Study {studyIDX}: BYPASS_BACKBONE={BYPASS_BACKBONE}, "
            f"BACKBONE_TAIL_LR_MULT={BACKBONE_TAIL_LR_MULT}, "
            f"BACKBONE_FINETUNE_SCOPE={BACKBONE_FINETUNE_SCOPE!r}, "
            f"EVENT_TOKENS={EVENT_TOKENS}, VIT_RANDOM_INIT={VIT_RANDOM_INIT}, "
            f"EVENT_TOKEN_NO_SUMMARY={EVENT_TOKEN_NO_SUMMARY}, "
            f"total_epochs={total_epochs}",
            flush=True,
        )

    # Fourier lead-time conditioning. When > 0, the trainable conditioner and
    # output head receive a 2*DT_FOURIER_BANDS sinusoidal encoding of the lead
    # time Dt, so they can learn a real per-band decay curve instead of a flat
    # persistence value. (Without this, Dt reaches the output only through the
    # frozen backbone, which cannot adapt, so late-time forecasts plateau.) Set
    # to 0 for the legacy architecture (byte-identical; old checkpoints load).
    DT_FOURIER_BANDS = 8

    # Absolute-phase conditioning. When > 0, the conditioner additionally receives
    # a 2*PHASE_FOURIER_BANDS + 1 encoding (sin/cos over log-spaced periods + a
    # log1p magnitude channel) of the ANCHOR PHASE -- days since the curve's first
    # detection. Context rel_t is measured from the first event in the WINDOW, so
    # the model otherwise never sees where on the light curve it sits (pre- vs
    # post-peak), which is exactly what disambiguates the shape/decay. The phase
    # is delivered as a trailing scalar appended to x at every window-mode build
    # site (dataset, rollout, eval). Widens the conditioner first-layer -> fresh
    # study; round-trips via the "phase_fourier_bands" checkpoint key. Requires
    # window mode (needs a well-defined anchor). 0 -> legacy (byte-identical).
    # Bumped 6 -> 10 (study 074 -> next): phase was the lever with clear traction
    # (074 = 1.90 RMSE, new best, biases well-controlled), so give the encoding
    # finer phase resolution. More bands = more log-spaced periods over 1-200 d,
    # so the conditioner can distinguish nearby phases (esp. the fast early
    # decline where the blue-band residual still lives). Widens the conditioner
    # first-layer -> fresh study; round-trips via the checkpoint key.
    PHASE_FOURIER_BANDS = 10

    # Per-object REDSHIFT conditioning (Study 123 -- the PRIMARY remaining lever).
    # When > 0, the conditioner additionally receives a 2*REDSHIFT_FOURIER_BANDS + 1
    # encoding of the object's source redshift (standardized inside the model, then
    # sin/cos over log-spaced periods + a linear channel). Redshift is the distance-
    # modulus / apparent-mag LEVEL knob: apparent mag = absolute mag + distance
    # modulus, so feeding redshift lets the model deconvolve intrinsic luminosity
    # from distance and constrain the late-time fade -- orthogonal info to the
    # capacity/backbone/color levers, which all hit the floor. Targets the blue-
    # band level/bias residual (u RMSE ~2.4 / bias ~-0.9, g ~-0.5) the color head
    # could not fix. Redshift is read from injection_parameters in each .npz and
    # delivered as a trailing scalar appended to x AFTER the phase scalar (fixed
    # order [..., phase?, redshift?]); dataset gate append_redshift is set from
    # this knob. Widens the conditioner first-layer -> fresh study; round-trips via
    # the "redshift_fourier_bands" checkpoint key (default 0 -> old checkpoints
    # strict-load unchanged). This run: ALWAYS-ON (every object carries exact z) =
    # rung-1 ceiling probe ("is there ANY signal?") vs the 116 base. Optional-at-
    # forecast (train-time dropout to a sentinel) is a deliberate follow-up once
    # signal is confirmed. Requires window mode. 0 -> legacy (byte-identical).
    #
    # Study 124 (this Fourier conditioner path, ALWAYS-ON) FAILED: 1.2756 @1000 =
    # +0.024 vs champion 123 (1.2521, a no-op at the seed floor) AND the shared
    # under-fade bias got WORSE (ztfg -0.73->-1.00, u -0.64->-0.93). Routed through
    # the pooled waist alongside every other scalar, z never acts as a level.
    # -> Study 125 turns the Fourier path OFF and instead uses REDSHIFT_PIVOT_DIRECT.
    REDSHIFT_FOURIER_BANDS = 0
    # Standardization constants for redshift, from the rubin_ztf_10000 training set
    # (n=10000: mean 0.01424, std 0.00365, range ~[0.0009, 0.0189]). Baked into the
    # model buffers so the standardization round-trips in the checkpoint. Raw z is
    # tiny, so a day-scaled Fourier bank cannot resolve it unstandardized. Used by
    # BOTH the Fourier path and the pivot-direct level term (which standardizes z
    # before scaling it into the pivot).
    REDSHIFT_MEAN = 0.01424
    REDSHIFT_STD = 0.00365

    # Pivot-direct redshift (Study 125 -- pre-registered escalation after the
    # conditioner path died in 124). Instead of routing z through the pooled
    # conditioner waist, feed STANDARDIZED z straight into the color head's pivot
    # as an additive, band-uniform level term: m_ref <- m_ref + w_z * z_std, with
    # w_z a single learned scalar (init 0 -> byte-identical to the 123 champion at
    # init). Distance modulus is a pure, band-shared level offset -- exactly what
    # the pivot m_ref represents -- so this is the minimal, structurally-forced
    # delivery path the conditioner could not provide. Requires COLOR_ANCHORED_HEAD
    # and window mode; runs WITH the Fourier path off (the raw z scalar still
    # reaches the model because append_redshift fires on either feature). This is
    # the last redshift wiring before the thread closes: if the shared under-fade
    # bias still does not move toward 0, the level residual is not redshift-
    # addressable via this architecture. 0/False -> legacy (byte-identical).
    # Study 130 ran with False (123 base); restored True for the 129 champion.
    REDSHIFT_PIVOT_DIRECT = True
    # Study 213: = 209 with NO redshift input (pivot-direct off -> append_redshift
    # False, the z scalar never reaches the model). NOTE: build_finetune_optimizer
    # never put redshift_pivot_weight in an optimizer group, so w_z stayed at its
    # init 0 in every pivot-direct run since 125 -> 209's redshift term was exactly
    # zero and 213 is effectively a seed re-run of 209.
    # Study 215: = 209 (pivot-direct ON) with build_finetune_optimizer now training
    # w_z -- the first run where the redshift level term is live. Read vs the
    # 209/213 seed pair (0.8581 / 0.8515 uniform, seed floor ~0.05).
    # Studies 211 / 212 join the list for their seed replicas (21100-, 21200-):
    # both originals ran before the w_z fix, so their redshift term was exactly
    # zero; with w_z now trained, pivot-direct ON would make the replicas a
    # different model. Off = the originals, and matches the 213 / 217 sweeps.
    # 231 (= 212 on the 500Mpc set) stays off with it.
    if studyIDX in (
        211, 212, 213, 216, 217, 218, 219, 220, 222, 223, 224, 225, 226, 227,
        228, 229, 230, 231, 232, 233, 234,
    ):
        REDSHIFT_PIVOT_DIRECT = False
    if rank == 0:
        print(
            f"Study {studyIDX}: REDSHIFT_FOURIER_BANDS={REDSHIFT_FOURIER_BANDS}, "
            f"REDSHIFT_PIVOT_DIRECT={REDSHIFT_PIVOT_DIRECT}",
            flush=True,
        )

    # Delta-anchored head. When True, the output head predicts a CHANGE relative
    # to the per-band last observed magnitude (fallback: most-recent observation
    # in any band) instead of an absolute magnitude, so the forecast starts AT the
    # last observation at Dt=0 rather than reconstructing the zero-point from
    # scratch. This kills the ~0.5-0.8 mag lead-0 offset seen in the dense eval.
    # Adds NO parameters (the anchor is derived from x), so old checkpoints still
    # load strict=True; the flag is saved and restored by the loaders. Requires
    # window mode (needs the per-event validity flag). Set False for the absolute
    # head (byte-identical numerics to the pre-delta model).
    # Study 099: FALSE -- absolute head. Tests whether predicting an absolute
    # magnitude beats the delta-from-last-obs parameterization. Delta gives a strong
    # persistence prior at init (forecast starts AT the last obs); absolute must
    # reconstruct the zero-point, so expect a larger lead-0 offset unless the head
    # learns it. Safe with TREND_DECAY_ANCHOR=False (the anchor requires delta).
    # Study 100: FALSE -- delta-off was the single biggest win of the campaign
    # (−0.316 @1000); the delta anchor pins forecasts to the bright near-peak last
    # obs → chronic under-fade. Study 121 re-tested with the fade-only clamp and
    # REGRESSED +0.28 (delta-pin damage on the 6 good bands swamped a real ztfg
    # win). Reverted to the champion absolute head. See STUDY_LOG 121.
    PREDICT_DELTA = False

    # Trend/decay anchor (delta head only). When True, the per-band anchor the
    # head predicts a residual on top of is no longer the flat last-observed value
    # but a locally-extrapolated one: anchor[b] = v_last[b] + slope[b] * Dt, with
    # slope from a least-squares fit over the band's most-recent TREND_SLOPE_K
    # valid events. This lets the forecast LEAN INTO the fade instead of holding
    # flat -- targeting the residual blue-band under-fade (u/ztfg/g) that the
    # flat-hold anchor structurally cannot track. The slope is RAW (unclamped):
    # bands sampled pre-peak can extrapolate continued brightening (accepted
    # risk; the head learns a residual on top). To forbid brightening, clamp the
    # slope non-negative in _band_anchor (one line, flagged there). Adds NO
    # parameters (derived from x/Dt), so old checkpoints load strict=True; the
    # flags round-trip via the loaders. Requires PREDICT_DELTA + window mode.
    #
    # Re-enabled (production): the trend anchor is back ON after the flat-loss
    # ablation. The ablation set this False to isolate whether the trend anchor
    # floored the training loss -- studies 24/40 (flat-hold anchor) descended,
    # while studies 049 (raw slope) and its capped variant (TREND_MAX_OFFSET=1.0)
    # both stayed flat, so the offset cap did NOT restore descent, ruling out
    # raw-slope overshoot as the sole cause. The flat loss was ultimately traced
    # to scheduled-sampling moving difficulty (validation descended), not the
    # anchor, so the trend anchor returns as a production feature. The offset cap
    # (TREND_MAX_OFFSET below) is active while this is True.
    # Study 089b: FALSE -- removes the trend-anchor confound from the dense-context
    # probe. 089 (dense context + trend anchor) regressed to 2.0153 @ 100 vs 080's
    # 1.8318; with two variables changed at once (context source + anchor) the
    # regression can't be pinned. 089b flips only the anchor off (flat-hold), so a
    # Study 091: back to TRUE to match the 080 champion. 089/090 were run at
    # BYPASS_CHANNELS=None (waist 8), so their regression vs 080 (waist 32) was
    # confounded by the waist drop -- 089 (waist 8, dense) 2.0153 landed right on
    # 081 (waist 8, sparse) 2.0208, i.e. dense context was ~neutral, the waist did
    # the damage. 091 pins waist=32 AND anchor=True so context source is the ONLY
    # difference from 080 (1.8318 @100). Clean go/no-go: >=~1.86 -> dense context
    # is useless, distillation dead; well below -> real teacher signal to distill.
    # Study 097: FALSE -- anchor OFF, the rollout-off twin of 096 (which was anchor
    # ON, 1.7896 @1000 on 2->7). Direct A/B for how much of 096's number is the
    # analytic trend extrapolation vs the learned head: if 097 >> 1.7896 the anchor
    # is doing the forecasting; if ~equal the head learned it. Only the anchor flag
    # changes from 096 (sparse, waist 32, batch 5, rollout 1, horizon 5 / 2->7).
    # Study 097/121: FALSE -- the trend anchor (symmetric OR fade-only) regressed;
    # champion uses no anchor. Fade-only variant kept in code (TREND_FADE_ONLY).
    TREND_DECAY_ANCHOR = False
    TREND_SLOPE_K = 3

    # Cap on the extrapolated anchor offset slope*Dt, in per-band z-score units
    # (values are z-scored per band). A steep raw slope times a large Dt (horizon
    # up to ~8 days, 12-step rollout) can push the anchor far past the last real
    # point, so the head must learn a big corrective residual -- which floors the
    # loss and blocks descent (observed in the first raw-slope run). Clamping the
    # offset symmetrically to +/- TREND_MAX_OFFSET keeps the anchor near the data
    # while still letting it lean into the fade. Sign-agnostic: bounds both an
    # over-fast fade and the near-peak brightening the raw slope extrapolates. Set
    # None to disable the cap (raw slope).
    TREND_MAX_OFFSET = 1.0

    # Fade-only trend anchor (requires TREND_DECAY_ANCHOR). When True the per-band
    # local slope is clamped NON-NEGATIVE before extrapolation, so only FADING
    # bands (mag increasing = positive slope in z-score units, since values are
    # (mag-mean)/std, a monotone-increasing transform) lean into their trend;
    # RISING (pre-peak, negative-slope) bands hold FLAT at v_last instead of
    # extrapolating a rise. The 2->10 d forecast region is post-peak decline, so a
    # rising in-window band is pre-peak: its rise WILL turn over at peak, and
    # extrapolating it forward overshoots (predicts too bright) -- the exact
    # under-fade the symmetric anchor caused (study 100: symmetric delta anchor was
    # the −0.316 self-inflicted floor). This clamp keeps the useful fade lean-in
    # (the whole reason to anchor) while removing the doomed-rise overshoot.
    # Study 121: tested TRUE, REGRESSED +0.28 (see STUDY_LOG). Reverted; only
    # active when TREND_DECAY_ANCHOR is also on (currently off).
    TREND_FADE_ONLY = False

    # Per-step weight EMA (Polyak averaging) decay for the trainable params. Read
    # from --ema_decay so it flows through the @input file and survives resubmits.
    # 0 disables EMA. The shadow is saved into and restored from the .pth each
    # epoch so it survives the cycle_epochs=1 process restart.
    EMA_DECAY = args.ema_decay

    # Time-window context mode. When CONTEXT_WINDOW_DAYS is not None, the dataset
    # selects context by a trailing lookback in days (all detections within the
    # last CONTEXT_WINDOW_DAYS), padded to MAX_CONTEXT_LEN with a per-event
    # validity flag, instead of a fixed count of CONTEXT_LEN events. This gives
    # the model real time evolution instead of a single dense night. Set these
    # from the plot_observation_histograms.py time-window sweep. Leave
    # CONTEXT_WINDOW_DAYS = None to use the legacy fixed-count context.
    # Lever 4 (context extent): the 5 d / 24 event widening (study 072) REGRESSED
    # late-time RMSE vs the 2 d / 12 event baseline (071: 2.08 -> 072: 2.25), and
    # study 073 (capacity + phase) only partially recovered it (2.11). The 2 d/12
    # window with the legacy most-recent-M selection is the champion (study 075,
    # RMSE 1.84). The window and the padded width MUST move together -- widening
    # the window while MAX_CONTEXT_LEN stays low just keeps the most-recent events
    # and drops the early rise. The anchor-pinned subsample (studies 077 @ 2 d/12
    # = 2.11, 078 @ 5 d/24 = 2.14) was tested to keep the rise but LOST at every
    # window: late-time forecasting is driven by recent, dense sampling, and both
    # widening the window and spreading the context dilute the local-slope signal.
    # window_select_positions is reverted to the legacy trailing rule, so this
    # 2 d/12 config reproduces the 075 champion exactly.
    # Study 132: MAX_CONTEXT_LEN 12 -> 24 at the SAME 2 d window (sole change vs
    # 129). Untested combination: 072/078 also widened the window to 5 d, 077
    # changed the selection rule. context_overfill_stats.py: the eval context
    # (realistic, phase <= 2 d) over-fills 12 for 57.0% of test objects and the
    # trailing rule drops 13.7% of its in-window events -- always the OLDEST (the
    # first detections / rise) -- vs only 11.0% (realistic) / 16.9% (dense) of
    # training anchors. 24 covers 99.9% of eval contexts and ~all training
    # samples. Widens the conditioner input 144 -> 288; fresh study required.
    # Study 132 RESULT: 1.3431, REGRESSED +0.121 vs 129 (1.2220), every band worse
    # and uniformly too bright (mean|bias| 0.19 -> 0.41; bias-free 1.202 -> 1.267).
    # Reverted to 12.
    CONTEXT_WINDOW_DAYS = 2.0
    MAX_CONTEXT_LEN = 12

    # Study 089 (dense-context CEILING probe). When True, BOTH the training and
    # validation CONTEXT are drawn from the dense companion set (kn_dense_glob)
    # instead of the realistic set -- the model sees the smooth, densely-sampled
    # curve as input rather than the sparse survey detections. This measures the
    # ceiling: "if the model gets the dense context it wants, how good can late-
    # time forecasting get?" -- the go/no-go for whether a distillation TEACHER
    # can be strong enough to be worth distilling from.
    #
    # NOT deployable (real inference only has sparse detections); it is a ceiling
    # probe, and distillation is the mechanism to later recover a sparse-input
    # student from a strong dense-context teacher.
    #
    # HONESTY GUARD: the dense context is still restricted to the SAME
    # CONTEXT_WINDOW_DAYS (2 d) trailing window -- dense sampling WITHIN the
    # allowed observing window, NOT dense samples extending up toward the scored
    # late-time points. This isolates "context richness within the window" and
    # avoids near-leakage between the (dense) context and the (dense) late-time
    # eval targets. The realistic-vs-dense TARGET concat below is disabled under
    # the probe (both context and target come from the dense set already).
    #
    # Study 094: TRUE -- the CLEAN distillation go/no-go. 093 (sparse, batch 5)
    # reproduced 080 at 1.8792 @1000, re-anchoring the batch-5 regime. 094 is its
    # dense-context twin: identical config (waist 32, trend anchor, BATCH_SIZE=5),
    # only PROBE_DENSE_CONTEXT flipped on, so context source is the SOLE difference
    # from 093. Compare 094 to 093 (1.8792), NOT to 080 or the batch-2 runs.
    #   094 << 1.88  -> dense context has extractable late-time signal -> build the
    #                   teacher->student distillation pipeline.
    #   094 ~= 1.88+ -> dense context neutral/harmful -> distillation dead (clean call).
    # Eval MUST pass --probe_dense_context so train/eval both feed dense context.
    #
    # (Prior note, study 092: FALSE was the sparse reproduction control; 093 is that
    # run at batch 5 and it reproduced 080 cleanly, so the harness has NOT drifted.)
    #
    # Study 095: FALSE -- distillation settled (094 no-go), back to the deployable
    # sparse path. 095 tests the 7 d-horizon task redefinition (TARGET_HORIZON_DAYS=5)
    # on sparse context, so it is the 093 champion config with a shorter horizon.
    #
    # Study 102: TRUE -- distillation RE-TEST. The 094 no-go was measured against the
    # old ~1.88 floor, which we now know was a delta-prior/rollout artifact (101 broke
    # it to 1.4640). 102 is the dense-context twin of the 101 CHAMPION: identical
    # config (quantile head, delta OFF, anchor OFF, rollout OFF, waist 32, horizon 8,
    # batch 5), only PROBE_DENSE_CONTEXT flipped on -> context source is the SOLE
    # difference from 101. Compare 102 to 101 (1.4640 @1000 on 2->10), NOT to 094/080.
    #   102 << 1.4640 -> dense context has extractable signal the old parameterization
    #                    masked -> distillation is back on the table.
    #   102 ~= 1.4640 -> dense context still neutral -> distillation stays dead; the
    #                    residual (blue-band tail) is genuinely photometry-limited.
    # Eval MUST pass --probe_dense_context AND --late_time_max_days 10.0.
    # Study 103: FALSE -- distillation re-settled (102 no-go, Δ −0.008 vs 101), back
    # to the deployable sparse path for the waist-8 bypass control.
    PROBE_DENSE_CONTEXT = False

    # Study 127: cross-stream training samples. When True, ADD (not replace) a
    # dataset part that pairs REALISTIC context with a DENSE late-faint target of
    # the SAME object on a shared per-object clock (t0 = first realistic
    # detection). This supplies the deployment mapping the metric scores
    # (sparse realistic context -> dense faint-late target), which the existing
    # realistic and dense-dense concat parts never sample -- there context and
    # target always come from ONE stream, so faint-late ztfg is only ever seen
    # after a recent BRIGHT ztfg context point (horizon-exact diagnostic:
    # 78.3% of training weight), while at eval that context is empty/ztfg-free
    # 51.7% of the time. Uses --kn_dense_glob as the dense target source; needs a
    # dense set to be provided. Off = champion 125 behavior unchanged.
    # Study 130 ran with False (123 base); restored True for the 129 champion.
    ADD_CROSSSTREAM = True

    # Study 134: cross-stream TARGET set. The goal is the TRUE light curve, even
    # below the ZTF limiting magnitude. The dense set is depth-limited (ZTF dense
    # truth stops at ~23 mag), and 133's uniform-truth score showed every band's
    # forecast floors at its dense-training depth: 77% of the ztfg late grid is
    # beyond depth with bias -4.5 mag, invisible to the dense RMSE. When True,
    # the cross-stream part's targets come from --kn_uniform_glob (noise-free, no
    # limiting mag) instead of --kn_dense_glob: same realistic context and same
    # sample count, only the target set changes. The dense-dense part is
    # unchanged. False = 129/133 behavior.
    UNIFORM_CROSSSTREAM_TARGET = True

    # Study 128: dense-dense concat part on/off. The champion recipe adds a
    # dense-CONTEXT / dense-TARGET part (both streams dense) alongside realistic.
    # Study 127 showed that combining THAT part with the new cross-stream part
    # (ADD_CROSSSTREAM) doubles the dense late-faint TARGET supervision and
    # over-teaches the fade: it broke the ztfg plateau (RMSE 1.81->1.59, bias
    # -0.73->+0.00) but flipped every band to a positive over-fade bias (g +0.80,
    # RMSE 1.53->1.74), netting a champion tie (1.2549 vs 123's 1.2521). Setting
    # this False drops the dense-dense part so the ONLY faint-late target supply is
    # the cross-stream part (realistic context -> dense target = the deployment
    # mapping). Pre-registered A/B: does removing the doubled dense supervision keep
    # the ztfg win while pulling the Rubin biases back toward 0? True = champion /
    # 127 behavior (dense-dense present).
    # Study 128 RESULT: NO -- 1.2663, ztfg back to 1.78 (bias -0.89) and all
    # biases back to 125-like levels. The level is set by the dense-target
    # FRACTION of the mix, not by which dense part supplies it. Restored True.
    DENSE_DENSE_CONCAT = True

    # Study 136: dense-dense part TARGET set. Study 135 (uniform cross-stream
    # targets) cut the uniform RMSE 1.99 -> 1.56, almost all in ztfg, but ztfr /
    # ztfi beyond-depth bias barely moved (-2.0 -> -1.9, -1.7 -> -1.6). The
    # dense-dense part is 2.1x the cross part (344822 vs 161894 samples) and its
    # ZTF targets still stop at the ~23 mag dense depth, so it keeps pulling the
    # faint ZTF level bright. When True, the dense-dense part keeps its DENSE
    # context but draws its targets from --kn_uniform_glob (the cross-stream path
    # with dense as the context set; shared clock = first dense event), so no
    # training target is depth-truncated. Needs DENSE_DENSE_CONCAT. False =
    # 135 behavior (dense context -> dense target).
    UNIFORM_DENSEDENSE_TARGET = True

    # Study 129: realistic-context / realistic-TARGET part on/off. Realistic
    # targets are floor-truncated (faint late points dropped), so they skew the
    # learned level bright, while the eval scores DENSE truth. 125/127/128 showed
    # the bias level tracks the dense-target fraction of the mix. Setting this
    # False trains on dense-dense + cross-stream only: every target is dense (the
    # scoring distribution), and the cross part keeps realistic CONTEXT so the
    # deployment mapping is still trained. Norm stats are unaffected (computed
    # from the realistic train files directly). Needs ADD_CROSSSTREAM and
    # DENSE_DENSE_CONCAT on to leave anything to train on. True = 125/127
    # behavior. Study 129 RESULT: 1.2220 (new champion, -0.030 vs 123) -- every
    # band except ztfg centered (mean|bias| 0.19), spread unchanged, so the gain
    # is the bias share of MSE (7.3% -> 3.3%). Study 130 ran with True (123 base).
    REALISTIC_TARGET_CONCAT = False

    # Horizon-covering target sampling (window mode only). When set, each sample
    # draws its target lead time ~uniform in days over (0, TARGET_HORIZON_DAYS]
    # and supervises the event nearest that lead time, instead of always the
    # immediate next event. This flattens the supervised-Dt distribution so the
    # model is trained at the multi-day lead times it is asked to forecast,
    # rather than only at the short gap-to-next-event (p99 ~4d on this set) while
    # rollouts forecast out to ~12d. Set from the plot_observation_histograms.py
    # "Supervised Δt vs forecast horizon" panel (the h=1 tail is the uncovered
    # region). Leave None to supervise the immediate next event as before.
    # Study 095: 5.0 (was 8.0). Task redefinition -- forecast horizon shrunk from
    # 10 d to 7 d PHASE (from trigger), context window kept at 2 d. This is a
    # lead-time-from-anchor value, offset from phase by the 2 d window:
    # phase = lead + CONTEXT_WINDOW_DAYS, so phase 7 -> lead 5. The eval's
    # --late_time_max_days must be set to 7.0 to match (phase-from-trigger).
    # Study 101: 8.0 (back to phase 10, the ORIGINAL 2->10 region). Carries the
    # 100 winners forward (rollout off, delta off, quantile head) but restores the
    # full horizon so the result is DIRECTLY comparable to the 080/093 champion
    # (1.86 @1000 on 2->10). Eval MUST use --late_time_max_days 10.0 to match.
    # Study 138: 8.0 -> 10.0. The eval forecasts from the last detection at
    # phase <= 2 d (median 1.58 d) out to phase 10 d, so leads reach ~9.7 d and
    # ~6.6% of scored targets were beyond the trained 8 d (RMSE 1.91 in the
    # 9.2 d lead bin). Same eval (--late_time_max_days 10.0).
    TARGET_HORIZON_DAYS = 10.0

    # Study 138: only anchors at phase <= MAX_ANCHOR_PHASE_DAYS become training
    # samples (phase on each part's own context clock). The eval always
    # forecasts from phase <= 2 d (--late_time_cutoff_days), but uncapped, only
    # ~64% of cross-stream and ~38% of dense-context anchors were there (dense
    # has ~43 anchors / object, realistic ~20). Side effect: the mix shifts
    # toward realistic context (~16 dense : ~13 realistic anchors / object).
    # None = every anchor (<= 137 behavior).
    # Study 138 RESULT (with the 8->10 horizon + uniform val): uniform 1.2365,
    # -0.095 vs 137, all spread; ZTF r/i beyond-depth more too-bright.
    # Study 139: None (sole change vs 138) to split the cap from the horizon.
    # Study 139 RESULT: uniform 1.3006 (+0.064 vs 138, every band worse) -> the
    # cap carries 138's gain; the 8->10 horizon alone is ~137 (within noise).
    # Study 140: restored to 2.0.
    MAX_ANCHOR_PHASE_DAYS = 2.0

    # Study 138: validate on the eval's task instead of realistic -> realistic.
    # Val = realistic context ending at phase <= 2 d -> a uniform-grid target in
    # (2, 10] d, one fixed seeded draw per (object, draw) so every epoch scores
    # the same samples. The "best epoch" picked by the eval
    # (resolve_best_checkpoint) then tracks the uniform headline. Val losses are
    # not comparable to <= 137 val CSVs. False = realistic-only val.
    # VAL_PHASE_RANGE = (eval --late_time_cutoff_days, --late_time_max_days).
    VAL_UNIFORM_TARGET = True
    VAL_PHASE_RANGE = (2.0, 10.0)
    VAL_DRAWS_PER_OBJECT = 4
    VAL_DRAW_SEED = 0
    # In window mode the model's first layer is sized by the padded width.
    WRAPPER_CONTEXT_LEN = (
        MAX_CONTEXT_LEN if CONTEXT_WINDOW_DAYS is not None else CONTEXT_LEN
    )

    # Multi-step rollout training config (scheduled sampling). n_rollout_steps=1
    # falls back to the standard single-step teacher-forced training.
    n_rollout_steps = args.n_rollout_steps
    tf_start = args.tf_start
    tf_end = args.tf_end
    tf_ramp_epochs = max(1, args.tf_ramp_epochs)
    tf_ramp_start_epoch = args.tf_ramp_start_epoch

    # Nine-band merged event-stream setup (3 ZTF + 6 Rubin/LSST bands). The key
    # set (PS1/SDSS stand-ins through study 141, true LSST ugrizy from 142) is
    # read off the realistic set; _check_dataset below makes the dense and
    # uniform sets match it.
    realistic_files = sorted(glob.glob(args.kn_realistic_glob))
    if not realistic_files:
        raise FileNotFoundError(
            f"--kn_realistic_glob {args.kn_realistic_glob!r} matched no files."
        )
    BAND_KEYS = detect_band_keys(realistic_files[0])
    VALUE_COL = 1
    ERROR_COL = 2
    N_BANDS = len(BAND_KEYS)

    # Upper-limit (non-detection) observations are flagged by a non-finite
    # uncertainty in ERROR_COL. Drop them so the model trains only on real
    # detections; normalization statistics are computed the same way.
    DROP_UPPER_LIMITS = True

    # Per-band loss weighting. Targets are per-band z-scored, so an equal-weight
    # loss lets the large-dynamic-range blue bands (u, g fade to mag ~28-30) be
    # under-fit -- the dense-eval showed a strong under-fade bias there (u
    # ~ -5 mag, g ~ -2 mag). Up-weighting these bands in the TRAINING backward
    # (the recorded per-sample loss stays unweighted so the val CSV remains a
    # comparable yardstick) pushes gradient toward the fades the model currently
    # ignores. The three ZTF bands are also up-weighted (1->2): in autoregressive
    # rollout they lag because ZTF is realistically sampled near peak/early with
    # little late-time context to re-anchor, so they get the least gradient
    # pressure exactly where they fail. Order matches BAND_KEYS =
    # (ztfg, ztfr, ztfi, u, g, r, i, z, y). Set to None
    # to recover the exact equal-weight objective.
    #
    # Study 130: BAND_WEIGHTS_MODE selects how the per-band weights are set.
    #   "manual" -- the hand-set tensor below (every study 893b277..129). Its
    #               rationale is stale: rollout is off, and the u ~-5 mag
    #               under-fade it targeted was measured on a pre-color-head,
    #               delta-on model. A quantile loss's per-band optimum does not
    #               depend on that band's weight, so weights cannot fix a bias;
    #               they only reallocate shared capacity -- and with the color
    #               head's shared pivot m_ref they decide which bands set the
    #               common level. Never A/B-tested.
    #   "std"    -- weight each band by its train-only normalization std. Targets
    #               are z-scored per band, so pinball_z * std_b == pinball in
    #               MAGNITUDES exactly (pinball is linear in the residual): the
    #               objective is then in the same units as the mag-RMSE metric,
    #               with no hand-picked values. Rescaled to mean 1 for readable
    #               logs (the weighted batch loss divides by sum(w), so scale is a
    #               no-op).
    #   "none"   -- equal weight in z-units (BAND_WEIGHTS = None).
    # Study 130 RESULT ("std" on the 123 base): 1.3450, +0.093 -- regressed, and
    # spread rose in EVERY band (bias-free RMSE 1.205 -> 1.316), not a trade
    # between bands. Reverted to "manual".
    BAND_WEIGHTS_MODE = "manual"
    BAND_WEIGHTS = torch.tensor(
        [
            2.0,  # ztfg -- ZTF bands lag in rollout; up-weight from 1->2
            2.0,  # ztfr -- ZTF bands lag in rollout; up-weight from 1->2
            2.0,  # ztfi -- ZTF bands lag in rollout; up-weight from 1->2
            3.0,  # u (sdssu / lsstu) -- worst under-fade, largest up-weight
            2.0,  # g (ps1__g / lsstg)
            1.0,  # r
            1.0,  # i
            1.0,  # z
            1.0,  # y
        ],
        dtype=torch.float32,
    )

    # Lead-time loss weighting (window-mode rollout only). The dense truth has far
    # more points in the slowly-fading late tail than in the 2-5 d rise, so an
    # equal-per-step objective rewards nailing the flat tail and the forecast
    # collapses to a plateau. Weighting each rollout step by 1 / (1 + Dt / tau)
    # gives short-lead steps (the rise, where the model fails) relatively more
    # gradient. Composes multiplicatively with BAND_WEIGHTS. The recorded
    # per-sample loss stays unweighted so the val CSV remains comparable. Set to
    # None to recover the equal-per-step objective. tau ~ a few days.
    DT_WEIGHT_TAU = 3.0

    # Single-step (n_rollout_steps=1) lead-time loss weighting. The champion 111
    # path is single-step and equal-weights all supervised leads (target Dt is
    # ~uniform over (0, TARGET_HORIZON_DAYS]). This knob applies a per-sample
    # weight (1 + Dt/DT_WEIGHT_TAU) ** DT_WEIGHT_GAMMA, composing with
    # BAND_WEIGHTS. gamma > 0 up-weights long-lead (late) samples; gamma < 0
    # down-weights them (gamma = -1 reproduces the rollout path's 1/(1+Dt/tau)
    # shape, which the rollout studies found REDUCES the plateau). None or 0.0 =
    # byte-identical champion equal-weight objective.
    # Study 119: A/B the SIGN -- 119a gamma=+1 (up-weight late, the "error grows
    # with lead" hypothesis), 119b gamma=-1 (down-weight late, matching the
    # rollout plateau-collapse evidence). Read @1000 vs champion 111 (1.3800).
    DT_WEIGHT_GAMMA = None

    optimizer_kwargs = {
        "lr": 1e-4,# 1e-4, #1e-5
        "betas": (0.9, 0.999),
        "eps": 1e-08,
        "weight_decay": 0.01,
    }


    if CONTINUATION:
        (
            model,
            optimizer,
            starting_epoch,
            param_group_lr_mults,
        ) = load_direct_loderunner_checkpoint_9band(
            checkpoint_path=checkpoint,
            model_args=model_args,
            optimizer_kwargs=optimizer_kwargs,
            device=device,
            backbone_tail_lr_mult=BACKBONE_TAIL_LR_MULT,
            backbone_finetune_scope=BACKBONE_FINETUNE_SCOPE,
        )

        if rank == 0:
            print(f"Loaded direct checkpoint from {checkpoint}")
            print(f"Continuing from epoch {starting_epoch}")

        '''  # FIXME block should be unindented if uncommented 
        if CONTINUATION:
            model, optimizer, starting_epoch = load_model_and_optimizer(
                checkpoint,
                optimizer_class=torch.optim.AdamW,
                optimizer_kwargs=optimizer_kwargs,
                available_models=available_models,
                device=device,
            )

            if rank == 0:
                print(f"Loaded temporal checkpoint from {checkpoint}")
                print(f"Continuing from epoch {starting_epoch}")
        '''

    else:
        starting_epoch = 0

        # Seed replicas: fix the init. Every rank seeds identically (DDP
        # broadcasts rank 0's weights anyway).
        if SEED is not None:
            torch.manual_seed(SEED)

        if BACKBONE_ARCH == "vit":
            model = LodeRunnerViT(**model_args)
            model.to(device)

            if VIT_RANDOM_INIT:
                # Study 207: keep the constructor's random init (same arch).
                missing_keys, unexpected_keys = [], []
                if rank == 0:
                    print("VIT_RANDOM_INIT: LodeRunnerViT left at random init; "
                          "pretrained weights NOT loaded.")
            else:
                # The EMA export is a bare state_dict; also accept a wrapped
                # {"model_state_dict": ...} checkpoint of the same model.
                checkpoint_data = torch.load(
                    VIT_PRETRAINED_CHECKPOINT,
                    map_location=device,
                    weights_only=True,
                )
                state_dict = checkpoint_data.get("model_state_dict", checkpoint_data)

                if all(k.startswith("module.") for k in state_dict.keys()):
                    state_dict = {
                        k.replace("module.", "", 1): v for k, v in state_dict.items()
                    }

                # Strict: the ViT config is fixed by this checkpoint, so a
                # mismatch is a config error and must not silently leave layers
                # at random init. (The RoPE centers/scale are non-persistent
                # buffers.)
                missing_keys, unexpected_keys = model.load_state_dict(
                    state_dict,
                    strict=True,
                )
                if rank == 0:
                    print(
                        f"Loaded LodeRunnerViT weights: {VIT_PRETRAINED_CHECKPOINT}"
                    )
        else:
            model = LodeRunner(**model_args)
            model.to(device)

            manual_checkpoint = "/users/atoivonen/data/kyle_vit/study002_modelState_epoch0100_ema_weights.pth" #"/usr/projects/artimis/mpmm/pretrained_models/ddp_ldr_prod_250721/study005_modelState_epoch0100.pth"

            checkpoint_data = torch.load(
                manual_checkpoint,
                map_location=device,
                weights_only=False,
            )

            state_dict = checkpoint_data["model_state_dict"]

            if all(k.startswith("module.") for k in state_dict.keys()):
                state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

            missing_keys, unexpected_keys = model.load_state_dict(
                state_dict,
                strict=False,
            )

        if rank == 0:
            if not VIT_RANDOM_INIT:
                print("Loaded pretrained backbone weights.")
            print("Missing keys:", missing_keys)
            print("Unexpected keys:", unexpected_keys)

        # NOTE: model reconstruction and optimizer creation must run on ALL
        # ranks. If gated behind `if rank == 0:` the non-zero ranks keep the bare
        # LodeRunner and never define `optimizer`, which crashes DDP wrapping /
        # the LR scheduler on multi-GPU runs.
        model.noise_scale = noise_scale

        backbone = model

        model = ScalarTemporalConditionedLodeRunner_9band(
            backbone=backbone,
            context_len=WRAPPER_CONTEXT_LEN,
            n_bands=N_BANDS,
            image_size=model_args["image_size"],
            backbone_channels=8,
            hidden=HIDDEN_CHANNELS,
            context_window_days=CONTEXT_WINDOW_DAYS,
            dt_fourier_bands=DT_FOURIER_BANDS,
            predict_delta=PREDICT_DELTA,
            trend_decay_anchor=TREND_DECAY_ANCHOR,
            trend_slope_k=TREND_SLOPE_K,
            trend_max_offset=TREND_MAX_OFFSET,
            trend_fade_only=TREND_FADE_ONLY,
            pool_mode=POOL_MODE,
            n_quantiles=N_QUANTILES,
            bypass_backbone=BYPASS_BACKBONE,
            bypass_channels=BYPASS_CHANNELS,
            phase_fourier_bands=PHASE_FOURIER_BANDS,
            spatial_render=SPATIAL_RENDER,
            render_context_days=CONTEXT_WINDOW_DAYS,
            render_horizon_days=TARGET_HORIZON_DAYS,
            render_splat=RENDER_SPLAT,
            gather_rows_k=GATHER_ROWS_K,
            color_anchored_head=COLOR_ANCHORED_HEAD,
            color_sed_rank=COLOR_SED_RANK,
            color_sed_dt_independent=COLOR_SED_DT_INDEPENDENT,
            color_ztf_tie_twins=COLOR_ZTF_TIE_TWINS,
            redshift_fourier_bands=REDSHIFT_FOURIER_BANDS,
            redshift_mean=REDSHIFT_MEAN,
            redshift_std=REDSHIFT_STD,
            redshift_pivot_direct=REDSHIFT_PIVOT_DIRECT,
            backbone_dt_in=BACKBONE_DT_IN,
            event_tokens=EVENT_TOKENS,
            event_token_readout=EVENT_TOKEN_READOUT,
            event_token_no_summary=EVENT_TOKEN_NO_SUMMARY,
        ).to(device)

        # Freeze the backbone and (Study 082) optionally unfreeze its OUTPUT-
        # PROXIMAL decoder tail, then build a 1- or 2-group optimizer. See
        # BACKBONE_TAIL_LR_MULT in the config above. If test RMSE drops, the floor
        # is capacity-limited; if train improves but test does not (a gap opens),
        # the model is now data-limited -- both informative given studies
        # 081/train==test showed no gap in the tiny-head regime.
        #
        # build_finetune_optimizer() is the single source of truth for WHICH
        # modules are unfrozen and how the param groups / LR mults are built,
        # shared with the continuation loader so the cycle_epochs=1 restart keeps
        # the tail trainable and rebuilds the same optimizer group structure.
        optimizer, param_group_lr_mults = build_finetune_optimizer(
            model,
            optimizer_kwargs,
            backbone_tail_lr_mult=BACKBONE_TAIL_LR_MULT,
            backbone_finetune_scope=BACKBONE_FINETUNE_SCOPE,
            verbose=(rank == 0),
        )

    # Point loss selected by LOSS_TYPE (see config above). "mse" targets the
    # conditional mean (RMSE-optimal); "huber" (delta=0.1) matches study 44 but
    # down-weights the large-residual tail that dominates RMSE.
    #
    # With a quantile head (N_QUANTILES > 1) the point loss is replaced by the
    # pinball loss over QUANTILE_LEVELS, which models the scatter directly.
    # PinballLoss collapses its quantile axis internally so the epoch/rollout
    # masking and reduction are unchanged.
    if N_QUANTILES > 1:
        loss_fn = PinballLoss(QUANTILE_LEVELS, QUANTILE_WEIGHTS).to(device)
    elif LOSS_TYPE == "mse":
        loss_fn = nn.MSELoss(reduction="none")
    elif LOSS_TYPE == "huber":
        loss_fn = nn.HuberLoss(delta=0.1, reduction="none")
    else:
        raise ValueError(f"LOSS_TYPE must be 'huber' or 'mse', got {LOSS_TYPE!r}.")
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    #############################################
    # Per-step weight EMA (Polyak averaging)
    #############################################
    # Shadow the trainable params only (conditioner + output_head; the frozen
    # backbone is excluded by the requires_grad filter). Keyed by name so it
    # round-trips through the .pth and survives the cycle_epochs=1 restart. On a
    # CONTINUATION, restore the shadow from the checkpoint BEFORE training so the
    # average is not silently reset to the current weights every epoch.
    ema = None
    if EMA_DECAY > 0:
        ema = ParamEMA(
            (
                (n, p)
                for n, p in model.module.named_parameters()
                if p.requires_grad
            ),
            decay=EMA_DECAY,
        )
        if CONTINUATION:
            ema_ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
            ema_sd = ema_ckpt.get("ema_state_dict")
            if ema_sd is not None:
                ema.load_state_dict(ema_sd)
                if rank == 0:
                    print(
                        f"Restored EMA shadow ({len(ema_sd)} tensors) from checkpoint."
                    )
            elif rank == 0:
                print(
                    "No ema_state_dict in checkpoint; EMA initialized from current "
                    "weights (expected on the first EMA-enabled epoch)."
                )

    #############################################
    # Learning Rate Scheduler
    #############################################
    print("Starting epoch: ", starting_epoch)
    # starting_epoch = epochs already completed, each train_batches scheduler
    # steps, so the restored step is train_batches * starting_epoch - 1 (the
    # constructor's initial step() then lands on the uninterrupted-run value).
    # Was train_batches * (starting_epoch - 1): one epoch behind, harmless while
    # the LR ignored last_epoch, wrong under LR_GLOBAL_STEP.
    if starting_epoch == 0:
        last_epoch = -1
    else:
        last_epoch = train_batches * starting_epoch - 1

    # Scale the anchor LR by global batchsize
    #
    # # For multi-node
    lr_scale = np.sqrt(float(Ngpus) * float(Knodes) * float(batch_size))
    original_batchsize = 40.0  # 1 node, 4 gpus, 10 samples/gpu
    ddp_anchor_lr = anchor_lr * lr_scale / original_batchsize
    #
    # For single node
    # ddp_anchor_lr = anchor_lr

    LRsched = LambdaLR(
        optimizer,
        lr_lambda=lambda step: 1.0,
        last_epoch=last_epoch,
    )


    LRsched = CosineWithWarmupScheduler(
        optimizer,
        anchor_lr=ddp_anchor_lr,
        terminal_steps=terminal_steps,
        warmup_steps=warmup_steps,
        num_cycles=num_cycles,
        min_fraction=min_fraction,
        last_epoch=last_epoch,
        # Preserve the head-vs-backbone-tail LR ratio (Study 082). [1.0] when the
        # backbone is frozen -> byte-identical to the legacy single-group schedule.
        lr_mults=param_group_lr_mults,
        global_step=LR_GLOBAL_STEP,
    )
    if rank == 0:
        print(
            f"LR schedule: global_step={LR_GLOBAL_STEP}, restored step "
            f"{last_epoch + 1}, lr now {LRsched.get_last_lr()[0]:.3e} "
            f"(anchor {ddp_anchor_lr:.3e}, warmup {warmup_steps}, "
            f"terminal {terminal_steps})",
            flush=True,
        )

    #############################################
    # Data Initialization (Distributed Dataloader)
    #############################################
    #train_dataset = LSC_rho2rho_temporal_DataSet(
    #    args.LSC_NPZ_DIR,
    #    file_prefix_list=train_filelist,
    #    max_timeIDX_offset=2,
    #    max_file_checks=10,
    #    half_image=True,
    #)
    #val_dataset = LSC_rho2rho_temporal_DataSet(
    #    args.LSC_NPZ_DIR,
    #    file_prefix_list=validation_filelist,
    #    max_timeIDX_offset=2,
    #    max_file_checks=10,
    #    half_image=True,
    #)

    '''

    train_dataset = Kilonova_lc_img_DataSet_channels_context(
        half_image=False,
        context_len=CONTEXT_LEN,
        #N_imgs=100,
    )

    val_dataset = Kilonova_lc_img_DataSet_channels_context(
        half_image=False,
        context_len=CONTEXT_LEN,
        #N_imgs=20, #100,
    )
    '''
    '''
    train_dataset = Kilonova_lc_scalar_context_DataSet(
        context_len=CONTEXT_LEN,
    )

    val_dataset = Kilonova_lc_scalar_context_DataSet(
        context_len=CONTEXT_LEN,
    )
    '''

    # Normalization statistics are computed over the TRAIN objects only (of the
    # realistic set) to avoid val/test leakage. The stats path is distinct from
    # the old all-files cache so a stale/leaky cache can't be silently reused,
    # and per band key set so the LSST run never loads the PS1 stats (and per
    # population, so 223 / 224 never load the 10000 set's).
    norm_stats_path = default_norm_stats_path(BAND_KEYS, KN_DATASET)
    train_norm_files = sorted(
        f
        for f in realistic_files
        if os.path.splitext(os.path.basename(f))[0] in train_stems
    )
    if rank == 0:
        print(
            f"Band keys ({band_set_name(BAND_KEYS)}): {list(BAND_KEYS)}; "
            f"norm stats: {norm_stats_path}",
            flush=True,
        )

    if rank == 0:
        band_means, band_stds = load_or_compute_band_normalization(
            stats_path=norm_stats_path,
            band_keys=BAND_KEYS,
            value_col=VALUE_COL,
            error_col=ERROR_COL,
            drop_upper_limits=DROP_UPPER_LIMITS,
            file_prefix_list=train_norm_files,
        )

    dist.barrier()

    if rank != 0:
        stats = np.load(norm_stats_path, allow_pickle=True)
        band_means = stats["means"].astype(np.float32)
        band_stds = stats["stds"].astype(np.float32)
        stats.close()

    if rank == 0:
        print("Using band normalization:")
        print("band_means:", band_means)
        print("band_stds:", band_stds)

    # Resolve the per-band loss weights now that the train-only stds are known
    # (identical on every rank: rank 0 writes the stats file, the rest read it).
    if BAND_WEIGHTS_MODE == "std":
        _bw = np.asarray(band_stds, dtype=np.float32)
        BAND_WEIGHTS = torch.tensor(_bw / _bw.mean(), dtype=torch.float32)
    elif BAND_WEIGHTS_MODE == "none":
        BAND_WEIGHTS = None
    elif BAND_WEIGHTS_MODE != "manual":
        raise ValueError(
            "BAND_WEIGHTS_MODE must be 'manual', 'std' or 'none', got "
            f"{BAND_WEIGHTS_MODE!r}."
        )
    if rank == 0:
        print(
            f"Band loss weights ({BAND_WEIGHTS_MODE}):",
            None if BAND_WEIGHTS is None else BAND_WEIGHTS.tolist(),
            flush=True,
        )

    # Object-level split makes every DDP rank build an identical-length dataset:
    # the train/val stem sets come from static files (no RNG), the file list is
    # sorted(glob(...)) then filtered by stem, and N_imgs=0 uses all matched
    # files (no np.random.choice). So no per-rank subset desync is possible.
    # (The remaining random.shuffle inside the dataset only reorders files; it
    # does not change the sample count.) Seed once for reproducibility only --
    # this is no longer load-bearing for rank sync. Keep N_imgs=0; N_imgs>0 would
    # reintroduce the unseeded-choice desync.
    DATA_SEED = 42
    np.random.seed(DATA_SEED)
    random.seed(DATA_SEED)

    def _make_9band(
        data_glob: str,
        object_ids: set,
        target_data_glob: str = None,
        target_drop_upper_limits: bool = None,
        target_random_tiebreak: bool = False,
        max_anchor_phase: float = None,
        eval_matched_phase: tuple = None,
    ) -> Kilonova_lc_scalar_context_DataSet_9band:
        """Build a 9-band dataset over one directory restricted to object_ids.

        When ``target_data_glob`` is set, cross-stream mode: context is drawn from
        ``data_glob`` and the target from ``target_data_glob`` (same objects,
        shared per-object clock). ``target_drop_upper_limits`` overrides the
        upper-limit dropping for the target stream only (None = same as the
        context); ``target_random_tiebreak`` breaks equal-lead target ties at
        random (needed for the band-synchronous uniform grid).
        ``max_anchor_phase`` keeps only anchors at phase <= that value;
        ``eval_matched_phase`` builds the fixed eval-matched validation set
        (``VAL_DRAWS_PER_OBJECT`` / ``VAL_DRAW_SEED``). See the dataset docstring.
        """
        return Kilonova_lc_scalar_context_DataSet_9band(
            N_imgs=0,
            context_len=CONTEXT_LEN,
            band_keys=BAND_KEYS,
            value_col=VALUE_COL,
            error_col=ERROR_COL,
            drop_upper_limits=DROP_UPPER_LIMITS,
            means=band_means,
            stds=band_stds,
            n_rollout_steps=n_rollout_steps,
            context_window_days=CONTEXT_WINDOW_DAYS,
            max_context_len=MAX_CONTEXT_LEN,
            target_horizon_days=TARGET_HORIZON_DAYS,
            data_glob=data_glob,
            object_ids=object_ids,
            append_phase=PHASE_FOURIER_BANDS > 0,
            append_redshift=REDSHIFT_FOURIER_BANDS > 0 or REDSHIFT_PIVOT_DIRECT,
            target_data_glob=target_data_glob,
            target_drop_upper_limits=target_drop_upper_limits,
            target_random_tiebreak=target_random_tiebreak,
            max_anchor_phase=max_anchor_phase,
            eval_matched_phase=eval_matched_phase,
            eval_draws_per_object=VAL_DRAWS_PER_OBJECT,
            eval_draw_seed=VAL_DRAW_SEED,
        )

    if PROBE_DENSE_CONTEXT:
        # Study 089 dense-context ceiling probe: BOTH train and val CONTEXT come
        # from the dense set (the model sees the smooth curve as input). The 2 d
        # window (CONTEXT_WINDOW_DAYS, applied inside _make_9band) still bounds the
        # context, so this is dense-WITHIN-window, not leakage toward the scored
        # late-time points. No realistic/dense concat -- the dense set is both the
        # context and the supervision here.
        if not (args.kn_dense_glob and glob.glob(args.kn_dense_glob)):
            raise FileNotFoundError(
                "PROBE_DENSE_CONTEXT=True but kn_dense_glob matched no files: "
                f"{args.kn_dense_glob!r}. The probe requires the dense set."
            )
        train_dataset = _make_9band(args.kn_dense_glob, train_stems)
        val_dataset = _make_9band(args.kn_dense_glob, val_stems)
        if rank == 0:
            print(
                f"PROBE_DENSE_CONTEXT: train+val context from DENSE set "
                f"({len(train_dataset)} train / {len(val_dataset)} val samples), "
                f"bounded to {CONTEXT_WINDOW_DAYS} d window. NOT deployable "
                "(ceiling probe).",
                flush=True,
            )
    else:
        # Realistic TRAIN objects (unless REALISTIC_TARGET_CONCAT=False) plus, if a
        # dense set is provided and matches files, the SAME train objects viewed
        # densely -- concatenated to supervise late-time behavior. Validation stays
        # realistic-only (matches the deployment metric).
        train_parts = []
        for data_glob in (
            args.kn_realistic_glob, args.kn_dense_glob, args.kn_uniform_glob
        ):
            if data_glob:
                summary = _check_dataset(data_glob, BAND_KEYS, train_stems)
                if rank == 0:
                    print(f"Data set {summary}", flush=True)
        if REALISTIC_TARGET_CONCAT:
            train_real = _make_9band(
                args.kn_realistic_glob,
                train_stems,
                max_anchor_phase=MAX_ANCHOR_PHASE_DAYS,
            )
            train_parts.append(train_real)
        elif rank == 0:
            print(
                "REALISTIC_TARGET_CONCAT=False: realistic-target part omitted "
                "(Study 129; every training target is dense).",
                flush=True,
            )

        # Uniform-grid targets (Studies 134/136): the rows are all truth, so no
        # upper-limit dropping on targets, and every band shares each grid time,
        # so equal-lead ties are broken at random (else every target would be
        # ztfg, the first band).
        if UNIFORM_CROSSSTREAM_TARGET or (
            DENSE_DENSE_CONCAT and UNIFORM_DENSEDENSE_TARGET
        ):
            if not (args.kn_uniform_glob and glob.glob(args.kn_uniform_glob)):
                raise FileNotFoundError(
                    "A uniform-target part is enabled but kn_uniform_glob matched "
                    f"no files: {args.kn_uniform_glob!r}."
                )

        if (
            DENSE_DENSE_CONCAT
            and args.kn_dense_glob
            and glob.glob(args.kn_dense_glob)
        ):
            if UNIFORM_DENSEDENSE_TARGET:
                # Study 136: dense CONTEXT -> uniform TARGET via the cross-stream
                # path (dense is the context set, so its clock is the first
                # dense event -- the same clock as the single-stream dense part).
                train_dense = _make_9band(
                    args.kn_dense_glob,
                    train_stems,
                    target_data_glob=args.kn_uniform_glob,
                    target_drop_upper_limits=False,
                    target_random_tiebreak=True,
                    max_anchor_phase=MAX_ANCHOR_PHASE_DAYS,
                )
                dense_target_name = "uniform"
            else:
                train_dense = _make_9band(
                    args.kn_dense_glob,
                    train_stems,
                    max_anchor_phase=MAX_ANCHOR_PHASE_DAYS,
                )
                dense_target_name = "dense"
            if len(train_dense) > 0:
                train_parts.append(train_dense)
                if rank == 0:
                    print(
                        f"Dense training set added: {len(train_dense)} samples "
                        f"(dense context -> {dense_target_name} target).",
                        flush=True,
                    )
            elif rank == 0:
                print(
                    "Dense glob matched files but yielded 0 samples for the train "
                    "split; training on realistic set only.",
                    flush=True,
                )
        elif rank == 0 and not DENSE_DENSE_CONCAT:
            print(
                "DENSE_DENSE_CONCAT=False: dense-dense part omitted (Study 128 "
                "A/B; cross-stream is the sole dense-target supply).",
                flush=True,
            )
        elif rank == 0 and args.kn_dense_glob:
            print(
                "Dense glob set but matched no files; training on realistic set "
                "only.",
                flush=True,
            )

        # Study 127: cross-stream part -- realistic CONTEXT paired with a DENSE
        # late-faint TARGET of the same object on a shared clock. ADDED to (not
        # replacing) the realistic and dense-dense parts, so no existing
        # supervision is lost; this part alone carries the sparse-context ->
        # faint-late mapping the eval scores. Study 134: with
        # UNIFORM_CROSSSTREAM_TARGET the targets are the uniform-grid true curve
        # (no limiting mag), so faint-late supervision reaches below the ZTF
        # depth (glob checked above).
        if UNIFORM_CROSSSTREAM_TARGET:
            cross_target_glob = args.kn_uniform_glob
            cross_target_drop_ul = False
            cross_target_tiebreak = True
            cross_target_name = "uniform"
        else:
            cross_target_glob = args.kn_dense_glob
            cross_target_drop_ul = None
            cross_target_tiebreak = False
            cross_target_name = "dense"
        if (
            ADD_CROSSSTREAM
            and cross_target_glob
            and glob.glob(cross_target_glob)
        ):
            train_cross = _make_9band(
                args.kn_realistic_glob,
                train_stems,
                target_data_glob=cross_target_glob,
                target_drop_upper_limits=cross_target_drop_ul,
                target_random_tiebreak=cross_target_tiebreak,
                max_anchor_phase=MAX_ANCHOR_PHASE_DAYS,
            )
            if len(train_cross) > 0:
                train_parts.append(train_cross)
                if rank == 0:
                    print(
                        f"Cross-stream training set added: {len(train_cross)} "
                        f"samples (realistic context -> {cross_target_name} "
                        "target).",
                        flush=True,
                    )
            elif rank == 0:
                print(
                    "Cross-stream enabled but yielded 0 samples; skipping.",
                    flush=True,
                )

        if not train_parts:
            raise ValueError(
                "No training parts built: REALISTIC_TARGET_CONCAT=False needs "
                "DENSE_DENSE_CONCAT and/or ADD_CROSSSTREAM with a matching "
                f"kn_dense_glob ({args.kn_dense_glob!r})."
            )
        if rank == 0:
            print(
                "Training parts: "
                + ", ".join(str(len(p)) for p in train_parts)
                + f" samples (total {sum(len(p) for p in train_parts)}).",
                flush=True,
            )
        train_dataset = (
            ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
        )

        if rank == 0 and MAX_ANCHOR_PHASE_DAYS is not None:
            print(
                f"MAX_ANCHOR_PHASE_DAYS={MAX_ANCHOR_PHASE_DAYS}: training anchors "
                f"capped at phase <= {MAX_ANCHOR_PHASE_DAYS} d (Study 138).",
                flush=True,
            )

        if VAL_UNIFORM_TARGET:
            # Study 138: the eval's task on the val objects -- realistic context
            # ending at phase <= 2 d -> uniform target in (2, 10] d
            # (VAL_PHASE_RANGE), fixed seeded draws. All targets are truth (no upper-limit
            # drop); draws are uniform over the scored grid points, so no band
            # tie-break is needed.
            if not (args.kn_uniform_glob and glob.glob(args.kn_uniform_glob)):
                raise FileNotFoundError(
                    "VAL_UNIFORM_TARGET=True but kn_uniform_glob matched no "
                    f"files: {args.kn_uniform_glob!r}."
                )
            val_dataset = _make_9band(
                args.kn_realistic_glob,
                val_stems,
                target_data_glob=args.kn_uniform_glob,
                target_drop_upper_limits=False,
                eval_matched_phase=VAL_PHASE_RANGE,
            )
            if rank == 0:
                n_val_obj = len(val_dataset) // VAL_DRAWS_PER_OBJECT
                n_val_used = val_batches * batch_size * world_size
                print(
                    f"Validation: realistic ctx (phase <= {VAL_PHASE_RANGE[0]} d)"
                    f" -> uniform target in ({VAL_PHASE_RANGE[0]}, "
                    f"{VAL_PHASE_RANGE[1]}] d, "
                    f"{n_val_obj} objects x {VAL_DRAWS_PER_OBJECT} draws = "
                    f"{len(val_dataset)} samples; {n_val_used} scored per epoch "
                    f"(val_batches {val_batches} x batch {batch_size} x "
                    f"{world_size} ranks).",
                    flush=True,
                )
        else:
            val_dataset = _make_9band(args.kn_realistic_glob, val_stems)


    # Seed replicas: the DataLoader workers seed numpy (the lead-time / target
    # draws) from the torch RNG, and cycle_epochs=1 restarts the process every
    # epoch, so reseed per (seed, epoch, rank) -- a bare SEED would replay the
    # same draw stream every epoch and on every rank. (The model is already
    # built, so this does not touch the init.)
    if SEED is not None:
        torch.manual_seed((SEED * 100003 + starting_epoch + 1) * 1009 + rank)

    # NOTE: For DDP the batch_size is the per-GPU batch_size!!!
    train_dataloader = make_distributed_dataloader(
        train_dataset,
        batch_size,
        shuffle=True,
        num_workers=num_workers,
        rank=rank,
        world_size=world_size,
        seed=SEED if SEED is not None else 0,
    )
    val_dataloader = make_distributed_dataloader(
        val_dataset,
        batch_size,
        shuffle=False,
        num_workers=num_workers,
        rank=rank,
        world_size=world_size,
    )

    #############################################
    # Training Loop (Modified for DDP)
    #############################################
    # Train Model
    print("Training Model . . .")
    starting_epoch += 1
    ending_epoch = min(starting_epoch + cycle_epochs, total_epochs + 1)

    TIME_EPOCH = True
    for epochIDX in range(starting_epoch, ending_epoch):
        print('%%%%%%%%%%%%%')
        print(epochIDX)
        print('%%%%%%%%%%%%%')
        train_sampler = train_dataloader.sampler
        train_sampler.set_epoch(epochIDX)

        # For timing epochs
        if TIME_EPOCH:
            # Synchronize before starting the timer
            #dist.barrier()  # Ensure that all nodes sync
            torch.cuda.synchronize(device)  # Ensure GPUs on each node sync
            # Time each epoch and print to stdout
            startTime = time.time()


        if n_rollout_steps > 1:
            # Linearly anneal the teacher-forcing ratio from tf_start to tf_end
            # over tf_ramp_epochs, then hold at tf_end. The ramp is measured from
            # tf_ramp_start_epoch so it works correctly on a continuation, where
            # epoch numbering carries over from the previous run.
            frac = max(
                0.0,
                min(
                    1.0,
                    (epochIDX - 1 - tf_ramp_start_epoch) / tf_ramp_epochs,
                ),
            )
            teacher_forcing_ratio = tf_start + (tf_end - tf_start) * frac

            if rank == 0:
                print(
                    f"Rollout training: n_rollout_steps={n_rollout_steps}, "
                    f"teacher_forcing_ratio={teacher_forcing_ratio:.4f}",
                    flush=True,
                )

            train_DDP_scalar_temporal_loderunner_epoch_9band_rollout(
                training_data=train_dataloader,
                validation_data=val_dataloader,
                num_train_batches=train_batches,
                num_val_batches=val_batches,
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                LRsched=LRsched,
                epochIDX=epochIDX,
                train_per_val=train_per_val,
                train_rcrd_filename=trn_rcrd_filename,
                val_rcrd_filename=val_rcrd_filename,
                device=device,
                rank=rank,
                world_size=world_size,
                n_bands=N_BANDS,
                teacher_forcing_ratio=teacher_forcing_ratio,
                window_mode=CONTEXT_WINDOW_DAYS is not None,
                context_window_days=CONTEXT_WINDOW_DAYS,
                max_context_len=MAX_CONTEXT_LEN,
                band_weights=BAND_WEIGHTS,
                dt_weight_tau=DT_WEIGHT_TAU,
                ema=ema,
                train_diag_rcrd_filename=traindiag_rcrd_filename,
                grad_clip_norm=GRAD_CLIP_NORM,
            )
        else:
            #train_DDP_loderunner_epoch(
            train_DDP_scalar_temporal_loderunner_epoch_9band(
                training_data=train_dataloader,
                validation_data=val_dataloader,
                num_train_batches=train_batches,
                num_val_batches=val_batches,
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                LRsched=LRsched,
                epochIDX=epochIDX,
                train_per_val=train_per_val,
                train_rcrd_filename=trn_rcrd_filename,
                val_rcrd_filename=val_rcrd_filename,
                device=device,
                rank=rank,
                world_size=world_size,
                band_weights=BAND_WEIGHTS,
                ema=ema,
                grad_clip_norm=GRAD_CLIP_NORM,
                dt_weight_gamma=DT_WEIGHT_GAMMA,
                dt_weight_tau=DT_WEIGHT_TAU,
            )

        print(f"[rank {rank}] finished epoch", flush=True)


        if TIME_EPOCH:
            # Synchronize before stopping the timer
            torch.cuda.synchronize(device)  # Ensure GPUs on each node sync
            #dist.barrier()  # Ensure that all nodes sync
            # Time each epoch and print to stdout
            endTime = time.time()

        epoch_time = (endTime - startTime) / 60

        # Print Summary Results
        if rank == 0:
            print(f"Completed epoch {epochIDX}...", flush=True)
            print(f"Epoch time (minutes): {epoch_time:.2f}", flush=True)
            if REDSHIFT_PIVOT_DIRECT:
                # Should move off 0 after epoch 1 (it stayed 0 before study 215).
                w_z = model.module.redshift_pivot_weight.item()
                print(f"redshift_pivot_weight (w_z): {w_z:+.5f}", flush=True)

        # Save model and optimizer
        #chkpt_name_str = f'study{studyIDX:03d}_modelState_epoch{epochIDX:04d}.pth'
        #new_chkpt_path = os.path.join("./", chkpt_name_str)

        if rank == 0:
            chkpt_name_str = f"study{RUN_STUDY:03d}_modelState_epoch{epochIDX:04d}.pth"
            new_chkpt_path = os.path.join("./", chkpt_name_str)

            print(f"Saving checkpoint: {new_chkpt_path}", flush=True)

            torch.save(
                {
                    "epoch": epochIDX,
                    "model_class": "ScalarTemporalConditionedLodeRunner_9band",
                    "backbone_class": (
                        "LodeRunnerViT" if BACKBONE_ARCH == "vit" else "LodeRunner"
                    ),
                    "backbone_dt_in": BACKBONE_DT_IN,
                    "event_tokens": EVENT_TOKENS,
                    "event_token_readout": EVENT_TOKEN_READOUT,
                    "event_token_no_summary": EVENT_TOKEN_NO_SUMMARY,
                    "model_args": model_args,
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "noise_scale": noise_scale,
                    "predicts_delta": False,
                    "target_type": "value_9band",
                    "context_len": CONTEXT_LEN,
                    "n_bands": N_BANDS,
                    "band_keys": list(BAND_KEYS),
                    "backbone_channels": 8,
                    "hidden": HIDDEN_CHANNELS,
                    "dt_fourier_bands": DT_FOURIER_BANDS,
                    "predict_delta": PREDICT_DELTA,
                    "trend_decay_anchor": TREND_DECAY_ANCHOR,
                    "trend_slope_k": TREND_SLOPE_K,
                    "trend_max_offset": TREND_MAX_OFFSET,
                    "trend_fade_only": TREND_FADE_ONLY,
                    "pool_mode": POOL_MODE,
                    "n_quantiles": N_QUANTILES,
                    "quantile_levels": list(QUANTILE_LEVELS),
                    "loss_type": LOSS_TYPE,
                    "grad_clip_norm": GRAD_CLIP_NORM,
                    "lr_global_step": LR_GLOBAL_STEP,
                    "max_anchor_phase_days": MAX_ANCHOR_PHASE_DAYS,
                    "val_uniform_target": VAL_UNIFORM_TARGET,
                    "bypass_backbone": BYPASS_BACKBONE,
                    "bypass_channels": BYPASS_CHANNELS,
                    "phase_fourier_bands": PHASE_FOURIER_BANDS,
                    "spatial_render": SPATIAL_RENDER,
                    "render_context_days": CONTEXT_WINDOW_DAYS,
                    "render_horizon_days": TARGET_HORIZON_DAYS,
                    "render_splat": RENDER_SPLAT,
                    "gather_rows_k": GATHER_ROWS_K,
                    "color_anchored_head": COLOR_ANCHORED_HEAD,
                    "color_sed_rank": COLOR_SED_RANK,
                    "color_sed_dt_independent": COLOR_SED_DT_INDEPENDENT,
                    "color_ztf_tie_twins": COLOR_ZTF_TIE_TWINS,
                    "redshift_fourier_bands": REDSHIFT_FOURIER_BANDS,
                    "redshift_mean": REDSHIFT_MEAN,
                    "redshift_std": REDSHIFT_STD,
                    "redshift_pivot_direct": REDSHIFT_PIVOT_DIRECT,
                    "ema_decay": EMA_DECAY,
                    "ema_state_dict": (
                        ema.state_dict() if ema is not None else None
                    ),
                    "dt_weight_tau": DT_WEIGHT_TAU,
                    "dt_weight_gamma": DT_WEIGHT_GAMMA,
                    "band_weights_mode": BAND_WEIGHTS_MODE,
                    "band_weights": (
                        BAND_WEIGHTS.tolist()
                        if BAND_WEIGHTS is not None
                        else None
                    ),
                    "n_rollout_steps": n_rollout_steps,
                    "context_window_days": CONTEXT_WINDOW_DAYS,
                    "max_context_len": MAX_CONTEXT_LEN,
                    "target_horizon_days": TARGET_HORIZON_DAYS,
                    "probe_dense_context": PROBE_DENSE_CONTEXT,
                    "add_crossstream": ADD_CROSSSTREAM,
                    "uniform_crossstream_target": UNIFORM_CROSSSTREAM_TARGET,
                    "kn_uniform_glob": args.kn_uniform_glob,
                    "dense_dense_concat": DENSE_DENSE_CONCAT,
                    "uniform_densedense_target": UNIFORM_DENSEDENSE_TARGET,
                    "realistic_target_concat": REALISTIC_TARGET_CONCAT,
                    "train_filelist": args.train_filelist,
                    "validation_filelist": args.validation_filelist,
                    "kn_realistic_glob": args.kn_realistic_glob,
                    "kn_dense_glob": args.kn_dense_glob,
                    "norm_stats_path": norm_stats_path,
                    "kn_dataset": KN_DATASET,
                    "config_study": studyIDX,
                    "seed": SEED,
                },
                new_chkpt_path,
            )

            print(f"Saved checkpoint: {new_chkpt_path}", flush=True)

            # Maintain a stable "_best" checkpoint = the lowest-median-val-loss
            # epoch so far. Stateless (rebuilds history from the val record CSVs
            # each call), so it survives the cycle_epochs=1 restart. Selection is
            # by val loss (a proxy for late-time RMSE) -- eval the _best epoch, or
            # use it to seed a small candidate set for the dense eval. Guarded so a
            # missing record (e.g. an epoch skipped by train_per_val) is a no-op.
            best_val_glob = val_rcrd_filename.replace("<epochIDX>", "*")
            best_epoch, best_loss, best_path = update_best_checkpoint(
                RUN_STUDY, best_val_glob, ckpt_dir="./"
            )
            if best_epoch is not None:
                print(
                    f"Best-so-far val epoch {best_epoch} "
                    f"(median loss {best_loss:.6f}) -> {best_path}",
                    flush=True,
                )

            # Thin out the per-epoch checkpoints (~4.7 GB each for the full-scope
            # ViT): keep the last 2 whole for the restart chain, keep every
            # keep_every-th epoch and the best val epoch as model-only files for
            # the --sweep_epochs evals, delete the rest. keep_every 10 / 20 at
            # 1000 / 2000 epochs still covers the 600:1000:20 / 1200:2000:40
            # sweeps. A cleanup failure must not stop the run.
            keep_every = max(10, total_epochs // 100)
            try:
                deleted, slimmed = prune_epoch_checkpoints(
                    RUN_STUDY,
                    epochIDX,
                    keep_last=2,
                    keep_every=keep_every,
                    protect=(best_epoch,) if best_epoch is not None else (),
                )
                if deleted or slimmed:
                    print(
                        f"Pruned checkpoints (keep every {keep_every}): "
                        f"{len(deleted)} deleted, {len(slimmed)} slimmed",
                        flush=True,
                    )
            except (OSError, RuntimeError) as err:
                print(f"WARNING: checkpoint pruning failed: {err}", flush=True)

    if rank == 0:
        #############################################
        # Continue if Necessary
        #############################################
        FINISHED_TRAINING = epochIDX + 1 > total_epochs
        if not FINISHED_TRAINING:
            new_slurm_file = HarnessStudy.continuation_setup(
                new_chkpt_path, RUN_STUDY, last_epoch=epochIDX
            )
            os.system(f"sbatch {new_slurm_file}")
        elif os.path.exists("./NEXT_STUDY"):
            # Seed sweeps (make_seed_sweep.py): hand the lane to the next run.
            with open("./NEXT_STUDY") as f:
                next_dir, next_slurm = f.read().split()
            print(f"Training done; submitting next study in {next_dir}", flush=True)
            os.system(f"cd {next_dir} && sbatch {next_slurm}")

if __name__ == "__main__":
    print('running main')
    args = parser.parse_args()

    rank, world_size, local_rank, device = setup_distributed()

    main(args, rank, world_size, local_rank, device)

    cleanup_distributed()
