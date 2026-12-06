"""Functions for checkpointing models and optimizers in PyTorch.

The functions provided here offer checkpointing capabilities that have behavior specific
to the Yoke framework. They are designed to work seamlessly with the Yoke training and
evaluation processes, ensuring that model states can be saved and restored effectively.
"""

import os
import glob
import re
import shutil
import copy
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import h5py

from yoke.models.vit.swin.bomberman import (
    LodeRunner,
    LodeRunnerViT,
    ScalarTemporalConditionedLodeRunner_gri,
    ScalarTemporalConditionedLodeRunner_9band,
)


def backbone_tail_modules(model: torch.nn.Module) -> list:
    """Output-proximal decoder tail of the wrapped Swin U-Net backbone.

    These are the last parameter-bearing modules the backbone runs before its
    output feeds the wrapper's meanstdmax pool: the final PatchExpand, the final
    up_connect (SwinConnectDecoder), and ``backbone.linear4unpatch``. With the
    default ``block_structure=(1,1,3,1)`` the decoder's up_stage2 / up_stage3
    SwinEncoder loops are empty, so these three modules hold the trainable
    capacity closest to the loss. Single source of truth so the fresh-study
    optimizer build and the continuation loader unfreeze exactly the same params.

    Args:
        model (torch.nn.Module): A ScalarTemporalConditionedLodeRunner_9band whose
            ``.backbone`` is a LodeRunner (has ``.unet`` and ``.linear4unpatch``).

    Returns:
        list: The submodules constituting the tail, output-proximal last.
    """
    unet = model.backbone.unet
    return [
        unet.PatchExpand[-1],
        unet.up_connect[-1],
        model.backbone.linear4unpatch,
    ]


def backbone_decoder_modules(model: torch.nn.Module) -> list:
    """Full decoder + bottleneck of the wrapped Swin U-Net backbone.

    A superset of :func:`backbone_tail_modules`: every parameter-bearing module on
    the backbone's UP path plus the bottleneck -- ``bottleneck_stage4``, the three
    UP SwinEncoder stages (``up_stage1/2/3``), every skip-connection receptor
    (``up_connect``), every ``PatchExpand``, and ``backbone.linear4unpatch``. Under
    the default ``block_structure=(1,1,3,1)`` the ``up_stage2`` / ``up_stage3``
    loops are empty, so this reduces to bottleneck(1) + up_stage1(2) + up_connect(3)
    + PatchExpand(3) + linear4unpatch. The lists are iterated (not indexed ``[-1]``)
    so the selection is correct for any ``block_structure``.

    The ENCODER stays frozen -- ``parallel_embed``, ``var_embed_layer``,
    ``agg_vars``, ``pos_embed``, ``temporal_encoding``, ``dwn_stage1/2/3``,
    ``down_connect``, and ``PatchMerge`` are the shared feature extractor reused,
    unchanged, across downstream multiphysics applications. This is the "decoder"
    fine-tune scope: freeze the shared encoder, adapt the per-task decoder.

    Args:
        model (torch.nn.Module): A ScalarTemporalConditionedLodeRunner_9band whose
            ``.backbone`` is a LodeRunner (has ``.unet`` and ``.linear4unpatch``).

    Returns:
        list: The submodules constituting the bottleneck + decoder.
    """
    unet = model.backbone.unet
    return [
        *unet.bottleneck_stage4,
        *unet.up_stage1,
        *unet.up_stage2,
        *unet.up_stage3,
        *unet.up_connect,
        *unet.PatchExpand,
        model.backbone.linear4unpatch,
    ]


def backbone_full_modules(model: torch.nn.Module) -> list:
    """The ENTIRE parameter-bearing pretrained LodeRunner backbone.

    A superset of :func:`backbone_decoder_modules`: the whole bottleneck + decoder
    set PLUS the previously-frozen encoder -- the wrapper embedding stack
    (``parallel_embed``, ``var_embed_layer``, ``agg_vars``, ``pos_embed``,
    ``temporal_encoding``) and the U-Net DOWN path (``dwn_stage1/2/3``,
    ``down_connect``, ``PatchMerge``). Together with the decoder this covers every
    module that receives weights from ``study005_modelState_epoch0100.pth``;
    ``backbone.unpatch`` is a parameterless reshape, so with this scope the whole
    pretrained backbone is trainable. This is the "full" fine-tune scope: adapt the
    entire backbone end-to-end (still at the discriminative ``backbone_tail_lr_mult``
    LR), no longer treating the encoder as a frozen shared feature extractor.

    Args:
        model (torch.nn.Module): A ScalarTemporalConditionedLodeRunner_9band whose
            ``.backbone`` is a LodeRunner (has ``.unet`` and ``.linear4unpatch``).

    Returns:
        list: Every parameter-bearing backbone submodule, encoder + decoder.
    """
    backbone = model.backbone
    unet = backbone.unet
    encoder_mods = [
        backbone.parallel_embed,
        backbone.var_embed_layer,
        backbone.agg_vars,
        backbone.pos_embed,
        backbone.temporal_encoding,
        *unet.dwn_stage1,
        *unet.dwn_stage2,
        *unet.dwn_stage3,
        *unet.down_connect,
        *unet.PatchMerge,
    ]
    return encoder_mods + backbone_decoder_modules(model)


# Number of output-proximal transformer blocks the ViT "decoder" scope unfreezes.
# The plain ViT is isotropic (no encoder/decoder split), so "decoder" is defined
# as the last few blocks; 2 of 6 mirrors the Swin decoder's share of the depth.
VIT_DECODER_BLOCKS = 2


def vit_backbone_scope_modules(model: torch.nn.Module, scope: str) -> list:
    """Fine-tune module set for a wrapped :class:`LodeRunnerViT` backbone.

    The ViT counterpart of the Swin ``backbone_{tail,decoder,full}_modules``:
      - ``"tail"``: ``linear4unpatch`` only.
      - ``"decoder"``: the last ``VIT_DECODER_BLOCKS`` transformer blocks +
        ``linear4unpatch``.
      - ``"full"``: every parameter-bearing module -- the embedding stack
        (``parallel_embed``, ``var_embed_layer``, ``agg_vars``,
        ``temporal_encoding``, ``temporal_fusion`` when 2-frame), all transformer
        blocks, and ``linear4unpatch``. ``backbone.norm_out`` is non-affine and the
        RoPE holds only buffers, so this covers the whole pretrained backbone.

    On the event-token path (``model.event_tokens``, Study 203) only the
    transformer blocks run (the image embed stack and ``linear4unpatch`` are
    unused), so ``"decoder"`` is the last ``VIT_DECODER_BLOCKS`` blocks, ``"full"``
    is all blocks, and ``"tail"`` is rejected (it has nothing that runs).

    Args:
        model (torch.nn.Module): A ScalarTemporalConditionedLodeRunner_9band whose
            ``.backbone`` is a LodeRunnerViT.
        scope (str): ``"tail"``, ``"decoder"``, or ``"full"``.

    Returns:
        list: The submodules constituting the scope.
    """
    vit = model.backbone
    blocks = list(vit.backbone.transformer_blocks)
    if getattr(model, "event_tokens", False):
        if scope == "decoder":
            return blocks[-VIT_DECODER_BLOCKS:]
        if scope == "full":
            return blocks
        raise ValueError(
            "With event_tokens=True, backbone_finetune_scope must be 'decoder' "
            f"or 'full' (linear4unpatch does not run), got {scope!r}."
        )
    if scope == "tail":
        return [vit.linear4unpatch]
    if scope == "decoder":
        return [*blocks[-VIT_DECODER_BLOCKS:], vit.linear4unpatch]
    if scope == "full":
        embed_mods = [
            vit.parallel_embed,
            vit.var_embed_layer,
            vit.agg_vars,
            vit.temporal_encoding,
        ]
        if vit.temporal_fusion is not None:
            embed_mods.append(vit.temporal_fusion)
        return [*embed_mods, *blocks, vit.linear4unpatch]
    raise ValueError(
        "backbone_finetune_scope must be 'tail', 'decoder', or 'full', "
        f"got {scope!r}."
    )


def build_finetune_optimizer(
    model: torch.nn.Module,
    optimizer_kwargs: dict,
    backbone_tail_lr_mult: float = 0.0,
    backbone_finetune_scope: str = "tail",
    verbose: bool = False,
) -> tuple:
    """Freeze the backbone, set trainable params, and build the AdamW optimizer.

    Always trains ``conditioner`` + ``output_head`` (or the color-anchored head,
    plus ``redshift_pivot_weight`` when ``redshift_pivot_direct``). When
    ``backbone_tail_lr_mult > 0`` it additionally unfreezes a subset of the
    pretrained backbone -- selected by ``backbone_finetune_scope`` -- and puts it in
    a SECOND optimizer param group at ``base_lr * backbone_tail_lr_mult``
    (discriminative fine-tuning). When ``0`` (default) the whole backbone stays
    frozen and a single-group optimizer is built, byte-identical to the legacy
    frozen regime.

    ``backbone_finetune_scope`` selects which modules the second group unfreezes:
      - ``"tail"`` (default): the thin output-proximal tail
        (:func:`backbone_tail_modules`) -- study 082's set, kept as the default so
        that study stays reproducible.
      - ``"decoder"``: the whole bottleneck + decoder
        (:func:`backbone_decoder_modules`), leaving the encoder frozen as a shared
        feature extractor -- study 084.
      - ``"full"``: the ENTIRE pretrained backbone, encoder + decoder
        (:func:`backbone_full_modules`) -- study 107.

    The per-group LR ratio is returned separately as ``lr_mults`` because
    ``CosineWithWarmupScheduler`` overwrites each group's ``lr`` every step with
    one scheduled value; the scheduler must be given these mults to preserve the
    ratio (per-group ``lr`` set on the optimizer alone would be ignored).

    Args:
        model (torch.nn.Module): The wrapper model (pre-DDP).
        optimizer_kwargs (dict): AdamW kwargs; ``optimizer_kwargs["lr"]`` is the
            head (base) learning rate.
        backbone_tail_lr_mult (float): Fraction of the head LR for the unfrozen
            backbone modules. 0 keeps the backbone frozen (no second group).
        backbone_finetune_scope (str): Which backbone modules the second group
            unfreezes when ``backbone_tail_lr_mult > 0`` -- ``"tail"`` (default,
            study 082), ``"decoder"`` (study 084), or ``"full"`` (study 107,
            entire encoder + decoder). Ignored when the mult is 0.
        verbose (bool): If True, print trainable-parameter counts (rank-0 only).

    Returns:
        tuple: ``(optimizer, lr_mults)`` where ``lr_mults`` is a list with one
        entry per optimizer param group (``[1.0]`` frozen, ``[1.0, mult]`` when
        the tail is unfrozen), to be passed to the LR scheduler.
    """
    for p in model.backbone.parameters():
        p.requires_grad = False

    # The trainable "head" set depends on the wrapper's forward path. The spatial-
    # render model (Study 086) drops the conditioner/output_head for a single
    # read_head; the color-anchored model (Study 116) replaces output_head with a
    # shared pivot + low-rank color code (ref_head/sed_head + W_band/b_band
    # Parameters); the legacy model trains conditioner + output_head. Selecting the
    # modules that actually run keeps DDP's find_unused_parameters=False valid.
    if getattr(model, "spatial_render", False):
        trainable_mods = [model.read_head]
    else:
        # Study 218: the no-summary event-token model builds no conditioner.
        trainable_mods = (
            [] if getattr(model, "event_token_no_summary", False)
            else [model.conditioner]
        )
        if getattr(model, "color_anchored_head", False):
            trainable_mods += [model.ref_head, model.sed_head]
        else:
            trainable_mods.append(model.output_head)
    # Study 203: the token embed / band queries / readout around the ViT blocks.
    if getattr(model, "event_tokens", False):
        trainable_mods.append(model.event_token_io)

    head_params = []
    for mod in trainable_mods:
        for p in mod.parameters():
            p.requires_grad = True
            head_params.append(p)

    # The color-anchored head's band-response is raw Parameters (W_band, b_band),
    # not a submodule, so add them explicitly to the trainable head group.
    if getattr(model, "color_anchored_head", False):
        for p in (model.W_band, model.b_band):
            p.requires_grad = True
            head_params.append(p)

    # Study 125's pivot-direct redshift scalar w_z is also a raw Parameter. Before
    # study 215 it was missing here, so it never trained: w_z stayed at its init 0
    # and every pivot-direct run since 125 had an exactly-zero redshift term.
    if getattr(model, "redshift_pivot_direct", False):
        model.redshift_pivot_weight.requires_grad = True
        head_params.append(model.redshift_pivot_weight)

    if backbone_tail_lr_mult and backbone_tail_lr_mult > 0.0:
        # The backbone must actually run for its tail to receive gradients. Under
        # bypass the forward skips the backbone entirely, so unfreezing the tail
        # would leave its params unused -- silently wasted, and a hard DDP error
        # (find_unused_parameters=False). Fail loudly instead.
        if getattr(model, "bypass_backbone", False):
            raise ValueError(
                "backbone_tail_lr_mult > 0 requires bypass_backbone=False; the "
                "bypass path never runs the backbone, so unfreezing its tail has "
                "no effect and breaks DDP (unused parameters)."
            )
        if isinstance(model.backbone, LodeRunnerViT):
            finetune_mods = vit_backbone_scope_modules(model, backbone_finetune_scope)
        elif backbone_finetune_scope == "tail":
            finetune_mods = backbone_tail_modules(model)
        elif backbone_finetune_scope == "decoder":
            finetune_mods = backbone_decoder_modules(model)
        elif backbone_finetune_scope == "full":
            finetune_mods = backbone_full_modules(model)
        else:
            raise ValueError(
                "backbone_finetune_scope must be 'tail', 'decoder', or 'full', "
                f"got {backbone_finetune_scope!r}."
            )
        tail_params = []
        for mod in finetune_mods:
            for p in mod.parameters():
                p.requires_grad = True
                tail_params.append(p)

        base_lr = optimizer_kwargs["lr"]
        param_groups = [
            {"params": head_params},
            {"params": tail_params, "lr": base_lr * backbone_tail_lr_mult},
        ]
        lr_mults = [1.0, backbone_tail_lr_mult]
        optimizer = torch.optim.AdamW(param_groups, **optimizer_kwargs)

        if verbose:
            n_head = sum(p.numel() for p in head_params)
            n_tail = sum(p.numel() for p in tail_params)
            print(
                f"[finetune] head params: {n_head:,}; unfrozen backbone "
                f"({backbone_finetune_scope}) params: {n_tail:,} "
                f"(LR mult {backbone_tail_lr_mult})"
            )
    else:
        optimizer = torch.optim.AdamW(head_params, **optimizer_kwargs)
        lr_mults = [1.0]

        if verbose:
            n_head = sum(p.numel() for p in head_params)
            print(f"[finetune] head params: {n_head:,}; backbone frozen")

    return optimizer, lr_mults


def _epoch_median_val_losses(
    val_rcrd_glob: str,
) -> dict:
    """Median validation loss per epoch, read from the per-epoch record CSVs.

    Each epoch's validation record is a CSV of ``epoch, batch, loss`` rows (see
    the ``train_DDP_scalar_temporal_loderunner_epoch_9band*`` writers). This globs
    every matching file, reads the loss column, and reduces to the MEDIAN per
    epoch -- the same statistic the loss-curve plot shows, and robust to the heavy
    per-batch tail that would make the mean noisy. Files that are empty or
    unreadable are skipped (a half-written CSV from a crashed epoch does not
    poison the ranking).

    Args:
        val_rcrd_glob (str): Glob matching the validation record CSVs, e.g.
            ``./validation_study083_epoch*.csv``.

    Returns:
        dict: ``{epoch_int: median_loss_float}`` for every epoch with a readable,
        non-empty record. Empty dict if nothing matches.
    """
    out = {}
    for path in glob.glob(val_rcrd_glob):
        # Skip empty files up front: np.loadtxt emits a UserWarning on a
        # zero-byte record (e.g. an epoch skipped by train_per_val, or a crashed
        # half-written file), which would otherwise spam the training log.
        try:
            if os.path.getsize(path) == 0:
                continue
        except OSError:
            continue
        try:
            arr = np.loadtxt(path, delimiter=",", ndmin=2)
        except (ValueError, OSError):
            continue
        if arr.size == 0:
            continue
        # Columns: epoch, batch, loss. A single epoch per file, but derive the
        # epoch from the data (not the filename) so it is authoritative.
        epochs = arr[:, 0].astype(int)
        losses = arr[:, 2]
        for ep in np.unique(epochs):
            out[int(ep)] = float(np.median(losses[epochs == ep]))
    return out


def update_best_checkpoint(
    studyIDX: int,
    val_rcrd_glob: str,
    ckpt_dir: str = "./",
) -> tuple:
    """Copy the lowest-median-val-loss epoch's checkpoint to a stable ``_best`` file.

    Designed for the ``cycle_epochs=1`` restart pattern where every epoch runs as a
    fresh process: this is STATELESS. It rebuilds the full per-epoch val-loss
    history from the record CSVs on disk each call, so no "best-so-far" value needs
    to survive the process restart. Call it on rank 0 after each epoch's checkpoint
    has been written.

    The per-epoch ``study{IDX}_modelState_epoch{NNNN}.pth`` files are left
    untouched (the continuation chain still resumes from the latest one); this only
    maintains a COPY at ``study{IDX}_modelState_best.pth`` pointing at the best
    epoch seen so far. Selection is by validation loss (the trained objective),
    which is a proxy for the late-time RMSE the studies are ranked on -- use it to
    pick a small candidate set for the dense eval, not as the final word.

    Args:
        studyIDX (int): Study index, for the checkpoint / record filename pattern.
        val_rcrd_glob (str): Glob for the validation record CSVs (e.g.
            ``./validation_study083_epoch*.csv``).
        ckpt_dir (str): Directory holding the per-epoch checkpoints.

    Returns:
        tuple: ``(best_epoch, best_loss, best_path)`` on success, or
        ``(None, None, None)`` if no val records or no matching checkpoint exist
        yet (e.g. before the first validation epoch).
    """
    med = _epoch_median_val_losses(val_rcrd_glob)
    if not med:
        return None, None, None

    # Only consider epochs whose checkpoint actually exists on disk.
    best_epoch, best_loss, best_src = None, None, None
    for ep in sorted(med):
        src = os.path.join(
            ckpt_dir, f"study{studyIDX:03d}_modelState_epoch{ep:04d}.pth"
        )
        if not os.path.exists(src):
            continue
        if best_loss is None or med[ep] < best_loss:
            best_epoch, best_loss, best_src = ep, med[ep], src

    if best_src is None:
        return None, None, None

    best_dst = os.path.join(ckpt_dir, f"study{studyIDX:03d}_modelState_best.pth")
    # Which epoch _best holds, so an unchanged best is not re-copied every epoch
    # (a full-scope ViT checkpoint is ~4.7 GB).
    marker = best_dst + ".epoch"
    try:
        with open(marker) as f:
            held_epoch = int(f.read().strip())
    except (OSError, ValueError):
        held_epoch = None
    if held_epoch == best_epoch and os.path.exists(best_dst):
        return best_epoch, best_loss, best_dst

    # Copy (not symlink/rename) so the per-epoch file stays intact for the
    # continuation chain and _best is self-contained. Atomic-ish: write to a temp
    # name then replace, so a crash mid-copy never leaves a truncated _best.
    tmp_dst = best_dst + ".tmp"
    shutil.copyfile(best_src, tmp_dst)
    os.replace(tmp_dst, best_dst)
    with open(marker, "w") as f:
        f.write(f"{best_epoch}\n")
    return best_epoch, best_loss, best_dst


# Checkpoint entries only a training restart reads; the evals and inference
# load the raw model weights plus the config keys.
TRAINING_ONLY_CHECKPOINT_KEYS = ("optimizer_state_dict", "ema_state_dict")


def _load_checkpoint_lazily(path: str) -> dict:
    """Load a checkpoint memory-mapped (tensors read on demand), else fully."""
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except RuntimeError:
        # Legacy (non-zip) files cannot be memory-mapped.
        return torch.load(path, map_location="cpu", weights_only=False)


def prune_epoch_checkpoints(
    studyIDX: int,
    epoch: int,
    keep_last: int = 2,
    keep_every: int = 10,
    protect: tuple = (),
    ckpt_dir: str = "./",
    dry_run: bool = False,
) -> tuple:
    """Thin out the per-epoch checkpoints of a study.

    Every epoch writes a full ``study{IDX}_modelState_epoch{NNNN}.pth`` (model,
    optimizer and EMA state). Of the files older than the last ``keep_last``
    epochs (``epoch - keep_last`` and below), this deletes every epoch that is
    not a multiple of ``keep_every`` and is not in ``protect``, and strips the
    kept ones of their training-only state (``TRAINING_ONLY_CHECKPOINT_KEYS``),
    so they still load in the evals but cannot resume training. The last
    ``keep_last`` epochs stay whole: the continuation chain resumes from the
    latest, and the one before it covers a crash mid-save. Pass the best val
    epoch in ``protect`` so :func:`update_best_checkpoint` always finds it.

    Args:
        studyIDX (int): Study index, for the checkpoint filename pattern.
        epoch (int): Latest completed epoch.
        keep_last (int): Number of most recent epochs left untouched.
        keep_every (int): Epochs that are multiples of this are kept (slimmed).
        protect (tuple): Further epochs to keep (slimmed).
        ckpt_dir (str): Directory holding the per-epoch checkpoints.
        dry_run (bool): Only report what would change.

    Returns:
        tuple: ``(deleted, slimmed)`` lists of checkpoint paths.
    """
    pattern = re.compile(rf"study{studyIDX:03d}_modelState_epoch(\d+)\.pth")
    deleted, slimmed = [], []
    for name in sorted(os.listdir(ckpt_dir)):
        match = pattern.fullmatch(name)
        if match is None:
            continue
        ep = int(match.group(1))
        if ep > epoch - keep_last:
            continue
        path = os.path.join(ckpt_dir, name)
        if ep % keep_every and ep not in protect:
            if not dry_run:
                os.remove(path)
            deleted.append(path)
            continue
        ckpt = _load_checkpoint_lazily(path)
        if not any(ckpt.get(k) is not None for k in TRAINING_ONLY_CHECKPOINT_KEYS):
            continue
        if not dry_run:
            for key in TRAINING_ONLY_CHECKPOINT_KEYS:
                ckpt.pop(key, None)
            tmp_path = path + ".tmp"
            torch.save(ckpt, tmp_path)
            del ckpt
            os.replace(tmp_path, path)
        slimmed.append(path)
    return deleted, slimmed


def save_model_and_optimizer_hdf5(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    filepath: str,
    compiled: bool = False,
) -> None:
    """Saves the state of a model and optimizer in portable hdf5 format.

    Model and optimizer should be moved to the CPU prior to using this function.

    .. deprecated::
        HDF5 checkpoint writing is deprecated and targeted for **hard removal in
        December 2026**. Use :func:`save_model_and_optimizer` (the ``.pth`` path),
        which is the single supported checkpoint format for all new runs. This
        function is retained only to avoid breaking legacy code until the removal
        date.

    Args:
        model (torch.nn.Module): Pytorch model to save
        optimizer (torch.optim.Optimizer): Pytorch optimizer to save
        epoch (int): Epoch associated with training
        filepath (str): Where to save
        compiled (bool): Flag to extract original model if model being saved
                         was compiled.

    """
    warnings.warn(
        "save_model_and_optimizer_hdf5 is deprecated and will be removed in "
        "December 2026. Use save_model_and_optimizer (the .pth checkpoint path) "
        "instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    # If model is wrapped in DataParallel, access the underlying module
    if isinstance(model, torch.nn.DataParallel):
        model = model.module

    # If the model is a `torch.compiled` version the original model must be
    # extracted first.
    if compiled:
        model = model._orig_mod

    with h5py.File(filepath, "w") as h5f:
        # Save epoch number
        h5f.attrs["epoch"] = epoch

        # Save model parameters and buffers
        for name, param in model.named_parameters():
            data = param.detach().cpu().numpy()
            if data.ndim == 0:  # It's a scalar!
                h5f.attrs["model/parameters/" + name] = data
            else:
                h5f.create_dataset("model/parameters/" + name, data=data)

        for name, buffer in model.named_buffers():
            data = buffer.cpu().numpy()
            if data.ndim == 0:  # It's a scalar!
                h5f.attrs["model/buffers/" + name] = data
            else:
                h5f.create_dataset("model/buffers/" + name, data=data)

        # Save optimizer state
        optimizer_state = optimizer.state_dict()
        for idx, group in enumerate(optimizer_state["param_groups"]):
            group_name = f"optimizer/group{idx}"
            for k, v in group.items():
                # print('group_name:', group_name, k)
                if isinstance(v, (int, float)):
                    h5f.attrs[group_name + "/" + k] = v
                elif isinstance(v, list):
                    h5f.create_dataset(group_name + "/" + k, data=v)

        # Save state values, like momentums
        for idx, state in enumerate(optimizer_state["state"].items()):
            state_name = f"optimizer/state{idx}"
            for k, v in state[1].items():
                # print('state_name:', state_name, k)
                if isinstance(v, torch.Tensor):
                    h5f.create_dataset(
                        state_name + "/" + k, data=v.detach().cpu().numpy()
                    )


def load_model_and_optimizer_hdf5(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, filepath: str
) -> int:
    """Loads state of model and optimizer stored in an hdf5 format.

    .. deprecated::
        HDF5 checkpoint loading is deprecated and targeted for **hard removal in
        December 2026**. It is retained as a **read-only compatibility shim** so
        that previously produced ``.hdf5`` checkpoints (and the evaluation
        scripts that read them) keep working until that removal date. New runs
        write ``.pth`` checkpoints via :func:`save_model_and_optimizer`; load
        them with :func:`load_model_and_optimizer`.

    Args:
        model (torch.nn.Module): Pytorch model to load state into.
        optimizer (torch.optim.Optimizer): Pytorch optimizer to load state into.
        filepath (str): Path to the hdf5 checkpoint file.

    Returns:
        epoch (int): Epoch associated with training

    """
    warnings.warn(
        "load_model_and_optimizer_hdf5 is deprecated and will be removed in "
        "December 2026. It is retained only as a read-only shim for existing "
        ".hdf5 checkpoints; use load_model_and_optimizer (the .pth path) for "
        "new runs.",
        DeprecationWarning,
        stacklevel=2,
    )

    # If model is wrapped in DataParallel, access the underlying module
    if isinstance(model, torch.nn.DataParallel):
        model = model.module

    with h5py.File(filepath, "r") as h5f:
        # Get epoch number
        epoch = h5f.attrs["epoch"]

        # Load model parameters and buffers
        for name in h5f.get("model/parameters", []):  # Get the group
            if isinstance(h5f["model/parameters/" + name], h5py.Dataset):
                data = torch.from_numpy(h5f["model/parameters/" + name][:])
            else:
                data = torch.tensor(h5f.attrs["model/parameters/" + name])

            name_list = name.split(".")
            param_name = name_list.pop()
            submod_name = ".".join(name_list)

            model.get_submodule(submod_name)._parameters[param_name].data.copy_(data)

        # Load scalar (0-dim) parameters stored as HDF5 attributes. These are not
        # members of the "model/parameters" group, so the loop above never sees them.
        param_attr_prefix = "model/parameters/"
        for attr_name in h5f.attrs:
            if attr_name.startswith(param_attr_prefix):
                name = attr_name[len(param_attr_prefix) :]
                data = torch.tensor(h5f.attrs[attr_name])

                name_list = name.split(".")
                param_name = name_list.pop()
                submod_name = ".".join(name_list)

                submodule = model.get_submodule(submod_name)
                submodule._parameters[param_name].data.copy_(data)

        for name in h5f.get("model/buffers", []):
            if isinstance(h5f["model/buffers/" + name], h5py.Dataset):
                buffer = torch.from_numpy(h5f["model/buffers/" + name][:])
            else:
                buffer = torch.tensor(h5f.attrs["model/buffers/" + name])

            name_list = name.split(".")
            param_name = name_list.pop()
            submod_name = ".".join(name_list)
            model.get_submodule(submod_name)._buffers[param_name].data.copy_(buffer)

        # Load scalar (0-dim) buffers stored as HDF5 attributes (see note above).
        buffer_attr_prefix = "model/buffers/"
        for attr_name in h5f.attrs:
            if attr_name.startswith(buffer_attr_prefix):
                name = attr_name[len(buffer_attr_prefix) :]
                buffer = torch.tensor(h5f.attrs[attr_name])

                name_list = name.split(".")
                param_name = name_list.pop()
                submod_name = ".".join(name_list)
                submodule = model.get_submodule(submod_name)
                submodule._buffers[param_name].data.copy_(buffer)

        # Rebuild optimizer state (need to call this before loading state)
        optimizer_state = optimizer.state_dict()

        # Load optimizer parameter groups
        for k in h5f.attrs:
            if "optimizer/group" in k:
                # print('k-string:', k)
                idx, param = k.split("/")[1:]
                optimizer_state["param_groups"][int(idx.lstrip("group"))][param] = (
                    h5f.attrs[k]
                )

        # Load state values, like momentums. Optimizer state tensors are stored
        # under nested paths like "optimizer/state{idx}/{k}", so we must descend
        # into the "optimizer" group rather than iterating only top-level names.
        # A freshly-constructed optimizer has an empty "state" dict, so we build
        # the entries directly keyed by the saved parameter index (state{idx}).
        optimizer_group = h5f.get("optimizer")
        if optimizer_group is not None:
            for name, group in optimizer_group.items():
                if name.startswith("state"):
                    state_idx = int(name.split("state")[1])
                    optimizer_state["state"].setdefault(state_idx, {})
                    for k in group:
                        # Use [()] so 0-dim (scalar) datasets read correctly;
                        # a slice like [:] raises on scalar dataspaces. Wrap with
                        # np.asarray so scalar reads (numpy scalars) become 0-dim
                        # arrays that torch.from_numpy can consume.
                        optimizer_state["state"][state_idx][k] = torch.from_numpy(
                            np.asarray(group[k][()])
                        )

        # Load optimizer state
        optimizer.load_state_dict(optimizer_state)

    return epoch


def save_model_and_optimizer(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    filepath: str,
    model_class: type,
    model_args: dict,
    extra_state: dict = None,
) -> None:
    """Class-aware torch checkpointing.

    Saves model & optimizer state along with model-class information using torch.save.
    Works for both DDP and non-DDP training. Model's saved in this way should not be
    considered *deployable*. For deployment the model should be converted to ONNX format.

    - Stores the model's class name and initialization args.
    - Works for both DDP and non-DDP training.
    - If model is wrapped in DDP (`model.module` exists), saves
      `model.module.state_dict()`.
    - If model is NOT using DDP, saves `model.state_dict()`.
    - Copies model and optimizer state to CPU (without mutating the live,
      in-training model/optimizer) to avoid CUDA-specific issues.
    - Saves only on rank 0 when using DDP to prevent redundant writes.
    - If using DDP, synchronizes all processes after saving to ensure consistency.

    Args:
        model (torch.nn.Module): Torch nn.Module instance or DDP version thereof.
        optimizer (torch.optim): Torch optimizer instance
        epoch (int): Epoch index being checkpointed.
        filepath (str): Checkpoint filename.
        model_class (torch.nn.Module class): Class of model being checkpointed.
        model_args (dict): Dictionary of model parameters.
        extra_state (dict): Optional dictionary of additional metadata to store
            in the checkpoint (e.g. ``{"global_step": ...}``). Keys must not
            collide with the reserved checkpoint keys (``epoch``,
            ``model_class``, ``model_args``, ``model_state_dict``,
            ``optimizer_state_dict``). Defaults to ``None``.
    """
    is_ddp = isinstance(model, nn.parallel.DistributedDataParallel)

    # Get rank if in DDP, else assume single process
    if dist.is_initialized():
        save_rank = dist.get_rank()
    else:
        save_rank = 0

    # Save only on rank 0 in DDP or always in single-GPU mode
    if save_rank == 0:
        # Unwrap DDP if necessary, then deep-copy to CPU. Deep-copying avoids
        # the destructive side effect of moving the *live* training model to
        # CPU (an in-place `.to("cpu")` would strand the model, its optimizer,
        # and any EMA shadow built from it on the wrong device mid-training).
        source_model = model.module if is_ddp else model
        model_cpu = copy.deepcopy(source_model).to("cpu")

        # Deep-copy optimizer state so the live optimizer is not mutated, then
        # move any tensors to CPU.
        optimizer_cpu = copy.deepcopy(optimizer.state_dict())
        for state in optimizer_cpu["state"].values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu")

        checkpoint = {
            "epoch": epoch,
            "model_class": model_class.__name__,  # Store model class as a string
            "model_args": model_args,  # Store model init arguments
            "model_state_dict": model_cpu.state_dict(),
            "optimizer_state_dict": optimizer_cpu,
        }

        # Merge in any caller-supplied metadata (e.g. global_step for EMA).
        if extra_state is not None:
            reserved = set(checkpoint.keys())
            overlap = reserved.intersection(extra_state.keys())
            if overlap:
                raise ValueError(
                    f"extra_state keys collide with reserved checkpoint keys: "
                    f"{sorted(overlap)}"
                )
            checkpoint.update(extra_state)

        torch.save(checkpoint, filepath)
        print(f"[Rank {save_rank}] Saved checkpoint at epoch {epoch} -> {filepath}")

    # Ensure all processes synchronize before moving on (only if using DDP)
    if dist.is_initialized():
        dist.barrier()


def load_model_and_optimizer(
    filepath: str,
    optimizer_class: type,
    optimizer_kwargs: dict,
    available_models: dict,
    device: str = "cuda",
    return_checkpoint: bool = False,
) -> tuple[torch.nn.Module, torch.optim.Optimizer, int]:
    """Dynamically load model & optimizer state from checkpoint.

    NOTE: This function only works while loading checkpoints created by
    `save_model_and_optimizer`

    - Working for both DDP and non-DDP training.
    - Loads the checkpoint only on rank 0 when in DDP.
    - If using DDP, broadcasts the checkpoint to all other ranks.
    - Handles models both inside and outside of `DistributedDataParallel`.

    Args:
        filepath (str): Checkpoint filename.
        optimizer_class (type): Torch optimizer class
        optimizer_kwargs (dict): Dictionary of optimizer parameters.
        available_models (dict): Dictionary mapping class names to class references.
        device (torch.device): String or device specifier.
        return_checkpoint (bool): If ``True``, additionally return the full
            checkpoint dictionary as a fourth element so callers can read any
            extra metadata stored via ``save_model_and_optimizer``'s
            ``extra_state`` (e.g. ``global_step``). Defaults to ``False`` to
            preserve the original 3-tuple return signature.

    Returns:
        tuple: ``(model, optimizer, epoch)`` by default, or
        ``(model, optimizer, epoch, checkpoint)`` when
        ``return_checkpoint=True``.

    """
    # Get rank if in DDP, else assume single process
    if dist.is_initialized():
        load_rank = dist.get_rank()
    else:
        load_rank = 0

    checkpoint = None

    if load_rank == 0:
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        epochIDX = checkpoint["epoch"]
        print(f"[Rank {load_rank}] Loaded checkpoint from epoch {epochIDX}")

    # If in DDP, broadcast checkpoint to all ranks
    if dist.is_initialized():
        checkpoint_list = [checkpoint]
        dist.broadcast_object_list(checkpoint_list, src=0)
        checkpoint = checkpoint_list[0]  # Unpack checkpoint on all ranks

    # Retrieve model class and arguments
    model_class_name = checkpoint["model_class"]
    model_args = checkpoint["model_args"]

    # Ensure model class exists
    if model_class_name not in available_models:
        raise ValueError(
            f"Unknown model class: {model_class_name}. Add it to `available_models`."
        )

    # Dynamically create the model
    model = available_models[model_class_name](**model_args)

    # Load state
    model.load_state_dict(checkpoint["model_state_dict"])

    # Move model to GPU if necessary
    model.to(device)

    # Initialize optimizer and move to device
    optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Move optimizer state to GPU if necessary
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)

    # Synchronize all processes in DDP
    if dist.is_initialized():
        dist.barrier()

    if return_checkpoint:
        return model, optimizer, checkpoint["epoch"], checkpoint

    return model, optimizer, checkpoint["epoch"]


def load_direct_loderunner_checkpoint(
    checkpoint_path: str,
    model_args: dict,
    optimizer_kwargs: dict,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.optim.Optimizer, int]:
    """Load a ScalarTemporalConditionedLodeRunner_gri model from a checkpoint.

    Handles two checkpoint types:
      - An old plain LodeRunner checkpoint, whose weights are loaded into the
        wrapper's backbone (conditioner/output-head are freshly initialized and
        this is not treated as a true continuation).
      - A ScalarTemporalConditionedLodeRunner_gri wrapper checkpoint, which is
        loaded in full and treated as a continuation.

    The backbone is frozen and only the conditioner and output-head parameters
    are trainable.

    Args:
        checkpoint_path (str): Path to the checkpoint file.
        model_args (dict): Fallback LodeRunner init args if the checkpoint has
            none stored.
        optimizer_kwargs (dict): Kwargs for the AdamW optimizer.
        device (torch.device): Device to load the model/optimizer onto.

    Returns:
        model (torch.nn.Module): The wrapper model.
        optimizer (torch.optim.Optimizer): Optimizer over trainable parameters.
        starting_epoch (int): Epoch to continue training from.
    """
    checkpoint_data = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    saved_model_args = checkpoint_data.get("model_args", model_args)
    context_len = checkpoint_data.get("context_len", 5)

    backbone = LodeRunner(**saved_model_args).to(device)

    model = ScalarTemporalConditionedLodeRunner_gri(
        backbone=backbone,
        context_len=context_len,
        n_input_channels=checkpoint_data.get("n_input_channels", 3),
        n_output_channels=checkpoint_data.get("n_output_channels", 3),
        image_size=saved_model_args["image_size"],
        backbone_channels=checkpoint_data.get("backbone_channels", 8),
        hidden=checkpoint_data.get("hidden", 64),
    ).to(device)

    state_dict = checkpoint_data["model_state_dict"]

    # Remove DDP prefix if present
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
        }

    # Detect checkpoint type
    is_wrapper_checkpoint = any(
        k.startswith("backbone.") for k in state_dict.keys()
    )

    # -------------------------------------------------
    # OLD plain LodeRunner checkpoint
    # -------------------------------------------------
    if not is_wrapper_checkpoint:
        missing_keys, unexpected_keys = model.backbone.load_state_dict(
            state_dict,
            strict=False,
        )

        print("Loaded old LodeRunner checkpoint into model.backbone")
        print("Missing backbone keys:", missing_keys)
        print("Unexpected backbone keys:", unexpected_keys)

        # This is NOT a true continuation.
        # Conditioner is newly initialized.
        starting_epoch = 0

    # -------------------------------------------------
    # NEW ScalarTemporalConditionedLodeRunner checkpoint
    # -------------------------------------------------
    else:
        model.load_state_dict(state_dict, strict=True)

        print("Loaded ScalarTemporalConditionedLodeRunner checkpoint")

        starting_epoch = checkpoint_data.get("epoch", 0)

    noise_scale = checkpoint_data.get("noise_scale", 0.0)
    model.backbone.noise_scale = noise_scale

    # Freeze pretrained backbone
    for p in model.backbone.parameters():
        p.requires_grad = False

    # Train conditioner
    for p in model.conditioner.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(
        list(model.conditioner.parameters())
        + list(model.output_head.parameters()),
        **optimizer_kwargs,
    )

    # Only restore optimizer for TRUE continuation checkpoints
    if (
        is_wrapper_checkpoint
        and "optimizer_state_dict" in checkpoint_data
    ):
        optimizer.load_state_dict(
            checkpoint_data["optimizer_state_dict"]
        )

        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)

    return model, optimizer, starting_epoch


def load_direct_loderunner_checkpoint_9band(
    checkpoint_path: str,
    model_args: dict,
    optimizer_kwargs: dict,
    device: torch.device,
    backbone_tail_lr_mult: float = 0.0,
    backbone_finetune_scope: str = "tail",
) -> tuple:
    """Load a ScalarTemporalConditionedLodeRunner_9band model from a checkpoint.

    The 9-band analogue of ``load_direct_loderunner_checkpoint``. Handles two
    checkpoint types:
      - An old plain LodeRunner checkpoint, whose weights are loaded into the
        wrapper's backbone (conditioner/output-head are freshly initialized and
        this is not treated as a true continuation).
      - A ScalarTemporalConditionedLodeRunner_9band wrapper checkpoint, which is
        loaded in full and treated as a continuation.

    The backbone is frozen and only the conditioner and output-head parameters
    are trainable, UNLESS ``backbone_tail_lr_mult > 0``, in which case the decoder
    tail is also unfrozen at a reduced LR (see :func:`build_finetune_optimizer`).
    This MUST match the value used to create the checkpoint, or the rebuilt
    optimizer's param-group structure will not match the saved optimizer state.

    Args:
        checkpoint_path (str): Path to the checkpoint file.
        model_args (dict): Fallback LodeRunner init args if the checkpoint has
            none stored.
        optimizer_kwargs (dict): Kwargs for the AdamW optimizer.
        device (torch.device): Device to load the model/optimizer onto.
        backbone_tail_lr_mult (float): Fraction of the head LR for the unfrozen
            backbone modules. 0 (default) keeps the backbone fully frozen -- the
            legacy behavior.
        backbone_finetune_scope (str): Which backbone modules to unfreeze when
            ``backbone_tail_lr_mult > 0`` -- ``"tail"`` (default) or ``"decoder"``.
            MUST match the value used to create the checkpoint, or the rebuilt
            optimizer's param-group structure will not match the saved state.

    Returns:
        model (torch.nn.Module): The wrapper model.
        optimizer (torch.optim.Optimizer): Optimizer over trainable parameters.
        starting_epoch (int): Epoch to continue training from.
        lr_mults (list): Per-param-group LR multipliers for the LR scheduler.
    """
    checkpoint_data = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    saved_model_args = checkpoint_data.get("model_args", model_args)
    context_len = checkpoint_data.get("context_len", 5)

    # Time-window context mode: the model's first layer is sized by the padded
    # width (max_context_len) and each event carries an extra validity flag.
    # Falls through to None for legacy fixed-count checkpoints, preserving the
    # original sizing.
    context_window_days = checkpoint_data.get("context_window_days", None)
    if context_window_days is not None:
        # In window mode the padded context width drives input_dim.
        context_len = checkpoint_data.get("max_context_len", context_len)

    # "LodeRunner" (Swin U-Net) for every pre-145 checkpoint; "LodeRunnerViT"
    # (plain ViT + RoPE, Study 145+) rebuilds the ViT backbone from model_args.
    backbone_class = checkpoint_data.get("backbone_class", "LodeRunner")
    backbone_cls = LodeRunnerViT if backbone_class == "LodeRunnerViT" else LodeRunner
    backbone = backbone_cls(**saved_model_args).to(device)

    model = ScalarTemporalConditionedLodeRunner_9band(
        backbone=backbone,
        context_len=context_len,
        n_bands=checkpoint_data.get("n_bands", 9),
        image_size=saved_model_args["image_size"],
        backbone_channels=checkpoint_data.get("backbone_channels", 8),
        hidden=checkpoint_data.get("hidden", 64),
        context_window_days=context_window_days,
        # 0 for legacy checkpoints (no key) -> Fourier Dt disabled -> the
        # architecture matches the saved weights and strict load succeeds.
        dt_fourier_bands=checkpoint_data.get("dt_fourier_bands", 0),
        # False for legacy checkpoints (no key) -> absolute head. Adds no params,
        # so this only changes forward() behavior, never the state_dict.
        predict_delta=checkpoint_data.get("predict_delta", False),
        # False/3 for legacy checkpoints (no key) -> flat-hold anchor. Derived
        # from x/Dt, so this only changes forward() behavior, never the
        # state_dict, and strict load stays valid.
        trend_decay_anchor=checkpoint_data.get("trend_decay_anchor", False),
        trend_slope_k=checkpoint_data.get("trend_slope_k", 3),
        trend_max_offset=checkpoint_data.get("trend_max_offset", None),
        trend_fade_only=checkpoint_data.get("trend_fade_only", False),
        # "mean" for legacy checkpoints (no key) -> global average pool, matching
        # the saved output_head first-layer shape so strict load succeeds.
        pool_mode=checkpoint_data.get("pool_mode", "mean"),
        # 1 for legacy checkpoints (no key) -> point head, matching the saved
        # output_head last-layer width (n_bands) so strict load succeeds. > 1
        # reconstructs the wider quantile head.
        n_quantiles=checkpoint_data.get("n_quantiles", 1),
        bypass_backbone=checkpoint_data.get("bypass_backbone", False),
        # None for legacy checkpoints (no key) -> waist == backbone_channels.
        # When set (bypass-only), it widens the trainable waist, changing the
        # conditioner last-layer + output_head first-layer shapes, so it MUST
        # match the training config for the strict load to succeed.
        bypass_channels=checkpoint_data.get("bypass_channels", None),
        # 0 for legacy checkpoints (no key) -> no phase input. > 0 widens the
        # conditioner first-layer (input_dim + dt_extra + phase_extra), so it
        # MUST match the training config for the strict load to succeed.
        phase_fourier_bands=checkpoint_data.get("phase_fourier_bands", 0),
        # 0 for pre-123 checkpoints (no key) -> no redshift input. > 0 widens the
        # conditioner first-layer (input_dim + dt_extra + phase_extra +
        # redshift_extra), so it MUST match the training config for strict load.
        redshift_fourier_bands=checkpoint_data.get("redshift_fourier_bands", 0),
        redshift_mean=checkpoint_data.get("redshift_mean", 0.0142),
        redshift_std=checkpoint_data.get("redshift_std", 0.00365),
        # False for pre-125 checkpoints (no key). True (Study 125) adds the learned
        # redshift_pivot_weight scalar to the color head, so it MUST match training
        # for the strict load to succeed.
        redshift_pivot_direct=checkpoint_data.get("redshift_pivot_direct", False),
        # False for legacy checkpoints (no key) -> the tile+global-pool path with
        # a conditioner/output_head. True (Study 086) drops those for a render +
        # gather + read_head, changing the trainable-module set, so it MUST match
        # the training config for the strict load to succeed.
        spatial_render=checkpoint_data.get("spatial_render", False),
        render_context_days=checkpoint_data.get("render_context_days", None),
        render_horizon_days=checkpoint_data.get("render_horizon_days", 8.0),
        render_splat=checkpoint_data.get("render_splat", 5),
        gather_rows_k=checkpoint_data.get("gather_rows_k", 5),
        # False for legacy checkpoints (no key) -> flat per-band output_head,
        # matching the saved weights so strict load succeeds. True (Study 116)
        # reconstructs the shared-pivot + low-rank color head (ref_head/sed_head/
        # W_band/b_band), so it MUST match the training config for strict load.
        color_anchored_head=checkpoint_data.get("color_anchored_head", False),
        color_sed_rank=checkpoint_data.get("color_sed_rank", 2),
        # False for pre-118 checkpoints (no key) -> sed_head width includes
        # dt_extra (Study 117). True (Study 118) narrows sed_head's first layer to
        # pool_channels, so it MUST match the training config for strict load.
        color_sed_dt_independent=checkpoint_data.get(
            "color_sed_dt_independent", False
        ),
        # False for pre-126 checkpoints (no key). True (Study 126) registers the
        # ztf-slope alias buffer; the parameter set is unchanged so old and new
        # checkpoints both strict-load, but forward() only ties when True, so it
        # MUST match the training config to reproduce the trained head.
        color_ztf_tie_twins=checkpoint_data.get("color_ztf_tie_twins", False),
        # Only read by a 2-frame LodeRunnerViT backbone; adds no params.
        backbone_dt_in=checkpoint_data.get("backbone_dt_in", 0.25),
        # False for pre-203 checkpoints (no key). True adds event_token_io and
        # widens the head input, so it MUST match training for strict load.
        event_tokens=checkpoint_data.get("event_tokens", False),
        event_token_readout=checkpoint_data.get("event_token_readout", 8),
        # False for pre-218 checkpoints (no key). True drops the conditioner.
        event_token_no_summary=checkpoint_data.get("event_token_no_summary", False),
    ).to(device)

    state_dict = checkpoint_data["model_state_dict"]

    # Remove DDP prefix if present
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
        }

    # Detect checkpoint type
    is_wrapper_checkpoint = any(
        k.startswith("backbone.") for k in state_dict.keys()
    )

    # -------------------------------------------------
    # OLD plain LodeRunner checkpoint
    # -------------------------------------------------
    if not is_wrapper_checkpoint:
        missing_keys, unexpected_keys = model.backbone.load_state_dict(
            state_dict,
            strict=False,
        )

        print("Loaded old LodeRunner checkpoint into model.backbone")
        print("Missing backbone keys:", missing_keys)
        print("Unexpected backbone keys:", unexpected_keys)

        # This is NOT a true continuation.
        # Conditioner is newly initialized.
        starting_epoch = 0

    # -------------------------------------------------
    # NEW ScalarTemporalConditionedLodeRunner_9band checkpoint
    # -------------------------------------------------
    else:
        model.load_state_dict(state_dict, strict=True)

        print("Loaded ScalarTemporalConditionedLodeRunner_9band checkpoint")

        starting_epoch = checkpoint_data.get("epoch", 0)

    noise_scale = checkpoint_data.get("noise_scale", 0.0)
    model.backbone.noise_scale = noise_scale

    # Freeze the backbone (optionally unfreezing its decoder tail) and build the
    # optimizer with the SAME param-group structure the fresh-study branch used,
    # so a saved 2-group optimizer state restores cleanly on the cycle_epochs=1
    # restart. backbone_tail_lr_mult MUST match the training config.
    optimizer, lr_mults = build_finetune_optimizer(
        model,
        optimizer_kwargs,
        backbone_tail_lr_mult=backbone_tail_lr_mult,
        backbone_finetune_scope=backbone_finetune_scope,
    )

    # Only restore optimizer for TRUE continuation checkpoints
    if (
        is_wrapper_checkpoint
        and "optimizer_state_dict" in checkpoint_data
    ):
        optimizer.load_state_dict(
            checkpoint_data["optimizer_state_dict"]
        )

        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)

    return model, optimizer, starting_epoch, lr_mults
