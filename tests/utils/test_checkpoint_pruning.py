"""Tests for prune_epoch_checkpoints and the _best copy skip."""

import os

import numpy as np
import torch

from yoke.utils.checkpointing import prune_epoch_checkpoints, update_best_checkpoint


def _write_ckpt(path: str, epoch: int) -> None:
    """A tiny checkpoint with the same entries as a training one."""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": {"w": torch.full((4,), float(epoch))},
            "optimizer_state_dict": {"state": {0: torch.zeros(4)}},
            "ema_state_dict": {"w": torch.zeros(4)},
        },
        path,
    )


def _epochs_on_disk(ckpt_dir: str, study: int) -> list:
    prefix = f"study{study:03d}_modelState_epoch"
    return sorted(
        int(name[len(prefix):-4])
        for name in os.listdir(ckpt_dir)
        if name.startswith(prefix) and name.endswith(".pth")
    )


def test_prune_keeps_recent_milestones_and_protected(tmp_path: os.PathLike) -> None:
    """Old non-milestone epochs go; milestones and protect are slimmed."""
    d = str(tmp_path)
    for ep in range(1, 26):
        _write_ckpt(os.path.join(d, f"study225_modelState_epoch{ep:04d}.pth"), ep)
    # Another study's files (22500 starts with 225) and _best are not touched.
    _write_ckpt(os.path.join(d, "study22500_modelState_epoch0003.pth"), 3)
    _write_ckpt(os.path.join(d, "study225_modelState_best.pth"), 13)

    deleted, slimmed = prune_epoch_checkpoints(
        225, 25, keep_last=2, keep_every=10, protect=(13,), ckpt_dir=d
    )

    assert _epochs_on_disk(d, 225) == [10, 13, 20, 24, 25]
    assert len(deleted) == 20 and len(slimmed) == 3
    assert os.path.exists(os.path.join(d, "study22500_modelState_epoch0003.pth"))
    assert "optimizer_state_dict" in torch.load(
        os.path.join(d, "study225_modelState_best.pth"), weights_only=False
    )
    for ep, whole in ((10, False), (13, False), (24, True), (25, True)):
        ckpt = torch.load(
            os.path.join(d, f"study225_modelState_epoch{ep:04d}.pth"),
            weights_only=False,
        )
        assert torch.equal(ckpt["model_state_dict"]["w"], torch.full((4,), float(ep)))
        assert ("optimizer_state_dict" in ckpt) == whole
        assert ("ema_state_dict" in ckpt) == whole

    # A second pass finds nothing left to do.
    assert prune_epoch_checkpoints(
        225, 25, keep_last=2, keep_every=10, protect=(13,), ckpt_dir=d
    ) == ([], [])


def test_prune_dry_run_changes_nothing(tmp_path: os.PathLike) -> None:
    """dry_run reports the plan without deleting or rewriting."""
    d = str(tmp_path)
    for ep in range(1, 6):
        _write_ckpt(os.path.join(d, f"study007_modelState_epoch{ep:04d}.pth"), ep)
    deleted, slimmed = prune_epoch_checkpoints(
        7, 5, keep_last=2, keep_every=2, ckpt_dir=d, dry_run=True
    )
    assert len(deleted) == 2 and len(slimmed) == 1
    assert _epochs_on_disk(d, 7) == [1, 2, 3, 4, 5]
    ckpt = torch.load(os.path.join(d, "study007_modelState_epoch0002.pth"),
                      weights_only=False)
    assert "optimizer_state_dict" in ckpt


def test_update_best_skips_recopy_and_survives_pruning(tmp_path: os.PathLike) -> None:
    """_best is copied once per new best, and stays put once its epoch is pruned."""
    d = str(tmp_path)
    best = os.path.join(d, "study009_modelState_best.pth")
    losses = {1: 3.0, 2: 1.0, 3: 2.0, 4: 2.5}
    for ep, loss in losses.items():
        _write_ckpt(os.path.join(d, f"study009_modelState_epoch{ep:04d}.pth"), ep)
        np.savetxt(os.path.join(d, f"validation_study009_epoch{ep:04d}.csv"),
                   [[ep, 0, loss]], delimiter=",")
        best_epoch, _, path = update_best_checkpoint(
            9, os.path.join(d, "validation_study009_epoch*.csv"), ckpt_dir=d
        )
        if ep == 2:
            copied_at = os.path.getmtime(best)
        prune_epoch_checkpoints(9, ep, keep_last=1, keep_every=100,
                                protect=(best_epoch,), ckpt_dir=d)
    assert best_epoch == 2 and path == best
    assert os.path.getmtime(best) == copied_at
    assert torch.load(best, weights_only=False)["epoch"] == 2
    assert _epochs_on_disk(d, 9) == [2, 4]
