"""Strip a 9-band training checkpoint down to what inference needs.

A training checkpoint carries the Adam optimizer state (two buffers per trained
parameter), which only a training restart reads, and the EMA shadow of the
trained parameters, which only ``--use_ema`` reads (the evals score the raw
weights). For the full-scope ViT runs these are 2.3 and 1.15 GB of the 4.7 GB
file. This drops both (``--keep_ema`` keeps the shadow) and keeps the model
weights and every config key the loaders read, so the slim file is a drop-in
``--ckpt`` for ``infer_9band.py`` and ``eval_dense_latetime_9band.py``. It
cannot resume training.

    python slim_checkpoint.py study221_modelState_best.pth study221_inference.pth

The model also needs the normalization stats it was trained with (the
checkpoint's ``norm_stats_path``); keep that ``.npz`` next to the slim file.
"""

import argparse
import os

import torch

# Training-only entries. Everything else is config the loaders read.
TRAINING_ONLY_KEYS = ("optimizer_state_dict",)
EMA_KEY = "ema_state_dict"


def main() -> None:
    """Load, strip and re-save a checkpoint, then reload the result to check it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", help="Training checkpoint (.pth).")
    parser.add_argument("dst", help="Output inference checkpoint (.pth).")
    parser.add_argument(
        "--keep_ema",
        action="store_true",
        help="Keep the EMA shadow (needed only for infer_9band.py --use_ema).",
    )
    args = parser.parse_args()
    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        parser.error("dst must differ from src (the original is kept).")

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    drop = TRAINING_ONLY_KEYS + (() if args.keep_ema else (EMA_KEY,))
    for key in drop:
        if ckpt.pop(key, None) is not None:
            print(f"dropped {key}")
    torch.save(ckpt, args.dst)

    # Reload so a bad write fails here, not at inference time.
    slim = torch.load(args.dst, map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for v in slim["model_state_dict"].values())
    gb = 1e-9
    print(
        f"{args.src}: {os.path.getsize(args.src) * gb:.2f} GB -> "
        f"{args.dst}: {os.path.getsize(args.dst) * gb:.2f} GB "
        f"({n_params / 1e6:.1f}M model values, epoch {slim.get('epoch')})"
    )
    norm = slim.get("norm_stats_path")
    if norm:
        print(f"needs norm stats {os.path.basename(norm)} next to {args.dst}")


if __name__ == "__main__":
    main()
