# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Run one local observation through SpiritExecutor and save the action chunk."""

import argparse

import numpy as np
import torch

from .executor import SpiritExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--observation", required=True, help="NPZ containing observation.state and named camera arrays"
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--embodiment", default="")
    parser.add_argument("--output", default="actions.npy")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    executor = SpiritExecutor(args.checkpoint, args.device, bf16=not args.fp32)
    with np.load(args.observation, allow_pickle=False) as observation:
        actions = executor.infer(dict(observation), args.task, embodiment=args.embodiment)
    np.save(args.output, actions)
    print(f"Saved action chunk {actions.shape} to {args.output}")


if __name__ == "__main__":
    main()
