# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Run one local observation through SpiritExecutor and save the action chunk."""

import argparse

import numpy as np
import torch

from .duort_executor import DuoRTSpiritExecutor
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
    parser.add_argument(
        "--backend",
        choices=("pytorch", "duort"),
        default="pytorch",
        help="Execution backend ('pytorch' default or optional 'duort' CUDA-Graph runtime)",
    )
    parser.add_argument(
        "--fast-precision",
        choices=("bf16", "fp8"),
        default="bf16",
        help="Action-expert precision when --backend duort is selected",
    )
    parser.add_argument(
        "--async-slow",
        action="store_true",
        help="Overlap the VLM backbone asynchronously behind the action expert (--backend duort)",
    )
    args = parser.parse_args()
    if args.backend == "pytorch" and (args.async_slow or args.fast_precision != "bf16"):
        parser.error("--fast-precision and --async-slow require --backend duort")
    if args.backend == "duort" and args.fp32:
        parser.error("--fp32 is only supported with --backend pytorch")
    torch.manual_seed(args.seed)
    if args.backend == "duort":
        executor = DuoRTSpiritExecutor(
            args.checkpoint,
            args.device,
            fast_precision=args.fast_precision,
            async_slow=args.async_slow,
        )
    else:
        executor = SpiritExecutor(args.checkpoint, args.device, bf16=not args.fp32)
    with np.load(args.observation, allow_pickle=False) as observation:
        actions = executor.infer(dict(observation), args.task, embodiment=args.embodiment)
    np.save(args.output, actions)
    print(f"Saved action chunk {actions.shape} to {args.output}")


if __name__ == "__main__":
    main()
