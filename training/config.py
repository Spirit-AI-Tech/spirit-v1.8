# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""One JSON training recipe, with explicit command-line overrides."""

import argparse
import json
import math
import sys
from dataclasses import asdict, fields
from pathlib import Path

from model import SpiritConfig

DATA_FIELDS = {
    "sample_weights_cfg",
    "dataset",
    "stats",
    "stats_samples",
    "workers",
    "embodiment",
    "augment",
    "posttrain_transform",
}
CLI_ONLY = {"help", "config", "model_config", "relative_pose_starts"}


def parse_config(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", help="Complete JSON training configuration")
    parser.add_argument("--dataset")
    parser.add_argument("--sample-weights-cfg", help="JSON manifest of weighted robot datasets")
    parser.add_argument(
        "--strategy",
        choices=("ddp", "fsdp2"),
        help="Distributed strategy (default: fsdp2 for CUDA BF16, ddp for CPU or FP32)",
    )
    parser.add_argument("--output")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--backbone", help="Qwen3-VL checkpoint; initializes a new action expert")
    init.add_argument("--checkpoint", help="Native Spirit v1.8 checkpoint to fine-tune")
    parser.add_argument("--model-config", help="SpiritConfig JSON when initializing from a backbone")
    parser.add_argument("--stats", help="Normalization JSON; otherwise measured on the training dataset")
    parser.add_argument("--stats-samples", type=int, default=10000)
    parser.add_argument("--schedule-steps", type=int, help="Full schedule duration for a shorter run")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lr-other", type=float, help="Projection learning rate with FSDP2")
    parser.add_argument("--lr-backbone", type=float, default=2.5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embodiment", default="")
    parser.add_argument(
        "--relative-pose-starts",
        type=int,
        nargs="*",
        default=None,
        help="xyz+rotvec blocks to convert from absolute to chunk-relative poses",
    )
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--posttrain-transform", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--optimizer-betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument("--optimizer-eps", type=float, default=1e-8)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--decay-phase-ratio", type=float, default=0.1)
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=10)
    locator = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    locator.add_argument("--config")
    config_path = locator.parse_known_args(argv)[0].config
    model = {}
    actions = {a.dest: a for a in parser._actions if a.dest not in CLI_ONLY}
    try:
        if config_path:
            recipe = json.loads(Path(config_path).read_text())
            if not isinstance(recipe, dict) or set(recipe) - {"model", "data", "training"}:
                raise ValueError("Config sections must be model, data and training")
            model = recipe.get("model", {})
            if not isinstance(model, dict) or set(model) - {f.name for f in fields(SpiritConfig)}:
                raise ValueError("model contains unknown SpiritConfig fields")
            defaults = {}
            for section, allowed in (("data", DATA_FIELDS), ("training", set(actions) - DATA_FIELDS)):
                values = recipe.get(section, {})
                if not isinstance(values, dict) or set(values) - allowed:
                    raise ValueError(
                        f"Unknown fields in {section}: use the names shown by --help (with underscores)"
                    )
                for key, value in values.items():
                    action = actions[key]
                    if key == "sample_weights_cfg" and isinstance(value, dict):
                        if not all(
                            type(weight) in (int, float) and 0 <= weight <= sys.float_info.max
                            for weight in value.values()
                        ) or not any(value.values()):
                            raise ValueError(
                                "data.sample_weights_cfg requires finite, nonnegative weights "
                                "with positive total mass"
                            )
                    elif value is None:
                        if action.default is not None:
                            raise ValueError(f"{section}.{key} cannot be null")
                    else:
                        expected = (
                            bool if isinstance(action, argparse.BooleanOptionalAction) else action.type or str
                        )
                        items = value if action.nargs not in (None, 0) else [value]
                        if not isinstance(items, list) or (
                            isinstance(action.nargs, int) and action.nargs > 0 and len(items) != action.nargs
                        ):
                            raise ValueError(f"Invalid list for {section}.{key}")
                        for item in items:
                            valid = type(item) is expected or (expected is float and type(item) is int)
                            if action.choices and item not in action.choices:
                                raise ValueError(f"{section}.{key} must be one of {action.choices}")
                            if not valid or (expected is float and not math.isfinite(item)):
                                raise ValueError(f"Invalid {section}.{key}: expected {expected.__name__}")
                    defaults[key] = value
            parser.set_defaults(**defaults)
        # A command-line initialization source replaces the one selected in JSON.
        flags = {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}
        if "--checkpoint" in flags:
            parser.set_defaults(backbone=None)
        if "--backbone" in flags:
            parser.set_defaults(checkpoint=None)
        args = parser.parse_args(argv)
        if args.model_config:
            if model:
                raise ValueError("Use model in --config or --model-config, not both")
            model = json.loads(Path(args.model_config).read_text())
        if not args.dataset or not args.output or bool(args.backbone) == bool(args.checkpoint):
            raise ValueError("Specify dataset, output and exactly one of backbone/checkpoint")
        if args.sample_weights_cfg and not (args.stats or args.checkpoint):
            raise ValueError("Weighted training from a backbone requires a statistics file")
        cuda_bf16 = args.device == "cuda" and not args.fp32
        if args.strategy is None:
            args.strategy = "fsdp2" if cuda_bf16 else "ddp"
        if args.strategy == "fsdp2" and not cuda_bf16:
            raise ValueError(
                "Packed FSDP2 training requires CUDA and BF16. Use --strategy ddp for CPU or FP32."
            )
        if args.lr_other is not None and args.strategy != "fsdp2":
            raise ValueError("lr_other is available with the FSDP2 optimizer")
        if args.checkpoint and args.stats and not args.sample_weights_cfg:
            raise ValueError("Fine-tuning uses checkpoint statistics; do not override stats")
        if min(args.steps, args.batch_size, args.save_every, args.stats_samples, args.log_every) < 1:
            raise ValueError("steps, batch_size, save_every, stats_samples and log_every must be positive")
        schedule_steps = args.steps if args.schedule_steps is None else args.schedule_steps
        if schedule_steps < args.steps or not 0 <= args.warmup_steps < schedule_steps:
            raise ValueError("schedule_steps must cover the run and exceed warmup_steps")
        if args.workers < 0 or args.seed < 0:
            raise ValueError("workers and seed must be nonnegative")
        if not all(
            math.isfinite(x) and x > 0
            for x in (
                args.lr,
                args.lr_backbone,
                args.optimizer_eps,
                args.grad_clip,
                args.lr if args.lr_other is None else args.lr_other,
            )
        ):
            raise ValueError("Learning rates, optimizer_eps and grad_clip must be positive and finite")
        if (
            not math.isfinite(args.weight_decay)
            or args.weight_decay < 0
            or not all(0 <= b < 1 for b in args.optimizer_betas)
        ):
            raise ValueError("weight_decay must be nonnegative and optimizer_betas must be in [0,1)")
        if not 0 < args.decay_phase_ratio <= 1 or not 0 < args.lr_min_ratio <= 1:
            raise ValueError("decay_phase_ratio and lr_min_ratio must be in (0,1]")
        if args.relative_pose_starts is not None:
            model["relative_pose_starts"] = args.relative_pose_starts
        # Validate model options before downloading weights or starting distributed work.
        SpiritConfig(**model)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    return args, model


def resolved_config(args, model):
    """Save the effective recipe in the same format accepted by --config."""
    values = vars(args)
    return {
        "model": asdict(model),
        "data": {key: value for key, value in values.items() if key in DATA_FIELDS},
        "training": {key: value for key, value in values.items() if key not in DATA_FIELDS | CLI_ONLY},
    }
