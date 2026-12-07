# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Simple Spirit v1.8 fine-tuning: dataset -> policy loss -> AdamW -> checkpoint."""

import json
import os
import random
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from model import SpiritConfig, SpiritPolicy

from .config import parse_config, resolved_config
from .dataset import EpisodeDataset
from .distributed import clip_grad_norm, make_optimizer, prepare_fsdp2, save_policy


def configure_determinism(enabled):
    """Enable strict repeatability before initializing CUDA; unsupported ops raise."""
    if enabled:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (None, ":4096:8", ":16:8"):
            raise ValueError("Deterministic training requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_cudnn_sdp(False)


def main():
    args, model_options = parse_config()
    configure_determinism(args.deterministic)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    elif args.strategy == "fsdp2":
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1, device_id=device)
    try:
        train(args, model_options, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def train(args, model_options, device, rank, world):
    fsdp2 = args.strategy == "fsdp2"
    seed = args.seed if fsdp2 or args.sample_weights_cfg else args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    if world > 1:
        dist.barrier()
    if fsdp2:
        from model.packed_training import configure_packed_training_kernels

        configure_packed_training_kernels()

    policy = None
    if args.checkpoint:
        policy = SpiritPolicy.from_pretrained(args.checkpoint, initialize_expert=fsdp2)
        config = policy.config
        actual = asdict(config)
        mismatched = [key for key, value in model_options.items() if value != actual[key]]
        if mismatched:
            raise ValueError(
                f"Model settings differ from checkpoint: {mismatched}; use model={{}} to inherit"
            )
    else:
        config = SpiritConfig(**model_options)
    stats = json.loads(Path(args.stats).read_text()) if args.stats else None
    sampler = None
    if args.sample_weights_cfg:
        from .weighted_dataset import make_weighted_loader

        if policy is None:
            policy = SpiritPolicy.from_backbone(args.backbone, config, stats)
        else:
            normalizers = (("observation.state", policy.state_norm), ("action", policy.action_norm))
            if stats is None:
                stats = {
                    name: {"min": norm.min.tolist(), "max": norm.max.tolist()} for name, norm in normalizers
                }
            else:
                for name, norm in normalizers:
                    for key in ("min", "max"):
                        getattr(norm, key).copy_(torch.tensor(stats[name][key], dtype=torch.float32))
        loader = make_weighted_loader(
            args.dataset,
            args.sample_weights_cfg,
            config,
            stats=stats,
            batch_size=args.batch_size,
            rank=rank,
            world_size=world,
            workers=args.workers,
            augment=args.augment,
            posttrain_transform=args.posttrain_transform,
            embodiment=args.embodiment,
            tokenizer=policy.tokenizer,
            image_processor=policy.image_processor,
        )
    else:
        dataset = EpisodeDataset(
            args.dataset,
            config,
            embodiment=args.embodiment,
            augment=args.augment,
            posttrain_transform=args.posttrain_transform,
            relative_pose_starts=config.relative_pose_starts,
        )
        if policy is None:
            if rank == 0 and stats is None:
                stats = dataset.statistics(args.stats_samples, args.seed)
            if world > 1:
                shared = [stats]
                dist.broadcast_object_list(shared, src=0)
                stats = shared[0]
            policy = SpiritPolicy.from_backbone(args.backbone, config, stats)
        sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed) if world > 1 else None
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            pin_memory=device.type == "cuda",
        )
    policy.train()
    policy.gradient_checkpointing = args.gradient_checkpointing
    if args.gradient_checkpointing:
        policy.vlm.visual.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if args.freeze_backbone:
        policy.vlm.requires_grad_(False)
    if fsdp2:
        policy.enable_packed_training()
        train_model = prepare_fsdp2(policy, device)
    else:
        train_model = policy.to(device)
        if world > 1:
            train_model = DistributedDataParallel(
                policy,
                device_ids=[device.index] if device.type == "cuda" else None,
                find_unused_parameters=True,
            )
    optimizer, scheduler = make_optimizer(policy, args, fsdp2=fsdp2)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "train_config.json").write_text(json.dumps(resolved_config(args, config), indent=2) + "\n")
        (output / "model_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    step, epoch = 0, 0
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" and not args.fp32
                else nullcontext()
            )
            with context:
                loss = train_model(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            norm = clip_grad_norm(policy, args.grad_clip, fsdp2=fsdp2)
            optimizer.step()
            scheduler.step()
            step += 1
            if rank == 0 and (step == 1 or step % args.log_every == 0):
                print(f"step={step} loss={loss.item():.20f} grad_norm={float(norm):.10f}", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save_policy(policy, output / f"step-{step:06d}", fsdp2=fsdp2)
            if step == args.steps:
                break
        epoch += 1


if __name__ == "__main__":
    main()
