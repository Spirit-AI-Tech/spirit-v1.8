# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Distributed training, parameter groups, gradient clipping and checkpoint collection."""

from pathlib import Path

import torch
import torch.distributed as dist


def _joint_shard_modules(layer, expert):
    # In a joint block expert(...) owns the forward. It calls the projections and
    # norms directly, bypassing both the language layer and attention wrappers.
    modules = []
    for child in layer.children():
        modules.extend(child.children() if child is layer.self_attn else (child,))
    return [*modules, expert]


def prepare_fsdp2(policy, device, *, bf16=True):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if device.type != "cuda" or not dist.is_initialized():
        raise ValueError("FSDP2 requires a CUDA process group (launch with torchrun)")
    if bf16 and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 FSDP2 requires a CUDA device with bfloat16 support")
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("process",))
    precision = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16 if bf16 else torch.float32,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    stages = []
    for index, layer in enumerate(policy.vlm.language_model.layers):
        if index < policy.layer_offset:
            fully_shard(layer, mesh=mesh, mp_policy=precision)
            stages.append(layer)
        else:
            expert = policy.expert.layers[index - policy.layer_offset]
            fully_shard(_joint_shard_modules(layer, expert), mesh=mesh, mp_policy=precision)
            stages.append(expert)
    fully_shard(policy, mesh=mesh, mp_policy=precision)
    if mesh.size() == 1:
        # NCCL AVG can leave a partial block unwritten on a one-rank mesh.
        for module in (policy, *stages):
            module.set_force_sum_reduction_for_comms(True)
    for index in range(len(stages) - 2):
        stages[index].set_modules_to_forward_prefetch(stages[index + 1 : index + 3])
    for index in range(2, len(stages)):
        stages[index].set_modules_to_backward_prefetch([stages[index - 1], stages[index - 2]])
    return policy.to(device)


def _parameters_for_clipping(policy):
    """Reduce gradient norms in decoder execution order, including each joint expert."""
    experts = policy.expert.layers
    expert_parameters = set(experts.parameters())
    language_layers = policy.vlm.language_model.layers[policy.layer_offset :]
    insert_after = {
        list(layer.parameters())[-1]: expert for layer, expert in zip(language_layers, experts, strict=True)
    }
    for parameter in policy.parameters():
        if parameter in expert_parameters:
            continue
        yield parameter
        if parameter in insert_after:
            yield from insert_after[parameter].parameters()


def clip_grad_norm(policy, max_norm, *, fsdp2):
    parameters = _parameters_for_clipping(policy) if fsdp2 else policy.parameters()
    return torch.nn.utils.clip_grad_norm_(
        parameters, max_norm, error_if_nonfinite=True, foreach=True if fsdp2 else None
    )


def make_optimizer(policy, args, *, fsdp2):
    if fsdp2:
        rates = {"expert": args.lr, "backbone": args.lr_backbone, "other": args.lr_other or args.lr}
    else:
        rates = {"backbone": args.lr_backbone, "other": args.lr}
    groups = {name: [] for name in rates}
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("vlm."):
            group = "backbone"
        elif fsdp2 and name.startswith("expert."):
            group = "expert"
        else:
            group = "other"
        groups[group].append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": rates[name]} for name, params in groups.items() if params],
        betas=tuple(args.optimizer_betas),
        eps=args.optimizer_eps,
        weight_decay=args.weight_decay,
        **({"fused": True} if fsdp2 else {"foreach": False}),
    )
    steps = args.schedule_steps if args.schedule_steps is not None else args.steps
    decay = max(1, int(steps * args.decay_phase_ratio))

    def schedule(step):
        if step < args.warmup_steps:
            return step / args.warmup_steps
        progress = max(0, min(1, (step - (steps - decay)) / decay))
        return 1 / (1 + progress * (1 / args.lr_min_ratio - 1))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def save_policy(policy, path: Path, *, fsdp2):
    """Gather one tensor at a time. Every rank participates; rank zero publishes."""
    from torch.distributed.tensor import DTensor

    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    weights = None
    if fsdp2:
        weights = {}
        for name, parameter in policy.state_dict().items():
            value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
            if rank == 0:
                weights[name] = value.detach().cpu()
    error = [None]
    if rank == 0:
        try:
            policy.save_pretrained(path, state_dict=weights)
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
    if distributed:
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(f"Failed to save {path}: {error[0]}")
