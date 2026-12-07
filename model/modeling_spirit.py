# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Spirit v1.8: Qwen3-VL prefix + timestep-conditioned MoT action expert."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional
from transformers import AutoConfig, AutoImageProcessor, AutoTokenizer, Qwen3VLConfig, Qwen3VLModel
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm
from transformers.models.qwen3_vl import modeling_qwen3_vl
from transformers.models.qwen3_vl.modeling_qwen3_vl import eager_attention_forward

from .packed_training import PackedAttention, expand_timesteps


@dataclass
class SpiritConfig:
    state_dim: int = 20
    action_dim: int = 20
    max_state_dim: int = 32
    max_action_dim: int = 32
    horizon: int = 60
    denoise_steps: int = 10
    expert_width: int = 1024
    expert_layers: int = 18
    expert_intermediate: int = 4096
    state_mask_indices: list[int] = field(default_factory=lambda: [2, 9])
    relative_pose_starts: list[int] = field(default_factory=list)
    state_bins: int = 256
    use_state: bool = True
    inference_profile: str = "default"
    action_clip: float | None = 3.0
    image_sizes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "observation.images.cam_high": [360, 480],
            "observation.images.cam_left_wrist": [240, 320],
            "observation.images.cam_right_wrist": [240, 320],
        }
    )
    # Save the backbone architecture with the policy.
    backbone_config: dict = field(default_factory=dict)
    format_version: int = 1
    observation_config: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.format_version != 1:
            raise ValueError("Unsupported Spirit checkpoint format")
        if self.inference_profile not in ("default", "full_bf16_fa2"):
            raise ValueError("Unknown inference precision profile")
        if not 0 < self.state_dim <= self.max_state_dim or not 0 < self.action_dim <= self.max_action_dim:
            raise ValueError("state/action dimensions must be positive and fit their padded dimensions")
        if min(self.horizon, self.denoise_steps, self.expert_width, self.expert_layers) <= 0:
            raise ValueError("Model sizes and denoising steps must be positive")
        if any(i < 0 or i >= self.state_dim for i in self.state_mask_indices):
            raise ValueError("State mask indices must refer to real state dimensions")
        if self.state_bins < 2 or not self.image_sizes:
            raise ValueError("Specify state_bins >= 2 and at least one camera")
        if any(len(size) != 2 or min(size) <= 0 for size in self.image_sizes.values()):
            raise ValueError("Camera sizes must be [height, width]")

    @classmethod
    def from_mot(cls, metadata, assets):
        """Read a Spirit MoT checkpoint configuration."""
        if (
            metadata.get("type") != "spirit_qwen_dit_mot_cotrain"
            or metadata.get("qwen3_expert_gating_mode") != "headwise"
            or metadata.get("qwen3_expert_fusion_mode") != "mot"
            or type(metadata.get("use_state")) is not bool
            or metadata.get("chunk_size") != metadata.get("n_action_steps")
        ):
            raise ValueError("Unsupported MoT checkpoint configuration")
        expected_prompt = (
            "{image_placeholders}\nThe current robot is {embodiment}.\nTask: {task}, State: {state_text};"
        )
        if (
            metadata.get("user_prompt_template") != expected_prompt
            or metadata.get("normalization_mapping")
            != {"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ACTION": "MIN_MAX"}
            or metadata.get("n_obs_steps") != 1
            or metadata.get("attention_implementation") not in ("eager", "flash_attention_2")
            or metadata.get("enable_action_token")
            or not metadata.get("enable_dit")
            or (metadata["use_action_clip"] and metadata["action_clip_min"] != -metadata["action_clip_max"])
        ):
            raise ValueError("Unsupported MoT prompt, normalization, or sampling configuration")
        observation = metadata["observation_config"]
        backbone_config = AutoConfig.from_pretrained(assets, local_files_only=True)
        if backbone_config.model_type != "qwen3_vl":
            raise ValueError("Expected Qwen3-VL backbone assets")
        text = backbone_config.text_config
        for name, expected in (
            ("num_heads", text.num_attention_heads),
            ("num_kv_heads", text.num_key_value_heads),
            ("head_dim", text.head_dim),
            ("rms_norm_eps", text.rms_norm_eps),
        ):
            if metadata["qwen3_expert_" + name] != expected:
                raise ValueError(f"Backbone/expert geometry differs: {name}")
        if metadata.get("qwen3_expert_layer_mapping_mode", "last") != "last":
            raise ValueError("Only last-layer MoT mapping is supported")
        masked = set([2, 9] if metadata.get("mask_z") else [])
        if metadata.get("mask_xyz_embedding"):
            masked.update([0, 1, 2, 7, 8, 9])
        return cls(
            state_dim=metadata["input_features"]["observation.state"]["shape"][0],
            action_dim=metadata["output_features"]["action"]["shape"][0],
            max_state_dim=metadata["max_state_dim"],
            max_action_dim=metadata["max_action_dim"],
            horizon=metadata["n_action_steps"],
            denoise_steps=metadata["num_steps"],
            expert_width=metadata["qwen3_expert_hidden_size"],
            expert_layers=metadata["qwen3_expert_num_layers"],
            expert_intermediate=metadata["qwen3_expert_intermediate_size"],
            state_mask_indices=sorted(masked),
            state_bins=metadata["state_bins"],
            use_state=metadata["use_state"],
            # Select the inference precision profile from the attention implementation.
            inference_profile=(
                "default" if metadata["attention_implementation"] == "eager" else "full_bf16_fa2"
            ),
            action_clip=metadata["action_clip_max"] if metadata["use_action_clip"] else None,
            image_sizes={
                key: observation["wrist_image_size"] if "wrist" in key else observation["image_size"]
                for key in metadata["rb_image_keys"]
            },
            backbone_config=backbone_config.to_dict(),
            observation_config=observation,
        )


class MinMax(nn.Module):
    """Checkpoint-owned statistics; constant dimensions normalize to zero."""

    def __init__(self, dimension, values=None):
        super().__init__()
        for key in ("min", "max"):
            value = (
                torch.full((dimension,), float("nan"))
                if values is None
                else torch.as_tensor(values[key], dtype=torch.float32)
            )
            if value.shape != (dimension,):
                raise ValueError(f"Expected {dimension} normalization values, got {value.shape}")
            self.register_buffer(key, value.clone())

    def forward(self, value, inverse=False):
        if (
            not torch.isfinite(self.min).all()
            or not torch.isfinite(self.max).all()
            or (self.max < self.min).any()
        ):
            raise ValueError("Provide finite, ordered dataset statistics before using the policy")
        value = value.float()
        width = self.max - self.min
        if inverse:
            scaled = (value + 1) * 0.5 * width + self.min
            constant = (self.min + self.max) * 0.5
        else:
            scaled = (value - self.min) / (width + 1e-6) * 2 - 1
            constant = 0.0
        return torch.where(width.abs() < 1e-6, constant, scaled)


class AdaRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.norm = Qwen3RMSNorm(width, eps=eps)
        self.linear = nn.Linear(width, 2 * width)

    def forward(self, value, time_embedding, packed=False):
        if packed:
            time_embedding = expand_timesteps(time_embedding, value.shape[1])
        scale, shift = self.linear(functional.silu(time_embedding)).chunk(2, dim=-1)
        axis = 0 if packed else 1
        return self.norm(value) * (1 + scale.unsqueeze(axis)) + shift.unsqueeze(axis)


class ExpertAttention(nn.Module):
    def __init__(self, width, text_config):
        super().__init__()
        self.num_heads = text_config.num_attention_heads
        self.head_dim = text_config.head_dim
        inner = self.num_heads * self.head_dim
        kv = text_config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(width, inner + self.num_heads, bias=False)
        self.k_proj = nn.Linear(width, kv, bias=False)
        self.v_proj = nn.Linear(width, kv, bias=False)
        self.o_proj = nn.Linear(inner, width, bias=False)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=text_config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=text_config.rms_norm_eps)


def project_qkv(attention, hidden, gated=False):
    batch, length, _ = hidden.shape
    heads = attention.num_heads if gated else attention.config.num_attention_heads
    head_dim = attention.head_dim
    query = attention.q_proj(hidden)
    gate = None
    if gated:
        query, gate = query.split([heads * head_dim, heads], dim=-1)
    query = attention.q_norm(query.view(batch, length, heads, head_dim).transpose(1, 2))
    key = attention.k_norm(attention.k_proj(hidden).view(batch, length, -1, head_dim).transpose(1, 2))
    value = attention.v_proj(hidden).view(batch, length, -1, head_dim).transpose(1, 2)
    return query, key, value, gate


def attention_mask(valid, query_length, dtype, causal=False):
    if valid.ndim == 2:
        valid = valid[:, None, None, :].expand(-1, 1, query_length, -1)
    if causal:
        valid = (
            valid & torch.ones(query_length, valid.shape[-1], device=valid.device, dtype=torch.bool).tril()
        )
    return torch.zeros_like(valid, dtype=dtype).masked_fill(~valid, torch.finfo(dtype).min)


def attend(module, query, key, value, valid, causal=False):
    result, _ = eager_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask(valid, query.shape[-2], query.dtype, causal),
        dropout=module.attention_dropout if module.training else 0.0,
        scaling=module.scaling,
    )
    return result


class ExpertLayer(nn.Module):
    """A head-gated expert sharing attention keys/values with one Qwen layer."""

    def __init__(self, config, text_config):
        super().__init__()
        width, eps = config.expert_width, text_config.rms_norm_eps
        self.input_layernorm = AdaRMSNorm(width, eps)
        self.post_attention_layernorm = AdaRMSNorm(width, eps)
        self.self_attn = ExpertAttention(width, text_config)
        self.mlp = Qwen3MLP(
            SimpleNamespace(
                hidden_size=width, intermediate_size=config.expert_intermediate, hidden_act="silu"
            )
        )

    def project(self, suffix, temb, positions, packed=False):
        query, key, value, gate = project_qkv(
            self.self_attn, self.input_layernorm(suffix, temb, packed), gated=True
        )
        query, key = modeling_qwen3_vl.apply_rotary_pos_emb(query, key, *positions)
        return query, key, value, gate

    def finish(self, suffix, output, gate, temb, packed=False):
        output = (output * gate.sigmoid().unsqueeze(-1)).reshape(*suffix.shape[:2], -1)
        suffix = suffix + self.self_attn.o_proj(output)
        return suffix + self.mlp(self.post_attention_layernorm(suffix, temb, packed))

    def forward(self, layer, prefix, suffix, prefix_rope, suffix_rope, valid, temb, num_state_tokens=1):
        pq, pk, pv, _ = project_qkv(layer.self_attn, layer.input_layernorm(prefix))
        pq, pk = modeling_qwen3_vl.apply_rotary_pos_emb(pq, pk, *prefix_rope)
        packed = isinstance(valid, PackedAttention)
        sq, sk, sv, gate = self.project(suffix, temb, suffix_rope, packed)
        if packed:
            prefix_attn, suffix_attn = valid.joint(
                layer.self_attn, (pq, pk, pv), (sq, sk, sv), num_state_tokens
            )
        else:
            prefix_attn = attend(layer.self_attn, pq, pk, pv, valid, causal=True)
            # The state token cannot see actions. Action tokens see the entire chunk.
            state_valid = functional.pad(valid, (0, num_state_tokens), value=True)
            state_attn = (
                attend(
                    layer.self_attn,
                    sq[:, :, :num_state_tokens],
                    torch.cat((pk, sk[:, :, :num_state_tokens]), 2),
                    torch.cat((pv, sv[:, :, :num_state_tokens]), 2),
                    state_valid,
                )
                if num_state_tokens
                else sq.new_empty(sq.shape[0], 0, sq.shape[1], sq.shape[-1])
            )
            action_valid = functional.pad(valid, (0, suffix.shape[1]), value=True)
            action_attn = attend(
                layer.self_attn,
                sq[:, :, num_state_tokens:],
                torch.cat((pk, sk), 2),
                torch.cat((pv, sv), 2),
                action_valid,
            )
            suffix_attn = torch.cat((state_attn, action_attn), 1)
        prefix = prefix + layer.self_attn.o_proj(prefix_attn.reshape(*prefix.shape[:2], -1))
        prefix = prefix + layer.mlp(layer.post_attention_layernorm(prefix))
        suffix = self.finish(suffix, suffix_attn, gate, temb, packed)
        return prefix, suffix

    def cached(self, layer, suffix, cache, positions, valid, temb):
        query, key, value, gate = self.project(suffix, temb, positions)
        key, value = torch.cat((cache[0], key), 2), torch.cat((cache[1], value), 2)
        return self.finish(suffix, attend(layer.self_attn, query, key, value, valid), gate, temb)


class ActionExpert(nn.Module):
    def __init__(self, config, text_config):
        super().__init__()
        self.layers = nn.ModuleList([ExpertLayer(config, text_config) for _ in range(config.expert_layers)])
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.time_embedding = TimestepEmbedding(in_channels=256, time_embed_dim=config.expert_width)
        self.norm_out = Qwen3RMSNorm(config.expert_width, eps=text_config.rms_norm_eps)
        self.proj_out = nn.Linear(config.expert_width, 2 * config.expert_width)

    def timestep(self, time):
        return self.time_embedding(self.time_proj(time).to(self.time_embedding.linear_1.weight.dtype))

    def finish(self, suffix, temb, packed=False):
        shift, scale = self.proj_out(functional.silu(temb)).chunk(2, dim=1)
        if packed and temb.shape[0] > 1:
            scale = expand_timesteps(scale, suffix.shape[1]).unsqueeze(0)
            shift = expand_timesteps(shift, suffix.shape[1]).unsqueeze(0)
        else:
            scale, shift = scale[:, None], shift[:, None]
        return self.norm_out(suffix) * (1 + scale) + shift


def suffix_positions(prefix_positions, valid, length):
    starts = prefix_positions.masked_fill(~valid[None], -1).amax(dim=(0, 2)).clamp_min(-1) + 1
    positions = starts[:, None] + torch.arange(length, device=valid.device)
    return positions[None].expand(3, -1, -1)


def action_loss(prediction, target, batch, action_dim):
    """Reduce flow error using the padding convention of the input dataset."""
    error = functional.mse_loss(prediction.float(), target, reduction="none")
    device = error.device
    pad = batch.get("action_is_pad")
    mask = batch.get("action_mask")
    dagger = batch.get("dagger_type")
    names = batch.get("dataset_name")
    if dagger is not None or names is not None:
        if pad is not None:
            bounded = torch.zeros(error.shape[0], dtype=torch.bool, device=device)
            if dagger is not None:
                bounded |= dagger.to(device).reshape(-1).ne(0)
            if names is not None:
                bounded |= torch.tensor([name in ("droid", "robomind") for name in names], device=device)
            error = error * ~(bounded[:, None] & pad.to(device).bool()).unsqueeze(-1)
        if mask is None:
            return error.mean()
        mask = mask.to(device).bool()
        mask = functional.pad(mask, (0, error.shape[-1] - mask.shape[-1]))
        count = mask.sum()
        return (error * mask).sum() / count if count else error.mean()

    error = error[..., :action_dim]
    valid = torch.ones_like(error, dtype=torch.bool)
    if mask is not None:
        valid &= mask.to(device).bool()
    count = valid.sum()
    if pad is not None:
        valid &= ~pad.to(device).bool()[:, :, None]
    if not valid.any():
        raise ValueError("Training batch contains no valid action targets")
    return (error * valid).sum() / count


@dataclass(frozen=True)
class _MoTCheckpoint:
    config_bytes: bytes
    parameter_names: dict[str, str]
    aliases: dict[str, str]
    extra_weights: dict[str, torch.Tensor]


class SpiritPolicy(nn.Module):
    """One policy for training (forward) and chunk inference (select_action)."""

    def __init__(self, config: SpiritConfig, tokenizer=None, image_processor=None, stats=None, vlm=None):
        super().__init__()
        self.config = config
        self._mot_checkpoint: _MoTCheckpoint | None = None
        if not config.backbone_config:
            raise ValueError("Provide a Qwen3-VL backbone configuration or use from_backbone()")
        qconfig = Qwen3VLConfig.from_dict(config.backbone_config)
        qconfig._attn_implementation = "eager"
        qconfig.text_config._attn_implementation = "eager"
        qconfig.vision_config._attn_implementation = "eager"
        if config.expert_layers > qconfig.text_config.num_hidden_layers:
            raise ValueError("Expert layers cannot exceed the number of Qwen language layers")
        self.vlm = Qwen3VLModel(qconfig) if vlm is None else vlm
        self.expert = ActionExpert(config, qconfig.text_config)
        self.layer_offset = qconfig.text_config.num_hidden_layers - config.expert_layers
        self.state_proj = nn.Linear(config.max_state_dim, config.expert_width)
        self.action_in_proj = nn.Linear(config.max_action_dim, config.expert_width)
        self.action_out_proj = nn.Linear(config.expert_width, config.max_action_dim)
        self.state_norm = MinMax(config.state_dim, None if stats is None else stats["observation.state"])
        self.action_norm = MinMax(config.action_dim, None if stats is None else stats["action"])
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.gradient_checkpointing = False
        self.packed_training = False

    @property
    def device(self):
        return self.state_proj.weight.device

    @classmethod
    def from_backbone(cls, backbone, config, stats):
        """Initialize training with pretrained Qwen weights and a new action expert."""
        if AutoConfig.from_pretrained(backbone).model_type != "qwen3_vl":
            raise ValueError("Spirit v1.8 requires a Qwen3-VL backbone")
        vlm = Qwen3VLModel.from_pretrained(backbone, attn_implementation="eager", torch_dtype=torch.float32)
        config.backbone_config = vlm.config.to_dict()
        tokenizer = AutoTokenizer.from_pretrained(backbone, use_fast=False, add_eos_token=False)
        processor = AutoImageProcessor.from_pretrained(backbone)
        return cls(config, tokenizer, processor, stats, vlm)

    @classmethod
    def from_pretrained(cls, checkpoint, device="cpu", *, initialize_expert=False):
        """Load a MoT checkpoint and its local assets."""
        root = Path(checkpoint)
        config_bytes = (root / "config.json").read_bytes()
        metadata = json.loads(config_bytes)
        assets = root / "assets"
        config = SpiritConfig.from_mot(metadata, assets)
        processor_type = json.loads((assets / "preprocessor_config.json").read_text())["image_processor_type"]
        processor = AutoImageProcessor.from_pretrained(
            assets, local_files_only=True, use_fast=processor_type.endswith("Fast")
        )
        tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True, use_fast=False)
        with torch.device("meta"):
            if initialize_expert:
                qconfig = Qwen3VLConfig.from_dict(config.backbone_config)
                qconfig._attn_implementation = "eager"
                vlm = Qwen3VLModel(qconfig)
            else:
                policy = cls(config, tokenizer, processor)
        if initialize_expert:
            # Training initializes the expert before restoring its weights. This also
            # establishes the random stream used by data workers and flow times.
            policy = cls(config, tokenizer, processor, vlm=vlm)
        weights = load_file(root / "model.safetensors")
        mapped = {}
        parameter_names = {}
        aliases = {}
        extra_weights = {}
        tied_embeddings = config.backbone_config["text_config"].get("tie_word_embeddings", False)
        for name, value in weights.items():
            if name == "model.paligemma_with_expert.qwen.lm_head.weight":
                if tied_embeddings:
                    aliases[name] = "vlm.language_model.embed_tokens.weight"
                else:
                    extra_weights[name] = value
                continue
            if name.startswith("unnormalize_outputs.buffer_action."):
                suffix = name.rsplit(".", 1)[1]
                if not torch.equal(value, weights["normalize_targets.buffer_action." + suffix]):
                    raise ValueError("Input and output action normalization statistics differ")
                aliases[name] = f"action_norm.{suffix}"
                continue
            key = name.removeprefix("model.").replace("paligemma_with_expert.qwen.model.", "vlm.")
            match = re.match(r"vlm\.language_model\.layers\.(\d+)\.expert_joint_layer\.(.*)", key)
            if match:
                key = f"expert.layers.{int(match[1]) - policy.layer_offset}.{match[2]}"
            for source, target in (
                (".qwen_joint_layer.", "."),
                ("paligemma_with_expert.qwen_dit.", "expert."),
                ("timestep_encoder.timestep_embedder.", "time_embedding."),
                ("proj_out_1.", "proj_out."),
                ("normalize_inputs.buffer_observation_state.", "state_norm."),
                ("normalize_targets.buffer_action.", "action_norm."),
            ):
                key = key.replace(source, target)
            if key in mapped:
                raise ValueError(f"Duplicate checkpoint parameter: {key}")
            mapped[key] = value
            parameter_names[key] = name
        weights = mapped
        policy._mot_checkpoint = _MoTCheckpoint(config_bytes, parameter_names, aliases, extra_weights)
        policy.load_state_dict(weights, strict=True, assign=True)
        # Transformers keeps RoPE frequencies non-persistent; materialize those separately.
        for module in policy.modules():
            if hasattr(module, "inv_freq") and module.inv_freq.is_meta:
                if hasattr(module, "rope_init_fn"):
                    module.inv_freq, module.attention_scaling = module.rope_init_fn(
                        module.config, device=torch.device("cpu")
                    )
                    module.original_inv_freq = module.inv_freq
                else:
                    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionRotaryEmbedding

                    module.inv_freq = Qwen3VLVisionRotaryEmbedding(module.inv_freq.numel() * 2).inv_freq
        return policy.to(device=device, dtype=torch.float32)

    def inference_bfloat16(self):
        """Apply the checkpoint inference precision profile; statistics remain FP32."""
        if self.config.inference_profile == "full_bf16_fa2":
            text_rope = self.vlm.language_model.rotary_emb
            vision_rope = self.vlm.visual.rotary_pos_emb
            text_freq, vision_freq = text_rope.inv_freq.float(), vision_rope.inv_freq.float()
            for module in (self.vlm, self.expert, self.state_proj, self.action_in_proj, self.action_out_proj):
                module.bfloat16()
            # The supported state-conditioned MoT uses FP32 RoPE; Franka uses BF16.
            if self.config.use_state:
                text_rope.inv_freq, vision_rope.inv_freq = text_freq, vision_freq
                text_rope.original_inv_freq = text_freq
            self.vlm.set_attn_implementation("flash_attention_2")
            return self
        text_rope = self.vlm.language_model.rotary_emb
        vision_rope = self.vlm.visual.rotary_pos_emb
        text_freq, vision_freq = text_rope.inv_freq.float(), vision_rope.inv_freq.float()
        self.vlm.bfloat16()
        self.expert.bfloat16()
        text_rope.inv_freq, vision_rope.inv_freq = text_freq, vision_freq
        text_rope.original_inv_freq = text_freq
        return self

    def save_pretrained(self, checkpoint, *, state_dict=None):
        if self.tokenizer is None or self.image_processor is None:
            raise ValueError("A distributable checkpoint requires tokenizer and image processor assets")
        state = self.state_dict() if state_dict is None else state_dict
        weights = {name: tensor.detach().cpu().contiguous() for name, tensor in state.items()}
        mot = self._mot_checkpoint
        if mot is None:
            config_bytes = (json.dumps(asdict(self.config), indent=2) + "\n").encode()
        else:
            if weights.keys() != mot.parameter_names.keys():
                raise ValueError("MoT saving requires the same parameters as the starting checkpoint")
            original_weights = {original: weights[name] for name, original in mot.parameter_names.items()}
            # Safetensors requires separate storage for tensors saved under different names.
            original_weights.update({alias: weights[name].clone() for alias, name in mot.aliases.items()})
            original_weights.update(mot.extra_weights)
            weights = original_weights
            config_bytes = mot.config_bytes

        root = Path(checkpoint)
        root.mkdir(parents=True, exist_ok=True)
        save_file(weights, root / "model.safetensors")
        assets = root / "assets"
        if mot is not None:
            Qwen3VLConfig.from_dict(self.config.backbone_config).save_pretrained(assets)
        self.tokenizer.save_pretrained(assets)
        self.image_processor.save_pretrained(assets)
        (root / "config.json").write_bytes(config_bytes)

    def enable_packed_training(self):
        self.packed_training = True
        config = self.vlm.config
        config._attn_implementation = "flash_attention_2"
        config.text_config._attn_implementation = "flash_attention_2"
        config.vision_config._attn_implementation = "flash_attention_2"

    def prepare(self, batch):
        from .processing import prepare_batch

        state = torch.as_tensor(batch["observation.state"], device=self.device, dtype=torch.float32)
        if state.ndim == 3 and state.shape[1] == 1:
            state = state[:, 0]
        if state.ndim != 2 or state.shape[-1] != self.config.state_dim:
            raise ValueError(f"Expected state [batch, {self.config.state_dim}], got {state.shape}")
        state = self.state_norm(state)
        prefix = prepare_batch(batch, state, self.config, self.tokenizer, self.image_processor)
        prefix = {k: v.to(self.device) for k, v in prefix.items()}
        return state, prefix

    def embed_suffix(self, state, actions):
        if not self.config.use_state:
            return self.action_in_proj(actions)
        state = state.clone()
        state[:, self.config.state_mask_indices] = 0
        state = functional.pad(state, (0, self.config.max_state_dim - state.shape[-1]))
        return torch.cat((self.state_proj(state[:, None]), self.action_in_proj(actions)), 1)

    def velocity(self, state, actions, time, prefix, cache=None):
        suffix = self.embed_suffix(state, actions)
        temb = self.expert.timestep(time)
        valid = prefix["attention_mask"].bool()
        positions = suffix_positions(prefix["position_ids"], valid, suffix.shape[1])
        packed = self.packed_training and self.training and cache is None
        lengths = PackedAttention(valid) if packed else None
        input_ids, text_positions = prefix["input_ids"], prefix["position_ids"]
        if packed:
            suffix = suffix.flatten(0, 1).unsqueeze(0)
            positions = positions.flatten(1).unsqueeze(1)
            input_ids = input_ids[valid].unsqueeze(0)
            text_positions = text_positions[:, valid].unsqueeze(1)
        suffix_rope = self.vlm.language_model.rotary_emb(suffix, positions)
        layers = self.vlm.language_model.layers
        if cache is None:
            hidden = self.vlm.get_input_embeddings()(input_ids)
            image_embeds, deepstack = self.vlm.get_image_features(
                prefix["pixel_values"], prefix["image_grid_thw"].int()
            )
            image_embeds = torch.cat(image_embeds, 0).to(hidden.device, hidden.dtype)
            image_mask, _ = self.vlm.get_placeholder_mask(
                input_ids, inputs_embeds=hidden, image_features=image_embeds
            )
            hidden = hidden.masked_scatter(image_mask, image_embeds)
            prefix_rope = self.vlm.language_model.rotary_emb(hidden, text_positions)
            from torch.utils.checkpoint import checkpoint

            def run(module, *args, **kwargs):
                if self.gradient_checkpointing and self.training:
                    return checkpoint(module, *args, use_reentrant=False, **kwargs)
                return module(*args, **kwargs)

            if packed:
                native_mask = None
                kwargs = lengths.kwargs(lengths.lengths, lengths.lengths)
            else:
                native_mask = attention_mask(valid, hidden.shape[1], hidden.dtype, causal=True)
                kwargs = {}
            for index, layer in enumerate(layers):
                if index < self.layer_offset:
                    hidden = run(
                        layer,
                        hidden_states=hidden,
                        position_embeddings=prefix_rope,
                        attention_mask=native_mask,
                        use_cache=False,
                        **kwargs,
                    )
                else:
                    expert = self.expert.layers[index - self.layer_offset]
                    hidden, suffix = run(
                        expert,
                        layer,
                        hidden,
                        suffix,
                        prefix_rope,
                        suffix_rope,
                        lengths if packed else valid,
                        temb,
                        int(self.config.use_state),
                    )
                if index < len(deepstack):
                    hidden = self.vlm.language_model._deepstack_process(
                        hidden, image_mask[..., 0], deepstack[index]
                    )
        else:
            length = suffix.shape[1]
            suffix_valid = torch.ones(length, length, dtype=torch.bool, device=self.device)
            if self.config.use_state:
                suffix_valid[:1, 1:] = False
            mask = torch.cat(
                (valid[:, None, :].expand(-1, length, -1), suffix_valid[None].expand(state.shape[0], -1, -1)),
                -1,
            )[:, None]
            for offset, expert in enumerate(self.expert.layers):
                index = offset + self.layer_offset
                suffix = expert.cached(layers[index], suffix, cache[index], suffix_rope, mask, temb)
        suffix = self.expert.finish(suffix, temb, packed)
        if packed:
            suffix = suffix.reshape(state.shape[0], -1, suffix.shape[-1])
        return self.action_out_proj(suffix[:, -self.config.horizon :].float())

    def forward(self, batch, noise=None, time=None):
        """Compute the flow-matching loss for a robot action chunk."""
        if batch.get("norm_per_task") is True:
            state = batch["observation.state"].to(self.device)
            prefix = {key: value.to(self.device) for key, value in batch["prefix"].items()}
            actions = batch["action"].to(self.device)
        else:
            state, prefix = self.prepare(batch)
            actions = torch.as_tensor(batch["action"], device=self.device, dtype=torch.float32)
            actions = self.action_norm(actions)
            if self.config.action_clip is not None:
                actions = actions.clamp(-self.config.action_clip, self.config.action_clip)
        expected = (state.shape[0], self.config.horizon, self.config.action_dim)
        if actions.shape != expected:
            raise ValueError(f"Expected action {expected}, got {actions.shape}")
        actions = functional.pad(actions, (0, self.config.max_action_dim - self.config.action_dim))
        noise = (
            torch.randn(actions.shape, device=self.device, dtype=torch.float32)
            if noise is None
            else noise.to(self.device)
        )
        time = (
            (torch.distributions.Beta(1.5, 1.0).sample((state.shape[0],)).to(self.device) * 0.999 + 0.001)
            if time is None
            else time.to(self.device)
        )
        if noise.shape != actions.shape or time.shape != (state.shape[0],):
            raise ValueError("Noise/time shape does not match the training batch")
        mixed = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        prediction = self.velocity(state, mixed, time, prefix)
        return action_loss(prediction, noise - actions, batch, self.config.action_dim)

    @torch.no_grad()
    def select_action(self, batch, noise=None):
        """Return [batch, horizon, action_dim] in the dataset's action units."""
        if self.training:
            raise RuntimeError("Call policy.eval() before select_action()")
        state, prefix = self.prepare(batch)
        cache = self.vlm(**prefix, past_key_values=DynamicCache(), use_cache=True).past_key_values
        shape = (state.shape[0], self.config.horizon, self.config.max_action_dim)
        noise = (
            torch.randn(shape, device=self.device)
            if noise is None
            else noise.to(self.device, dtype=torch.float32)
        )
        if noise.shape != shape:
            raise ValueError(f"Expected noise {shape}, got {noise.shape}")
        actions = noise.clone()
        dt = torch.tensor(-1.0 / self.config.denoise_steps, dtype=torch.float32, device=self.device)
        time = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        for _ in range(self.config.denoise_steps):
            actions = actions + dt * self.velocity(state, actions, time.expand(state.shape[0]), prefix, cache)
            time = time + dt
            actions[:, :, self.config.action_dim :] = noise[:, :, self.config.action_dim :] * time
        return self.action_norm(actions[:, :, : self.config.action_dim], inverse=True)
