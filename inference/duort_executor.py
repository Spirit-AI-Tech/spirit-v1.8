# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Optional DuoRT CUDA-Graph inference executor for Spirit-v1.8."""

from __future__ import annotations

import atexit
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


def parse_cuda_device_id(device: str | torch.device) -> int:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"DuoRT backend requires a CUDA device ('cuda' or 'cuda:<id>'), got {device!r}")
    return 0 if dev.index is None else int(dev.index)


@dataclass(frozen=True)
class _SpiritConfigView:
    state_dim: int
    action_dim: int
    max_action_dim: int
    horizon: int
    image_sizes: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class _SpiritPolicyView:
    config: _SpiritConfigView


class DuoRTSpiritExecutor:
    """Drop-in SpiritExecutor backed by DuoRT Slow/Fast CUDA Graphs."""

    backend = "duort"

    def __init__(
        self,
        checkpoint: str,
        device: str | torch.device = "cuda",
        *,
        fast_precision: str = "bf16",
        async_slow: bool = False,
        slow_rate_hz: float = 10.0,
        fast_rate_hz: float = 30.0,
        max_slow_age_s: float = 1.0,
    ) -> None:
        if fast_precision not in ("bf16", "fp8"):
            raise ValueError(f"fast_precision must be 'bf16' or 'fp8', got {fast_precision!r}")
        if slow_rate_hz <= 0.0 or fast_rate_hz <= 0.0:
            raise ValueError("slow_rate_hz and fast_rate_hz must be positive")
        if max_slow_age_s <= 0.0:
            raise ValueError("max_slow_age_s must be positive")

        gpu_id = parse_cuda_device_id(device)
        try:
            import duort
            from duort.models.base import ModelRegistry
            from duort.models.hub import resolve_checkpoint
        except ImportError as exc:
            raise ImportError(
                "The 'duort' backend requires DuoRT (`pip install --no-build-isolation "
                '"git+https://github.com/duort-project/duort.git"`).'
            ) from exc

        cfg_dict, ckpt_dir = resolve_checkpoint(checkpoint)
        self._processor = ModelRegistry.build_processor(ckpt_dir, config=cfg_dict)
        duort_cfg = self._processor.cfg

        self.device = torch.device(f"cuda:{gpu_id}")
        self.fast_precision = fast_precision
        self.async_slow = bool(async_slow)
        self.max_slow_age_s = float(max_slow_age_s)
        img_sizes = dict(zip(duort_cfg.camera_keys, duort_cfg.raw_camera_sizes, strict=True))
        self.policy = _SpiritPolicyView(
            config=_SpiritConfigView(
                state_dim=int(duort_cfg.state_dim),
                action_dim=int(duort_cfg.action_dim),
                max_action_dim=int(duort_cfg.max_action_dim),
                horizon=int(duort_cfg.chunk_size),
                image_sizes=img_sizes,
            )
        )

        self._lock = threading.Lock()
        self._last_task_key: tuple[str, str] | None = None
        self._last_slow_t = 0.0
        self._needs_slow_sync = True
        self._closed = False

        self.engine = duort.Engine(
            str(ckpt_dir),
            slow_devices=[gpu_id],
            fast_devices=[gpu_id],
            slow_rate_hz=float(slow_rate_hz),
            fast_rate_hz=float(fast_rate_hz),
            fast_precision=fast_precision,
            rtc_inpaint=False,
            interpolate_actions=False,
            prompt="warmup",
            auto_start=False,
            model_kwargs=self._processor.model_init_kwargs(),
        )
        try:
            self.engine.set_prompt(
                "warmup",
                state=torch.zeros((duort_cfg.state_dim,), dtype=torch.float32),
                embodiment="",
            )
            self.engine.start()
        except Exception:
            self.engine.stop()
            raise
        atexit.register(self.close)

    def reset(self) -> None:
        with self._lock:
            self._needs_slow_sync = True
            self._last_task_key = None
            self._last_slow_t = 0.0

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.engine.stop()

    @torch.inference_mode()
    def infer(
        self,
        observation: dict[str, Any],
        task: str,
        *,
        embodiment: str = "",
        noise: Any = None,
    ) -> np.ndarray:
        config = self.policy.config
        state = torch.as_tensor(observation["observation.state"], dtype=torch.float32)
        if state.shape != (config.state_dim,):
            raise ValueError(f"Expected one state vector of size {config.state_dim}")
        for key in config.image_sizes:
            if key not in observation:
                raise KeyError(key)

        obs_payload: dict[str, Any] = {"observation.state": state, "task": task}
        for key in config.image_sizes:
            obs_payload[key] = observation[key]

        with self._lock:
            fast_head = self.engine.deployment.fast_shards[0]
            fast_is_noise = bool(getattr(fast_head, "fast_obs_is_noise", False))
            noise_t: torch.Tensor | None = None
            if noise is not None:
                noise_t = torch.as_tensor(noise, dtype=torch.float32)
                if noise_t.ndim == 2:
                    noise_t = noise_t.unsqueeze(0)
                expected_sh = (
                    (1, *self.engine.fast_obs_shape)
                    if fast_is_noise
                    else tuple(fast_head.base_noise.shape)
                )
                if tuple(noise_t.shape) != expected_sh:
                    raise ValueError(f"Expected noise {expected_sh}, got {tuple(noise_t.shape)}")

            if not fast_is_noise:
                if noise_t is not None:
                    fast_head.base_noise.copy_(
                        noise_t.to(device=fast_head.base_noise.device, dtype=torch.float32)
                    )
                else:
                    fast_head.base_noise.normal_(0.0, 1.0)
                if fast_head.base_noise.is_cuda:
                    torch.cuda.current_stream(fast_head.base_noise.device).synchronize()

            now = time.monotonic()
            task_key = (task, embodiment)
            stale_slow = (now - self._last_slow_t) >= self.max_slow_age_s
            wait_slow = (
                (not self.async_slow)
                or self._needs_slow_sync
                or stale_slow
                or (task_key != self._last_task_key)
            )
            push_slow = wait_slow or bool(self.engine.should_refresh_slow(0))
            proc = self._processor.preprocess_observation(
                obs_payload,
                slow_obs_shape=self.engine.slow_obs_shape if push_slow else (),
                fast_obs_shape=self.engine.fast_obs_shape,
                fast_obs_is_noise=fast_is_noise,
            )
            if push_slow:
                self.engine.set_prompt(task, state=proc.norm_state, embodiment=embodiment)
                self._last_task_key = task_key
                self._last_slow_t = now
            fast_in = (noise_t[0] if noise_t is not None else None) if fast_is_noise else proc.fast_obs
            chunk = self.engine.infer_chunk(
                proc.slow_obs if push_slow else None,
                fast_in,
                wait_slow=wait_slow,
                cpu=True,
            )
            self._needs_slow_sync = False

        actions = self._processor.postprocess_actions(chunk)
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Model returned non-finite actions")
        if actions.ndim == 3:
            actions = actions[0]
        return actions.float().cpu().numpy()
