# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Unit tests for the optional DuoRT Spirit-v1.8 executor."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from inference import DuoRTSpiritExecutor
from inference.duort_executor import parse_cuda_device_id


class _StubFastHead:
    def __init__(self, *, fast_obs_is_noise: bool, horizon: int = 50, max_action_dim: int = 64) -> None:
        self.fast_obs_is_noise = fast_obs_is_noise
        self.base_noise = torch.zeros((1, horizon, max_action_dim), dtype=torch.float32)


class _StubProcessor:
    def __init__(self, *, use_state: bool) -> None:
        self.cfg = SimpleNamespace(
            state_dim=8 if not use_state else 26,
            action_dim=8 if not use_state else 26,
            max_action_dim=64,
            chunk_size=50,
            use_state=use_state,
            camera_keys=("cam_high", "cam_left_wrist"),
            raw_camera_sizes=((240, 320), (240, 320)),
        )

    def model_init_kwargs(self) -> dict[str, Any]:
        return {"use_state": self.cfg.use_state}

    def preprocess_observation(
        self,
        obs: dict[str, Any],
        *,
        slow_obs_shape: tuple[int, ...],
        fast_obs_shape: tuple[int, ...],
        fast_obs_is_noise: bool,
    ) -> Any:
        slow_t = torch.zeros(slow_obs_shape, dtype=torch.float32) if slow_obs_shape else None
        st = torch.as_tensor(obs["observation.state"], dtype=torch.float32).reshape(-1)
        fast_t = None if fast_obs_is_noise else torch.zeros(fast_obs_shape, dtype=torch.float32)
        return SimpleNamespace(slow_obs=slow_t, norm_state=st, fast_obs=fast_t)

    def postprocess_actions(self, chunk: torch.Tensor) -> torch.Tensor:
        return chunk[..., : self.cfg.action_dim]


class _StubEngine:
    use_state = False

    def __init__(self, ckpt_path: str, **kwargs: Any) -> None:
        self.ckpt_path = ckpt_path
        self.kwargs = kwargs
        self.slow_obs_shape = (2, 3, 240, 320)
        is_noise = not type(self).use_state
        self.fast_obs_shape = (50, 64) if is_noise else (64,)
        self.shard = _StubFastHead(fast_obs_is_noise=is_noise)
        self.deployment = SimpleNamespace(fast_shards=[self.shard])
        self.prompts: list[tuple[str, str]] = []
        self.infer_calls: list[tuple[bool, bool, torch.Tensor | None]] = []
        self.started = False
        self.stopped = False

    def set_prompt(
        self,
        prompt: str,
        *,
        state: torch.Tensor | None = None,
        embodiment: str = "",
    ) -> None:
        del state
        self.prompts.append((prompt, embodiment))

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def should_refresh_slow(self, stream_id: int) -> bool:
        del stream_id
        return False

    def infer_chunk(
        self,
        slow_obs: torch.Tensor | None,
        fast_obs: torch.Tensor | None,
        *,
        wait_slow: bool,
        cpu: bool,
    ) -> torch.Tensor:
        del cpu
        self.infer_calls.append((slow_obs is not None, wait_slow, fast_obs))
        if self.shard.fast_obs_is_noise and fast_obs is not None:
            return fast_obs.unsqueeze(0).clone()
        return self.shard.base_noise.clone() + 0.25


class DuoRTSpiritExecutorTests(unittest.TestCase):
    def test_parse_cuda_device_id(self) -> None:
        self.assertEqual(parse_cuda_device_id("cuda"), 0)
        self.assertEqual(parse_cuda_device_id(torch.device("cuda:1")), 1)
        with self.assertRaises(ValueError):
            parse_cuda_device_id("cpu")

    def _build_executor(self, *, use_state: bool, async_slow: bool = True) -> DuoRTSpiritExecutor:
        class _BoundEngine(_StubEngine):
            pass

        _BoundEngine.use_state = use_state
        stub_proc = _StubProcessor(use_state=use_state)
        fake_duort = SimpleNamespace(Engine=_BoundEngine)
        fake_base = SimpleNamespace(
            ModelRegistry=SimpleNamespace(build_processor=lambda *a, **kw: stub_proc)
        )
        fake_hub = SimpleNamespace(resolve_checkpoint=lambda p: ({"model_type": "spirit"}, Path(p)))
        with patch.dict(
            sys.modules,
            {
                "duort": fake_duort,
                "duort.models": SimpleNamespace(),
                "duort.models.base": fake_base,
                "duort.models.hub": fake_hub,
            },
        ):
            return DuoRTSpiritExecutor(
                "/tmp/spirit-ckpt",
                device="cuda:0",
                fast_precision="fp8",
                async_slow=async_slow,
            )

    def test_franka_stateless_flow_noise_and_async_task_switch(self) -> None:
        ex = self._build_executor(use_state=False, async_slow=True)
        self.assertEqual(ex.policy.config.horizon, 50)
        self.assertEqual(ex.policy.config.action_dim, 8)
        obs = {
            "observation.state": np.zeros((8,), dtype=np.float32),
            "cam_high": np.zeros((240, 320, 3), dtype=np.uint8),
            "cam_left_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
        }
        noise = np.full((50, 64), 0.75, dtype=np.float32)
        act1 = ex.infer(obs, "pick bottle", embodiment="franka single arm", noise=noise)
        self.assertEqual(act1.shape, (50, 8))
        np.testing.assert_allclose(act1, 0.75)
        self.assertEqual(ex.engine.infer_calls[-1][:2], (True, True))

        # Same (task, embodiment) under async_slow=True reuses cached VLM KV state.
        act2 = ex.infer(obs, "pick bottle", embodiment="franka single arm")
        self.assertEqual(act2.shape, (50, 8))
        self.assertEqual(ex.engine.infer_calls[-1][:2], (False, False))

        # Switching task forces synchronous VLM refresh.
        ex.infer(obs, "open top drawer", embodiment="franka single arm")
        self.assertEqual(ex.engine.infer_calls[-1][:2], (True, True))

        with self.assertRaises(ValueError):
            ex.infer(obs, "open top drawer", noise=np.zeros((50, 8), dtype=np.float32))
        ex.close()
        self.assertTrue(ex.engine.stopped)

    def test_moz1_state_conditioned_base_noise_path(self) -> None:
        ex = self._build_executor(use_state=True, async_slow=False)
        obs = {
            "observation.state": np.zeros((26,), dtype=np.float32),
            "cam_high": np.zeros((240, 320, 3), dtype=np.uint8),
            "cam_left_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
        }
        noise = np.full((1, 50, 64), 0.5, dtype=np.float32)
        act = ex.infer(obs, "fold towel", embodiment="moz1", noise=noise)
        self.assertEqual(act.shape, (50, 26))
        np.testing.assert_allclose(act, 0.75)
        ex.close()

    def test_franka_server_handler_resets_on_connect_and_force_infer(self) -> None:
        from frankarobot.server import make_handler
        from frankarobot.transport import pack, unpack

        ex = self._build_executor(use_state=False, async_slow=True)
        obs = {
            "observation.state": np.zeros((8,), dtype=np.float32),
            "cam_high": np.zeros((240, 320, 3), dtype=np.uint8),
            "cam_left_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
        }

        def _server_infer(payload: dict[str, Any]) -> np.ndarray:
            if payload.get("force_infer"):
                ex.reset()
            return ex.infer(payload, str(payload["task"]), embodiment="franka single arm")

        class _FakeConn:
            def __init__(self, messages: list[bytes]) -> None:
                self._messages = messages
                self.sent: list[Any] = []

            def __iter__(self):
                return iter(self._messages)

            def send(self, data: bytes) -> None:
                self.sent.append(unpack(data))

            def close(self, code: int = 1000, reason: str = "") -> None:
                del code, reason

        handler = make_handler(_server_infer, "spirit-ckpt", reset=ex.reset)
        conn = _FakeConn(
            [
                pack({**obs, "task": "pick bottle"}),
                pack({**obs, "task": "pick bottle"}),
                pack({**obs, "task": "pick bottle", "force_infer": True}),
            ]
        )
        handler(conn)
        self.assertEqual(conn.sent[0], "spirit-ckpt")
        self.assertEqual(
            [c[:2] for c in ex.engine.infer_calls],
            [(True, True), (False, False), (True, True)],
        )
        ex.close()


if __name__ == "__main__":
    unittest.main()
