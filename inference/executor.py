# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Local, synchronous Spirit inference."""

from contextlib import nullcontext

import torch

from model import SpiritPolicy
from model.processing import resize_image


class SpiritExecutor:
    def __init__(self, checkpoint, device="cuda", bf16=True):
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == "cuda"
        self.policy = SpiritPolicy.from_pretrained(checkpoint, device=self.device).eval()
        if self.bf16:
            self.policy.inference_bfloat16()

    @torch.inference_mode()
    def infer(self, observation, task, *, embodiment="", noise=None):
        """State vector + camera images -> numpy action chunk [horizon, action_dim].

        State is in training units; images are RGB uint8 HWC or float CHW [0,1].
        Actions are unnormalized model-space values.
        Camera keys and sizes come from the checkpoint.
        """
        config = self.policy.config
        state = torch.as_tensor(observation["observation.state"], dtype=torch.float32)
        if state.shape != (config.state_dim,):
            raise ValueError(f"Expected one state vector of size {config.state_dim}")
        batch = {"observation.state": state[None], "task": [task], "embodiment": [embodiment]}
        for key, size in config.image_sizes.items():
            batch[key] = resize_image(observation[key], size)[None]
        context = torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else nullcontext()
        if noise is not None:
            noise = torch.as_tensor(noise, dtype=torch.float32)
            if noise.ndim == 2:
                noise = noise[None]
        with context:
            actions = self.policy.select_action(batch, noise=noise)
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Model returned non-finite actions")
        return actions[0].float().cpu().numpy()
