# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Shared image and state-text preparation for Spirit training and inference."""

import math
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional
from torchvision.transforms.functional import resize
from transformers import Qwen3VLModel


def resize_image(image, size):
    """RGB uint8 HWC or float32 CHW [0,1] -> resized float32 CHW."""
    image = torch.as_tensor(np.array(image) if isinstance(image, Image.Image) else image)
    if image.dtype == torch.uint8 and image.ndim == 3 and image.shape[-1] == 3:
        image = image.permute(2, 0, 1).float() / 255
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError("Images must be RGB uint8 HWC or float CHW in [0,1]")
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Image values must be finite and in [0,1]")
    return resize(image.float(), list(size), antialias=True)


def prepare_batch(batch, state, config, tokenizer, image_processor):
    if tokenizer is None or image_processor is None:
        raise ValueError("Tokenizer and image processor are required")
    ids, positions, pixels, grids = [], [], [], []
    tasks = batch.get("task")
    if not isinstance(tasks, (list, tuple)) or len(tasks) != state.shape[0]:
        raise ValueError("task must contain one instruction per sample")
    embodiments = batch.get("embodiment", [""] * len(tasks))
    if not isinstance(embodiments, (list, tuple)) or len(embodiments) != len(tasks):
        raise ValueError("embodiment must contain one string per sample")
    for index, task in enumerate(tasks):
        sample_pixels, sample_grids, counts = [], [], []
        for key in config.image_sizes:
            # Dataset and executor both supply resized CHW floats; do not resize twice.
            image = batch[key][index].detach().cpu()
            if image.ndim != 3 or image.shape[0] != 3:
                raise ValueError(f"{key} must contain CHW RGB images")
            image = Image.fromarray((image.permute(1, 2, 0).float().numpy() * 255).astype(np.uint8))
            processed = image_processor.preprocess(image, return_tensors="pt")
            sample_pixels.append(processed["pixel_values"])
            grid = processed["image_grid_thw"][0]
            sample_grids.append(grid)
            counts.append(int(grid.prod()) // image_processor.merge_size**2)
        grid = torch.stack(sample_grids)
        placeholders = " ".join("<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>" for n in counts)
        values = state[index].detach().float().cpu().tolist()
        for dimension in config.state_mask_indices:
            values[dimension] = 0.0
        if not all(math.isfinite(value) for value in values):
            raise ValueError("State contains non-finite values")
        state_text = " ".join(
            str(max(0, min(config.state_bins - 1, math.floor((x + 1) / 2 * config.state_bins))))
            for x in values
        )
        prompt = (
            f"{placeholders}\nThe current robot is {embodiments[index]}.\nTask: {task}, State: {state_text};"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt.replace("<image>", "")},
            {"role": "assistant", "content": ""},
        ]
        tokens = tokenizer.apply_chat_template(messages)
        if len(tokens) > tokenizer.model_max_length:
            raise ValueError(
                "Image/task prompt exceeds the tokenizer context; reduce image resolution or task length"
            )
        input_ids = torch.tensor(tokens, dtype=torch.long)
        settings = SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=image_processor.merge_size),
            image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
            video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
            vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        )
        position, _ = Qwen3VLModel.get_rope_index(
            SimpleNamespace(config=settings), input_ids=input_ids[None], image_grid_thw=grid
        )
        ids.append(input_ids)
        positions.append(position)
        pixels.append(torch.cat(sample_pixels))
        grids.append(grid)
    length = max(x.shape[0] for x in ids)
    input_ids = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    return {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(tokenizer.pad_token_id),
        "position_ids": torch.cat(
            [functional.pad(p, (0, length - p.shape[-1]), value=1) for p in positions], dim=1
        ),
        "pixel_values": torch.cat(pixels),
        "image_grid_thw": torch.cat(grids).int(),
    }
