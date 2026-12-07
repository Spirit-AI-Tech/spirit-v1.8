# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Camera augmentation for Spirit fine-tuning."""

from dataclasses import dataclass

import torch
from torchvision.transforms import RandomCrop, RandomRotation, Resize


@dataclass
class ImageTransformsConfig:
    enable: bool = True
    use_posttrain_transform: bool = False
    image_size: tuple[int, int] = (224, 224)


def _jitter(image):
    # Preserve the four parameter draws used by deterministic fine-tuning runs.
    brightness, contrast, _, hue = [torch.empty(()).uniform_(-a, a) for a in (0.3, 0.4, 0.5, 0.1)]
    if not torch.bernoulli(torch.tensor(0.5)):
        return image

    value, channel = image.max(dim=0)
    chroma = value - image.amin(dim=0)
    denom = torch.where(chroma == 0, 1.0, chroma)
    r, g, b = image.unbind()
    sectors = torch.where(
        channel == 0,
        ((g - b) / denom) % 6,
        torch.where(channel == 1, (b - r) / denom + 2, (r - g) / denom + 4),
    )
    sectors = (torch.where(chroma == 0, 0.0, sectors) / 6 + hue) * 6
    saturation = torch.where(value == 0, 0.0, chroma / value)
    value = value * (1 - brightness.abs()) + brightness.clamp_min(0)
    slope = torch.tan((contrast + 1) * (torch.pi / 4))
    pivot = slope / (2 * (1 + slope))
    value = torch.where(
        value < pivot,
        value / slope,
        torch.where(value > 1 - pivot, value / slope + 1 - 1 / slope, slope * (value - 0.5) + 0.5),
    )
    amplitude = value * saturation
    middle = amplitude * (1 - (sectors.remainder(2) - 1).abs())
    low = value - amplitude
    # Sector quantization is part of the training recipe, including negative hue shifts.
    sector = sectors.to(torch.uint8).remainder(6).long()
    zero = torch.zeros_like(value)
    rgb = torch.stack(
        [
            torch.stack((amplitude, middle, zero)),
            torch.stack((middle, amplitude, zero)),
            torch.stack((zero, amplitude, middle)),
            torch.stack((zero, middle, amplitude)),
            torch.stack((middle, zero, amplitude)),
            torch.stack((amplitude, zero, middle)),
        ]
    )
    return rgb.gather(0, sector.expand(1, 3, *sector.shape)).squeeze(0) + low


class ImageTransforms:
    def __init__(self, cfg):
        self.cfg = cfg
        if not cfg.use_posttrain_transform:
            self.resize_wrist = Resize(cfg.image_size, antialias=True)
            self.resize_head = Resize(cfg.image_size[0], antialias=True)
            self.crop = RandomCrop(int(cfg.image_size[0] * 0.95))
            self.rotate = RandomRotation(5)

    def __call__(self, image, *, cam_key, **_):
        if not self.cfg.use_posttrain_transform:
            if "wrist" in cam_key:
                image = self.resize_wrist(image)
            else:
                image = self.rotate(self.resize_head(self.crop(image)))
        return _jitter(image)
