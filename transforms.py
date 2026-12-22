from typing import Optional

import torch
import torchvision.transforms.v2 as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(
    crop_size: int = 224,
    resize_size: int = 256,
    interpolation=T.InterpolationMode.BICUBIC,
    *,
    hflip_p: float = 0.5,
    vflip_p: float = 0.0,
    rotation_degrees: float = 5,
    rotation_p: float = 0.2,
    color_jitter: Optional[dict] = None,
    color_jitter_p: float = 0.2,
):
    """Train (augmenting) and val/test (deterministic) transforms at one input resolution."""
    train_steps: list = [
        T.Resize(size=resize_size, interpolation=interpolation, antialias=True),
        T.RandomResizedCrop(size=crop_size, scale=(0.85, 1.0), ratio=(0.9, 1.10),
                            interpolation=interpolation, antialias=True),
    ]
    if hflip_p > 0:
        train_steps.append(T.RandomHorizontalFlip(p=hflip_p))
    if vflip_p > 0:
        train_steps.append(T.RandomVerticalFlip(p=vflip_p))
    if rotation_degrees > 0:
        train_steps.append(T.RandomApply(
            [T.RandomRotation(degrees=rotation_degrees, interpolation=T.InterpolationMode.BILINEAR)],
            p=rotation_p,
        ))
    if color_jitter:
        train_steps.append(T.RandomApply([T.ColorJitter(**color_jitter)], p=color_jitter_p))
    train_steps += [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    val_steps: list = [
        T.Resize(size=resize_size, interpolation=interpolation, antialias=True),
        T.CenterCrop(size=crop_size),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]

    return T.Compose(train_steps), T.Compose(val_steps)
