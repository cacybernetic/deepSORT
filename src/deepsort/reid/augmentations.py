"""Augmentation pipelines for Re-Identification.

Re-ID is sensitive to over-augmentation: aggressive rotations or vertical
flips destroy the orientation cues that distinguish people, and strong
color jitter degrades clothing-color signals. The recipe below is the
standard "Bag of Tricks" one (Luo et al., 2019), with **Random Erasing**
as the single most impactful augmentation for this task.

Operation order matters and is fixed as:

    Resize -> HFlip -> Pad+Crop -> ColorJitter -> ToTensor -> Normalize -> RandomErasing

Random Erasing must come last because it operates on the normalized tensor.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torchvision.transforms as T


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_train_transforms",
    "build_eval_transforms",
]


IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_train_transforms(
    height: int = 256,
    width: int = 128,
    padding: int = 10,
    horizontal_flip: bool = True,
    color_jitter: bool = True,
    color_jitter_strength: float = 0.15,
    random_erasing: bool = True,
    erasing_prob: float = 0.5,
    erasing_scale: Tuple[float, float] = (0.02, 0.4),
    erasing_ratio: Tuple[float, float] = (0.3, 3.33),
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> T.Compose:
    """Training augmentation pipeline.

    Args:
        height: target height. ``256`` is standard for person Re-ID.
        width: target width. ``128`` is standard.
        padding: pixels added on each side before the random crop. ``10``
            gives a small translation effect that mimics detector jitter.
        horizontal_flip: apply random horizontal flip with p=0.5.
        color_jitter: apply mild brightness/contrast/saturation jitter.
            Hue is kept at 0 because clothing color is discriminative.
        color_jitter_strength: amplitude shared by brightness/contrast.
            Saturation gets 2/3 of it. Keep below 0.3.
        random_erasing: apply Zhong et al. 2017 random erasing.
        erasing_prob: probability of applying erasing.
        erasing_scale: area fraction range to erase.
        erasing_ratio: aspect-ratio range of the erased region.
        mean / std: normalization stats. ImageNet by default — fine for
            ResNet/OSNet pretrained backbones.
    """
    ops: list = [
        T.Resize((height, width), interpolation=T.InterpolationMode.BILINEAR),
    ]
    if horizontal_flip:
        ops.append(T.RandomHorizontalFlip(p=0.5))

    # Pad-then-crop gives a translation augmentation while preserving full
    # body coverage (a plain RandomCrop would discard parts of the person).
    ops.append(T.Pad(padding))
    ops.append(T.RandomCrop((height, width)))

    if color_jitter:
        s = color_jitter_strength
        ops.append(T.ColorJitter(
            brightness=s,
            contrast=s,
            saturation=s * 2 / 3,
            hue=0.0,
        ))

    ops.extend([
        T.ToTensor(),
        T.Normalize(mean=list(mean), std=list(std)),
    ])

    if random_erasing:
        ops.append(T.RandomErasing(
            p=erasing_prob,
            scale=erasing_scale,
            ratio=erasing_ratio,
            value=0.0,          # erases to "gray" in normalized space
            inplace=False,
        ))

    return T.Compose(ops)


def build_eval_transforms(
    height: int = 256,
    width: int = 128,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> T.Compose:
    """Deterministic pipeline for evaluation / inference.

    Just resize + normalize. No augmentation, no test-time augmentation
    here — handle TTA at the evaluator level if you need it.
    """
    return T.Compose([
        T.Resize((height, width), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=list(mean), std=list(std)),
    ])


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    from PIL import Image as PILImage
    import torch

    dummy = PILImage.new("RGB", (90, 200), color=(120, 50, 200))

    train_tf = build_train_transforms()
    eval_tf = build_eval_transforms()

    out_train = train_tf(dummy)
    out_eval = eval_tf(dummy)

    assert isinstance(out_train, torch.Tensor) and out_train.shape == (3, 256, 128)
    assert isinstance(out_eval, torch.Tensor) and out_eval.shape == (3, 256, 128)
    print(f"train tensor: {tuple(out_train.shape)}, range=[{out_train.min():.2f}, {out_train.max():.2f}]")
    print(f"eval  tensor: {tuple(out_eval.shape)}, range=[{out_eval.min():.2f}, {out_eval.max():.2f}]")
    print("Augmentations OK.")
