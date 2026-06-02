"""OSNet: Omni-Scale Feature Learning for Person Re-Identification.

Reference:
    Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2019).
    Omni-Scale Feature Learning for Person Re-Identification. ICCV.

Architecture overview:
    - Multi-scale residual blocks (OSBlock) with 4 parallel branches that have
      different receptive fields (T = 1, 2, 3, 4 stacked LightConv3x3).
    - A unified Aggregation Gate (channel-wise attention) fuses the branches.
    - Lightweight depth-wise separable convolutions keep the param count low
      (~2.2M for osnet_x1_0, smaller than ResNet-18 yet stronger on Re-ID).

Stable convergence design choices (Luo et al. "Bag of Tricks for Re-ID", 2019):
    - BNNeck: a BatchNorm1d that separates the embedding used for metric
      learning (before BN) from the one used for classification (after BN).
    - Kaiming init for conv, constant for BN, small normal for linear.
    - Classifier without bias.
    - Optional IBN variant for cross-domain robustness.

Expected input:
    RGB images of shape (B, 3, 256, 128). Use 384x128 only if you also
    increase the stem stride or remove the maxpool to keep enough resolution.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger


__all__ = [
    "OSNet",
    "OSBlock",
    "osnet_x1_0",
    "osnet_x0_75",
    "osnet_x0_5",
    "osnet_x0_25",
    "osnet_ibn_x1_0",
    "load_imagenet_pretrained",
    "PRETRAINED_IMAGENET_IDS",
]


# =============================================================================
# ImageNet-pretrained weights (official torchreid model zoo, Zhou et al.)
# =============================================================================
# Google Drive file IDs for the ImageNet-pretrained OSNet backbones. These are
# the SAME weights used by `deep-person-reid` (torchreid). Loading them gives a
# strong starting point: convergence in far fewer epochs and higher final mAP
# than training from scratch — which matters a lot on CPU-only machines.
#
# Our OSNet here is a faithful re-implementation of the torchreid architecture
# (same module names: conv1..conv5, OSBlock.conv2a..2d/gate, fc), so the
# backbone tensors load by name + shape. The BNNeck and classifier are specific
# to our Re-ID head and are (correctly) left freshly initialized.
PRETRAINED_IMAGENET_IDS: Dict[str, str] = {
    "osnet_x1_0": "1LaG1EJpHrxdAxKnSCJ_i0u-nbxSAeiFY",
    "osnet_x0_75": "1uwA9fElHOk3ZogwbeY5GkLI6QPTX70Hq",
    "osnet_x0_5": "16DGLbZukvVYgINws8u8deSaOqjybZ83i",
    "osnet_x0_25": "1rb8UN5ZzPKRc_xvtHlyDh-cSz88YX9hs",
    "osnet_ibn_x1_0": "1sr90V6irlYYDd4_4ISU2iruoRG8J__6l",
}


def _default_cache_dir() -> Path:
    """Where downloaded ImageNet checkpoints live (mirrors torchreid/torch.hub)."""
    torch_home = os.getenv("TORCH_HOME", os.path.join("~", ".cache", "torch"))
    cache = Path(os.path.expanduser(torch_home)) / "checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _download_imagenet_checkpoint(key: str, cache_dir: Optional[str] = None) -> Path:
    """Download (once) the ImageNet checkpoint for ``key`` and return its path.

    Uses ``gdown`` because the official weights are hosted on Google Drive
    (large-file confirmation tokens make a plain HTTP GET unreliable).
    """
    if key not in PRETRAINED_IMAGENET_IDS:
        raise KeyError(
            f"No ImageNet weights known for '{key}'. "
            f"Available: {sorted(PRETRAINED_IMAGENET_IDS)}"
        )
    cache = Path(cache_dir) if cache_dir else _default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dst = cache / f"{key}_imagenet.pth"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst

    try:
        import gdown  # local import: only needed when actually downloading
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Downloading ImageNet-pretrained OSNet weights requires `gdown`. "
            "Install it (`uv add gdown` or `pip install gdown`), or set "
            "model.pretrained_imagenet=false to train from scratch."
        ) from exc

    url = f"https://drive.google.com/uc?id={PRETRAINED_IMAGENET_IDS[key]}"
    gdown.download(url, str(dst), quiet=False)
    if not (dst.is_file() and dst.stat().st_size > 0):  # pragma: no cover
        raise RuntimeError(
            f"Download of ImageNet weights for '{key}' failed (empty file). "
            f"Check connectivity, or download manually to {dst}."
        )
    return dst


def load_imagenet_pretrained(
    model: "OSNet",
    key: str,
    cache_dir: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[int, int]:
    """Load ImageNet-pretrained backbone weights into ``model`` in place.

    Only tensors whose name AND shape match the model are copied (the BNNeck
    and the Re-ID classifier never match and stay freshly initialized). This
    mirrors torchreid's ``init_pretrained_weights`` behaviour and is safe to
    call on any width/feature_dim/num_classes combination.

    Returns ``(num_loaded, num_skipped)``.
    """
    path = _download_imagenet_checkpoint(key, cache_dir=cache_dir)
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    model_sd = model.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for k, v in state.items():
        name = k[7:] if k.startswith("module.") else k  # strip DDP prefix
        if name in model_sd and model_sd[name].shape == v.shape:
            matched[name] = v
        else:
            skipped.append(name)

    if not matched:
        warnings.warn(
            f"No ImageNet tensor matched the model for '{key}'. The architecture "
            f"may have diverged from the torchreid reference; training will "
            f"effectively start from scratch."
        )
    model_sd.update(matched)
    model.load_state_dict(model_sd)

    if verbose:
        logger.info(
            f"ImageNet init '{key}': loaded {len(matched)} tensor(s), "
            f"skipped {len(skipped)} (BNNeck + classifier are re-initialized)."
        )
    return len(matched), len(skipped)


# =============================================================================
# Basic building blocks
# =============================================================================

class IBN(nn.Module):
    """Instance-Batch Normalization on the channel axis.

    Splits the channel dimension in half: the first half is normalized with
    InstanceNorm (style/appearance invariance), the second half with BatchNorm
    (content discrimination). Pan et al., "Two at Once: Enhancing Learning and
    Generalization Capacities via IBN-Net" (ECCV 2018).
    """

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        half = num_channels // 2
        self.half = half
        self.IN = nn.InstanceNorm2d(half, affine=True)
        self.BN = nn.BatchNorm2d(num_channels - half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split = torch.split(x, [self.half, x.size(1) - self.half], dim=1)
        out1 = self.IN(split[0].contiguous())
        out2 = self.BN(split[1].contiguous())
        return torch.cat([out1, out2], dim=1)


class ConvLayer(nn.Module):
    """Conv + (BN or IBN) + ReLU. Used for the stem."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        use_ibn: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=False, groups=groups,
        )
        self.bn = IBN(out_channels) if use_ibn else nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    """1x1 Conv + BN + ReLU."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    """1x1 Conv + BN (no activation). Used for projection/identity paths."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """Lightweight 3x3 convolution: 1x1 (pointwise, linear) followed by 3x3
    depth-wise + BN + ReLU. This is the workhorse of OSBlocks — replaces
    standard 3x3 with ~9x fewer parameters.
    """

    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False, groups=out_c)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv2(self.conv1(x))))


# =============================================================================
# Aggregation Gate (channel-wise attention)
# =============================================================================

class ChannelGate(nn.Module):
    """Aggregation Gate: an SE-like channel attention used to fuse the four
    branches of an OSBlock. The same module is applied to each branch with
    its own input, so each branch is reweighted based on its own content.
    """

    def __init__(
        self,
        in_channels: int,
        num_gates: Optional[int] = None,
        reduction: int = 16,
        gate_activation: str = "sigmoid",
    ) -> None:
        super().__init__()
        num_gates = num_gates or in_channels
        reduced = max(in_channels // reduction, 1)

        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, reduced, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced, num_gates, 1, bias=True)

        if gate_activation == "sigmoid":
            self.gate_activation = nn.Sigmoid()
        elif gate_activation == "relu":
            self.gate_activation = nn.ReLU(inplace=True)
        elif gate_activation == "linear":
            self.gate_activation = nn.Identity()
        else:
            raise ValueError(f"Unknown gate_activation: {gate_activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.global_avgpool(x)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.gate_activation(y)
        return x * y


# =============================================================================
# OSBlock: Omni-Scale residual block
# =============================================================================

class OSBlock(nn.Module):
    """Omni-Scale residual block.

    Structure:
        x ── Conv1x1 ──┬── LightConv3x3                              ──┐
                       ├── LightConv3x3 → LightConv3x3                ─┤
                       ├── LightConv3x3 → LightConv3x3 → LightConv3x3 ─┤ + → AG → Conv1x1Linear ─┐
                       └── LightConv3x3 → LightConv3x3 → LightConv3x3 ─┘                          (sum) → ReLU
                                                          → LightConv3x3                          ↑
                                                                                    identity ────┘
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_ibn: bool = False,
        bottleneck_reduction: int = 4,
    ) -> None:
        super().__init__()
        mid = out_channels // bottleneck_reduction

        self.conv1 = Conv1x1(in_channels, mid)
        self.conv2a = LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
        )
        self.conv2c = nn.Sequential(
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
        )
        self.conv2d = nn.Sequential(
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
            LightConv3x3(mid, mid),
        )
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, out_channels)

        self.downsample: Optional[nn.Module] = None
        if in_channels != out_channels:
            self.downsample = Conv1x1Linear(in_channels, out_channels)

        self.IN: Optional[nn.Module] = nn.InstanceNorm2d(out_channels, affine=True) if use_ibn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)

        x1 = self.conv1(x)
        x2a = self.conv2a(x1)
        x2b = self.conv2b(x1)
        x2c = self.conv2c(x1)
        x2d = self.conv2d(x1)
        # Single AG applied per branch, then summed (unified aggregation).
        x2 = self.gate(x2a) + self.gate(x2b) + self.gate(x2c) + self.gate(x2d)
        x3 = self.conv3(x2)

        out = x3 + identity
        if self.IN is not None:
            out = self.IN(out)
        return F.relu(out, inplace=True)


# =============================================================================
# OSNet
# =============================================================================

class OSNet(nn.Module):
    """Omni-Scale Network for Re-Identification.

    Args:
        num_classes: number of identities in the training set (size of the
            classifier head). Set to 0 to skip the classifier entirely
            (inference-only build).
        blocks: list of block classes per stage. Defaults to 3 x OSBlock.
        layers: number of blocks per stage. Default (2, 2, 2).
        channels: channel counts at (stem, stage1, stage2, stage3).
        feature_dim: dimensionality of the embedding produced after the
            final FC. Setting it equal to the last channel count (e.g. 512)
            keeps full capacity; lowering it produces compact descriptors.
        loss: one of {"softmax", "triplet", "softmax_triplet"}. Drives what
            forward() returns during training.
        use_ibn: enable IBN in the stem and stages 1–2 for cross-domain
            robustness (left off in stage 3 to preserve discriminative power).
        last_stride: stride of the last stage. The original paper uses 1
            implicitly via the absence of the last avg-pool; we keep that
            behaviour for fidelity.
    """

    def __init__(
        self,
        num_classes: int = 1000,
        blocks: Optional[List[Type[nn.Module]]] = None,
        layers: Tuple[int, int, int] = (2, 2, 2),
        channels: Tuple[int, int, int, int] = (64, 256, 384, 512),
        feature_dim: int = 512,
        loss: str = "softmax_triplet",
        use_ibn: bool = False,
    ) -> None:
        super().__init__()

        if blocks is None:
            blocks = [OSBlock, OSBlock, OSBlock]
        assert len(blocks) == 3 and len(layers) == 3 and len(channels) == 4
        assert loss in {"softmax", "triplet", "softmax_triplet"}, f"Unknown loss: {loss}"

        self.loss = loss
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        # ── Stem ──────────────────────────────────────────────────────
        self.conv1 = ConvLayer(3, channels[0], kernel_size=7, stride=2, padding=3, use_ibn=use_ibn)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ── Stages ────────────────────────────────────────────────────
        # IBN only in early stages, not in the final one (standard pattern).
        self.conv2 = self._make_layer(blocks[0], layers[0], channels[0], channels[1], reduce_spatial=True, use_ibn=use_ibn)
        self.conv3 = self._make_layer(blocks[1], layers[1], channels[1], channels[2], reduce_spatial=True, use_ibn=use_ibn)
        self.conv4 = self._make_layer(blocks[2], layers[2], channels[2], channels[3], reduce_spatial=False, use_ibn=False)

        # ── Tail ──────────────────────────────────────────────────────
        self.conv5 = Conv1x1(channels[3], channels[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)

        # Optional FC reduction. If feature_dim == last channel, this is
        # effectively a learned dim-preserving projection, which still helps
        # because of its BatchNorm + ReLU.
        self.fc = self._build_fc(channels[3], feature_dim)

        # ── BNNeck (Bag of Tricks) ───────────────────────────────────
        # Embedding *before* the BN is used for triplet/metric loss.
        # Embedding *after* the BN is used for classification and inference.
        self.bnneck = nn.BatchNorm1d(feature_dim)
        self.bnneck.bias.requires_grad_(False)  # zero, non-trainable

        # ── Classifier head ──────────────────────────────────────────
        if num_classes > 0:
            self.classifier = nn.Linear(feature_dim, num_classes, bias=False)
        else:
            self.classifier = None

        self._init_params()

    # ----- builders ----------------------------------------------------

    @staticmethod
    def _make_layer(
        block: Type[nn.Module],
        n_blocks: int,
        in_c: int,
        out_c: int,
        reduce_spatial: bool,
        use_ibn: bool,
    ) -> nn.Sequential:
        layers: List[nn.Module] = [block(in_c, out_c, use_ibn=use_ibn)]
        for _ in range(1, n_blocks):
            layers.append(block(out_c, out_c, use_ibn=use_ibn))
        if reduce_spatial:
            layers.append(nn.Sequential(
                Conv1x1(out_c, out_c),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ))
        return nn.Sequential(*layers)

    @staticmethod
    def _build_fc(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )

    def _init_params(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ----- forward -----------------------------------------------------

    def feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Backbone forward pass — returns the last spatial feature map."""
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_feature_maps: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Inference returns the post-BNNeck embedding (B, feature_dim).
        Training returns according to ``self.loss``:
            - "softmax"          : logits of shape (B, num_classes)
            - "triplet"          : pre-BNNeck embedding (B, feature_dim)
            - "softmax_triplet"  : (logits, pre-BNNeck embedding)
        """
        fmaps = self.feature_maps(x)
        if return_feature_maps:
            return fmaps

        v = self.global_avgpool(fmaps).flatten(1)
        v = self.fc(v)                  # learned projection (B, feature_dim)
        feat_pre_bn = v                 # for triplet loss
        feat_post_bn = self.bnneck(v)   # for classification & inference

        if not self.training:
            return feat_post_bn

        if self.classifier is None:
            # No classifier: only metric embedding is meaningful at train time
            return feat_pre_bn

        logits = self.classifier(feat_post_bn)

        if self.loss == "softmax":
            return logits
        if self.loss == "triplet":
            return feat_pre_bn
        return logits, feat_pre_bn      # "softmax_triplet"


# =============================================================================
# Factory functions for the standard variants
# =============================================================================

def _build(channels: Tuple[int, int, int, int], **kwargs) -> OSNet:
    return OSNet(
        blocks=[OSBlock, OSBlock, OSBlock],
        layers=(2, 2, 2),
        channels=channels,
        **kwargs,
    )


def _maybe_load_imagenet(
    model: OSNet,
    key: str,
    pretrained: bool,
    pretrained_cache: Optional[str],
) -> OSNet:
    """Optionally initialize ``model`` from ImageNet weights, then return it."""
    if pretrained:
        load_imagenet_pretrained(model, key, cache_dir=pretrained_cache)
    return model


# def osnet_x1_0(num_classes: int = 1000, loss: str = "softmax_triplet", **kwargs) -> OSNet:
#     """Full-size OSNet (~2.2M params). Reference model."""
#     return _build((64, 256, 384, 512), num_classes=num_classes, loss=loss, **kwargs)


# def osnet_x0_75(num_classes: int = 1000, loss: str = "softmax_triplet", **kwargs) -> OSNet:
#     """0.75x width."""
#     return _build((48, 192, 288, 384), num_classes=num_classes, loss=loss, feature_dim=384, **kwargs)


# def osnet_x0_5(num_classes: int = 1000, loss: str = "softmax_triplet", **kwargs) -> OSNet:
#     """0.5x width — good speed/accuracy trade-off for DeepSORT."""
#     return _build((32, 128, 192, 256), num_classes=num_classes, loss=loss, feature_dim=256, **kwargs)


# def osnet_x0_25(num_classes: int = 1000, loss: str = "softmax_triplet", **kwargs) -> OSNet:
#     """0.25x width — smallest, suitable for edge devices."""
#     return _build((16, 64, 96, 128), num_classes=num_classes, loss=loss, feature_dim=128, **kwargs)


# def osnet_ibn_x1_0(num_classes: int = 1000, loss: str = "softmax_triplet", **kwargs) -> OSNet:
#     """OSNet with IBN for cross-domain Re-ID."""
#     return _build((64, 256, 384, 512), num_classes=num_classes, loss=loss, use_ibn=True, **kwargs)


# Each factory accepts ``pretrained`` (load ImageNet backbone weights) and an
# optional ``pretrained_cache`` directory. ``pretrained`` is applied AFTER the
# random init, so only matching backbone tensors are overwritten.

def osnet_x1_0(
    num_classes: int = 1000,
    loss: str = "softmax_triplet",
    pretrained: bool = False,
    pretrained_cache: Optional[str] = None,
    **kwargs,
) -> OSNet:
    """Full-size OSNet (~2.2M params). Reference model."""
    model = _build((64, 256, 384, 512), num_classes=num_classes, loss=loss, **kwargs)
    return _maybe_load_imagenet(model, "osnet_x1_0", pretrained, pretrained_cache)


def osnet_x0_75(
    num_classes: int = 1000,
    loss: str = "softmax_triplet",
    pretrained: bool = False,
    pretrained_cache: Optional[str] = None,
    **kwargs,
) -> OSNet:
    """0.75x width."""
    kwargs.setdefault("feature_dim", 384)
    model = _build((48, 192, 288, 384), num_classes=num_classes, loss=loss, **kwargs)
    return _maybe_load_imagenet(model, "osnet_x0_75", pretrained, pretrained_cache)


def osnet_x0_5(
    num_classes: int = 1000,
    loss: str = "softmax_triplet",
    pretrained: bool = False,
    pretrained_cache: Optional[str] = None,
    **kwargs,
) -> OSNet:
    """0.5x width — good speed/accuracy trade-off for DeepSORT."""
    kwargs.setdefault("feature_dim", 256)
    model = _build((32, 128, 192, 256), num_classes=num_classes, loss=loss, **kwargs)
    return _maybe_load_imagenet(model, "osnet_x0_5", pretrained, pretrained_cache)


def osnet_x0_25(
    num_classes: int = 1000,
    loss: str = "softmax_triplet",
    pretrained: bool = False,
    pretrained_cache: Optional[str] = None,
    **kwargs,
) -> OSNet:
    """0.25x width — smallest, suitable for edge devices."""
    kwargs.setdefault("feature_dim", 128)
    model = _build((16, 64, 96, 128), num_classes=num_classes, loss=loss, **kwargs)
    return _maybe_load_imagenet(model, "osnet_x0_25", pretrained, pretrained_cache)


def osnet_ibn_x1_0(
    num_classes: int = 1000,
    loss: str = "softmax_triplet",
    pretrained: bool = False,
    pretrained_cache: Optional[str] = None,
    **kwargs,
) -> OSNet:
    """OSNet with IBN for cross-domain Re-ID."""
    kwargs["use_ibn"] = True   # hardcoded: the function name implies IBN
    model = _build((64, 256, 384, 512), num_classes=num_classes, loss=loss, **kwargs)
    return _maybe_load_imagenet(model, "osnet_ibn_x1_0", pretrained, pretrained_cache)

# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    # Quick sanity check: forward pass, output shapes, parameter count.
    torch.manual_seed(0)
    dummy = torch.randn(4, 3, 256, 128)

    model = osnet_x1_0(num_classes=751, loss="softmax_triplet")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"osnet_x1_0 parameters: {n_params:.2f}M")

    # Training mode
    model.train()
    logits, feats = model(dummy)
    print(f"[train] logits: {tuple(logits.shape)}  features: {tuple(feats.shape)}")
    assert logits.shape == (4, 751)
    assert feats.shape == (4, 512)

    # Eval mode
    model.eval()
    with torch.no_grad():
        emb = model(dummy)
    print(f"[eval]  embedding: {tuple(emb.shape)}")
    assert emb.shape == (4, 512)
    print("OSNet OK.")
