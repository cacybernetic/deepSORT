"""Optimizer builders with proper parameter grouping for Re-ID training.

Key design choices:
    - BatchNorm / LayerNorm / InstanceNorm parameters are NOT weight-decayed.
      Applying L2 regularization to BN's gamma/beta interferes with the
      normalization and degrades convergence.
    - Biases are NOT weight-decayed either. L2 on biases pushes them toward
      zero with no theoretical justification and only adds noise.
    - Param groups are detected by *module type*, not by parameter name,
      which is robust to renaming the model's layers.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim.optimizer import Optimizer


__all__ = [
    "build_param_groups",
    "build_optimizer",
]


# Modules whose parameters must not receive weight decay
_NO_DECAY_MODULE_TYPES = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    nn.LayerNorm, nn.GroupNorm,
)


def build_param_groups(
    model: nn.Module,
    weight_decay: float,
    no_decay_on_norm_and_bias: bool = True,
) -> List[Dict]:
    """Split model parameters into weight-decay and no-weight-decay groups.

    Args:
        model: the network whose parameters we are grouping.
        weight_decay: L2 coefficient applied to the "decay" group. Standard
            value for Re-ID is ``5e-4``.
        no_decay_on_norm_and_bias: if True, exclude BN/LN/IN parameters and
            all biases from weight decay. Strongly recommended.

    Returns:
        A list of two dicts ready to be passed to a PyTorch optimizer.
    """
    if not no_decay_on_norm_and_bias:
        return [{
            "params": [p for p in model.parameters() if p.requires_grad],
            "weight_decay": weight_decay,
        }]

    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []

    # Walk modules and inspect only their *direct* parameters so each
    # parameter is visited exactly once.
    seen_ids: set = set()
    for module in model.modules():
        is_norm = isinstance(module, _NO_DECAY_MODULE_TYPES)
        for pname, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            if id(param) in seen_ids:
                continue
            seen_ids.add(id(param))

            if is_norm or pname == "bias":
                no_decay.append(param)
            else:
                decay.append(param)

    groups: List[Dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_optimizer(
    model: nn.Module,
    name: str = "adam",
    lr: float = 3.5e-4,
    weight_decay: float = 5e-4,
    momentum: float = 0.9,
    nesterov: bool = True,
    betas: tuple = (0.9, 0.999),
    eps: float = 1e-8,
    no_decay_on_norm_and_bias: bool = True,
) -> Optimizer:
    """Factory returning a PyTorch optimizer with proper param grouping.

    Args:
        model: network to optimize.
        name: one of ``'adam'``, ``'adamw'``, ``'sgd'``.
        lr: base learning rate.
            - Adam/AdamW: ``3.5e-4`` is the BoT default.
            - SGD: use ``0.01`` (or ``0.05`` with longer warmup).
        weight_decay: L2 coefficient. Standard: ``5e-4``.
        momentum: SGD momentum (unused for Adam variants).
        nesterov: enable Nesterov momentum for SGD.
        betas, eps: Adam/AdamW hyper-parameters.
        no_decay_on_norm_and_bias: see ``build_param_groups``.

    Returns:
        A configured optimizer instance.
    """
    groups = build_param_groups(model, weight_decay, no_decay_on_norm_and_bias)
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=betas, eps=eps)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=nesterov)
    raise ValueError(f"Unknown optimizer: '{name}'. Choose 'adam', 'adamw' or 'sgd'.")


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    from deepsort.reid.models.osnet import osnet_x1_0

    model = osnet_x1_0(num_classes=751)
    optimizer = build_optimizer(model, name="adam", lr=3.5e-4, weight_decay=5e-4)

    n_decay = sum(p.numel() for p in optimizer.param_groups[0]["params"])
    n_no_decay = sum(p.numel() for p in optimizer.param_groups[1]["params"])
    print(f"Group 0 (weight decay={optimizer.param_groups[0]['weight_decay']}): "
          f"{n_decay / 1e6:.2f}M params")
    print(f"Group 1 (weight decay={optimizer.param_groups[1]['weight_decay']}): "
          f"{n_no_decay / 1e6:.2f}M params")
    print("build_optimizer OK.")
