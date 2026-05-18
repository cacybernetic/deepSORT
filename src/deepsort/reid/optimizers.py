"""Optimizer builders with proper parameter grouping for Re-ID training.

Implements three layered concerns:

    1. NO WEIGHT DECAY on BN/IN/LN and biases — applying L2 to BN's
       gamma/beta interferes with the normalization and hurts
       convergence. Same for biases (the L2 prior toward 0 has no
       theoretical justification on offsets).

    2. LAYER FREEZING via glob patterns on parameter names. Used during
       fine-tuning to keep the backbone fixed while only the head trains.
       Setting requires_grad=False is enough — frozen tensors will be
       skipped here when building groups and never receive gradients.

    3. PER-LAYER LEARNING RATE MULTIPLIERS via glob patterns. The classic
       discriminative learning rate trick: backbone gets a low LR
       (preserves pretrained knowledge), head gets the full LR (learns
       the new task fast). Layers matching no pattern get the base LR.

Parameter groups are dispatched on the cartesian product
(lr_multiplier, weight_decay): each unique combination becomes a group.
That guarantees torch.optim treats them consistently, and the per-group
LR is mutated correctly by epoch-based schedulers (each group's
base_lr in the scheduler comes from the optimizer at construction).
"""
from __future__ import annotations

from fnmatch import fnmatch
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from loguru import logger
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


def _name_to_module_type_map(model: nn.Module) -> Dict[str, type]:
    """Map each fully-qualified parameter name to its owning module type.

    Why we do this: ``model.named_parameters()`` only exposes the
    parameter name — but to know whether a parameter belongs to a
    BatchNorm (and thus deserves no weight decay), we need its module's
    type. Walking ``model.named_modules()`` and inspecting
    ``module.named_parameters(recurse=False)`` (the parameters DIRECTLY
    owned by that module, not its children) gives us this mapping
    without double-counting.
    """
    mapping: Dict[str, type] = {}
    for mod_name, module in model.named_modules():
        for pname, _ in module.named_parameters(recurse=False):
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            mapping[full_name] = type(module)
    return mapping


def _apply_freezing(model: nn.Module, frozen_patterns: List[str]) -> int:
    """Set ``requires_grad=False`` on every parameter whose name matches a pattern.

    Patterns are glob-style (``fnmatch``), e.g. ``conv1.*`` matches
    ``conv1.conv.weight`` and ``conv1.bn.weight``. The earliest matching
    pattern wins (though for freezing the order doesn't change the
    outcome, since freezing is idempotent).

    Returns the number of frozen parameters (for logging).
    """
    if not frozen_patterns:
        return 0
    n_frozen = 0
    for name, param in model.named_parameters():
        if any(fnmatch(name, pat) for pat in frozen_patterns):
            if param.requires_grad:
                n_frozen += param.numel()
            param.requires_grad = False
    return n_frozen


def _lr_multiplier_for(name: str, multipliers: Optional[Dict[str, float]]) -> float:
    """Return the LR multiplier for a given parameter name.

    Iterates dict insertion order, so the user controls priority by the
    order they declare patterns in the YAML. The first match wins. Use
    ``"*"`` at the end as a catch-all if you want to set a non-1.0
    default.
    """
    if not multipliers:
        return 1.0
    for pattern, mult in multipliers.items():
        if fnmatch(name, pattern):
            return float(mult)
    return 1.0


def build_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    no_decay_on_norm_and_bias: bool = True,
    layer_lr_multipliers: Optional[Dict[str, float]] = None,
    frozen_patterns: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Build optimizer parameter groups with freezing + per-layer LR support.

    Returns a list of dicts compatible with ``torch.optim.*``::

        [
            {"params": [...], "lr": ..., "weight_decay": ..., "lr_mult": ...},
            ...
        ]

    A separate group is created for each unique ``(lr_mult, weight_decay)``
    combination, so the LR scheduler will scale them independently.

    Args:
        model: the network to optimize.
        base_lr: base learning rate (each group ends up at ``base_lr * lr_mult``).
        weight_decay: L2 coefficient applied to parameters that aren't
            no-decay (norms, biases).
        no_decay_on_norm_and_bias: see module docstring. Keep True for Re-ID.
        layer_lr_multipliers: dict ``{glob_pattern: float}`` of per-layer
            LR multipliers. Example for fine-tuning::

                {
                    "conv1.*":     0.1,
                    "conv2.*":     0.1,
                    "conv3.*":     0.1,
                    "fc.*":        1.0,
                    "classifier.*": 10.0,
                }

        frozen_patterns: list of glob patterns. Parameters matching any
            pattern have ``requires_grad`` set to False BEFORE grouping,
            so they never appear in the optimizer.
    """
    # Phase 1: freezing (mutates `requires_grad` in place on the model)
    n_frozen = _apply_freezing(model, frozen_patterns or [])
    if n_frozen > 0:
        logger.info(f"Froze {n_frozen / 1e6:.3f}M parameters "
                    f"({len(frozen_patterns)} pattern(s))")

    # Phase 2: build name -> module_type map for accurate no-decay decisions
    name_to_module_type = _name_to_module_type_map(model)

    # Phase 3: bin every (still-trainable) parameter into the correct group
    groups_dict: Dict[Tuple[float, float], Dict[str, Any]] = {}
    n_kept = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        n_kept += param.numel()

        # Determine weight_decay for this parameter
        module_type = name_to_module_type.get(name)
        is_norm = module_type is not None and issubclass(module_type, _NO_DECAY_MODULE_TYPES)
        is_bias = name.endswith(".bias") or name == "bias"
        wd = 0.0 if (no_decay_on_norm_and_bias and (is_norm or is_bias)) else weight_decay

        # Determine LR multiplier
        lr_mult = _lr_multiplier_for(name, layer_lr_multipliers)

        # Bin into the appropriate group
        key = (lr_mult, wd)
        if key not in groups_dict:
            groups_dict[key] = {
                "params": [],
                "lr": base_lr * lr_mult,
                "weight_decay": wd,
                "lr_mult": lr_mult,           # custom field, preserved by torch.optim
            }
        groups_dict[key]["params"].append(param)

    if not groups_dict:
        raise RuntimeError(
            "No trainable parameters left! Check your `frozen_patterns`."
        )

    logger.info(f"Trainable parameters: {n_kept / 1e6:.3f}M across "
                f"{len(groups_dict)} optimizer group(s)")
    return list(groups_dict.values())


def build_optimizer(
    model: nn.Module,
    name: str = "adam",
    lr: float = 3.5e-4,
    weight_decay: float = 5e-4,
    momentum: float = 0.9,
    nesterov: bool = True,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    no_decay_on_norm_and_bias: bool = True,
    layer_lr_multipliers: Optional[Dict[str, float]] = None,
    frozen_patterns: Optional[List[str]] = None,
) -> Optimizer:
    """Factory returning a PyTorch optimizer with proper parameter grouping.

    All the fine-grained logic (no-decay, freezing, per-layer LR) is
    delegated to ``build_param_groups``. This function just dispatches
    to the right ``torch.optim`` class with the grouped parameters.
    """
    groups = build_param_groups(
        model,
        base_lr=lr,
        weight_decay=weight_decay,
        no_decay_on_norm_and_bias=no_decay_on_norm_and_bias,
        layer_lr_multipliers=layer_lr_multipliers,
        frozen_patterns=frozen_patterns,
    )

    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=betas, eps=eps)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=nesterov)
    raise ValueError(f"Unknown optimizer: '{name}'. Choose 'adam', 'adamw' or 'sgd'.")
