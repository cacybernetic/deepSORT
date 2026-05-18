"""Learning rate schedulers for Re-ID training.

Both schedulers below add a linear warmup phase before the main decay,
which is essential when combining cross-entropy with triplet loss:
without warmup, the triplet loss explodes in the first epochs because
the embedding space is not yet structured, and batch-hard mining picks
spurious "hardest" pairs.

Schedulers are *epoch-based*: call ``scheduler.step()`` once at the end
of each epoch. Both store ``base_lrs`` per parameter group, so they work
correctly with the multi-group optimizers from ``optimizers.py``.
"""
from __future__ import annotations

import math
from typing import List, Sequence

from torch.optim.lr_scheduler import LRScheduler
from torch.optim.optimizer import Optimizer


__all__ = [
    "WarmupMultiStepLR",
    "WarmupCosineLR",
    "build_scheduler",
]


def _warmup_factor(current_epoch: int, warmup_epochs: int, warmup_start_factor: float) -> float:
    """Linear interpolation from ``warmup_start_factor`` (at epoch 0)
    toward 1.0 (at epoch ``warmup_epochs``).
    """
    if warmup_epochs <= 0:
        return 1.0
    alpha = min(current_epoch / warmup_epochs, 1.0)
    return warmup_start_factor * (1.0 - alpha) + alpha


# =============================================================================
# Warmup + Multi-step
# =============================================================================

class WarmupMultiStepLR(LRScheduler):
    """Linear warmup followed by multi-step decay.

    Standard Bag-of-Tricks recipe for Re-ID:
        - Warmup for the first 10 epochs (factor 0.01 -> 1.0).
        - Multiply LR by ``gamma`` at each milestone.

    Args:
        optimizer: optimizer to schedule.
        milestones: epochs at which LR is multiplied by ``gamma``. Must be
            sorted and strictly greater than ``warmup_epochs``.
        gamma: multiplicative decay at each milestone. Standard: ``0.1``.
        warmup_epochs: length of the linear warmup phase.
        warmup_start_factor: LR multiplier at epoch 0 (e.g., ``0.01`` means
            the first epoch uses ``0.01 * base_lr``).
        last_epoch: index of the last epoch when resuming. ``-1`` to start fresh.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        milestones: Sequence[int],
        gamma: float = 0.1,
        warmup_epochs: int = 10,
        warmup_start_factor: float = 0.01,
        last_epoch: int = -1,
    ) -> None:
        milestones = list(milestones)
        if milestones != sorted(milestones):
            raise ValueError(f"milestones must be sorted, got {milestones}")
        if milestones and milestones[0] <= warmup_epochs:
            raise ValueError(
                f"First milestone ({milestones[0]}) must be > warmup_epochs ({warmup_epochs})"
            )
        if not 0.0 < warmup_start_factor <= 1.0:
            raise ValueError(f"warmup_start_factor must be in (0, 1], got {warmup_start_factor}")
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")

        self.milestones = milestones
        self.gamma = gamma
        self.warmup_epochs = warmup_epochs
        self.warmup_start_factor = warmup_start_factor
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> List[float]:
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            factor = _warmup_factor(epoch, self.warmup_epochs, self.warmup_start_factor)
        else:
            factor = 1.0
            for milestone in self.milestones:
                if epoch >= milestone:
                    factor *= self.gamma
        return [base_lr * factor for base_lr in self.base_lrs]


# =============================================================================
# Warmup + Cosine
# =============================================================================

class WarmupCosineLR(LRScheduler):
    """Linear warmup followed by cosine annealing to ``eta_min``.

    The cosine portion goes from the end of warmup (epoch=warmup_epochs)
    down to ``eta_min`` at epoch ``total_epochs``.

    Args:
        optimizer: optimizer to schedule.
        total_epochs: total number of training epochs (warmup included).
        warmup_epochs: length of the linear warmup phase.
        warmup_start_factor: LR multiplier at epoch 0.
        eta_min: minimum LR reached at the end of training. Default ``0.0``.
        last_epoch: index of the last epoch when resuming.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        total_epochs: int,
        warmup_epochs: int = 10,
        warmup_start_factor: float = 0.01,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if total_epochs <= warmup_epochs:
            raise ValueError(
                f"total_epochs ({total_epochs}) must be > warmup_epochs ({warmup_epochs})"
            )
        if not 0.0 < warmup_start_factor <= 1.0:
            raise ValueError(f"warmup_start_factor must be in (0, 1], got {warmup_start_factor}")
        if eta_min < 0:
            raise ValueError(f"eta_min must be >= 0, got {eta_min}")

        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.warmup_start_factor = warmup_start_factor
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> List[float]:
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            factor = _warmup_factor(epoch, self.warmup_epochs, self.warmup_start_factor)
            return [base_lr * factor for base_lr in self.base_lrs]

        # Cosine annealing from end of warmup to total_epochs
        progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.eta_min + (base_lr - self.eta_min) * cosine for base_lr in self.base_lrs]


# =============================================================================
# Factory
# =============================================================================

def build_scheduler(
    optimizer: Optimizer,
    name: str = "warmup_multi_step",
    **kwargs,
) -> LRScheduler:
    """Build a scheduler by name.

    Args:
        optimizer: optimizer to schedule.
        name: one of ``'warmup_multi_step'`` or ``'warmup_cosine'``.
        **kwargs: forwarded to the scheduler constructor.
    """
    name = name.lower()
    if name in ("warmup_multi_step", "multi_step"):
        return WarmupMultiStepLR(optimizer, **kwargs)
    if name in ("warmup_cosine", "cosine"):
        return WarmupCosineLR(optimizer, **kwargs)
    raise ValueError(
        f"Unknown scheduler: '{name}'. Choose 'warmup_multi_step' or 'warmup_cosine'."
    )


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    import torch
    import torch.nn as nn

    model = nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.Linear(16, 10))
    optimizer = torch.optim.Adam(model.parameters(), lr=3.5e-4)

    # Multi-step
    print("=== WarmupMultiStepLR ===")
    sched = WarmupMultiStepLR(optimizer, milestones=[40, 70],
                              warmup_epochs=10, warmup_start_factor=0.01)
    for epoch in range(80):
        lr = optimizer.param_groups[0]["lr"]
        if epoch in (0, 1, 5, 9, 10, 11, 39, 40, 41, 69, 70, 71, 79):
            print(f"  Epoch {epoch:3d}: lr = {lr:.3e}")
        optimizer.step()       # would normally call .step on real loss
        sched.step()

    # Cosine
    print("\n=== WarmupCosineLR ===")
    optimizer = torch.optim.Adam(model.parameters(), lr=3.5e-4)
    sched = WarmupCosineLR(optimizer, total_epochs=120, warmup_epochs=10,
                           warmup_start_factor=0.01, eta_min=1e-7)
    for epoch in range(120):
        lr = optimizer.param_groups[0]["lr"]
        if epoch in (0, 5, 9, 10, 30, 60, 90, 119):
            print(f"  Epoch {epoch:3d}: lr = {lr:.3e}")
        optimizer.step()
        sched.step()

    print("Schedulers OK.")
