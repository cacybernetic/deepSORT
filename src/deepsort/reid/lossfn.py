"""Loss functions for Re-Identification training.

This module follows the "Bag of Tricks for Person Re-Identification" recipe
(Luo et al., 2019) which combines:

    - Cross-entropy with label smoothing on the post-BNNeck features
    - Triplet loss with batch-hard mining on the pre-BNNeck features

The two losses cooperate thanks to the BNNeck (cf. ``models/osnet.py``): the
batch-norm layer that sits between them decouples their gradient flows, which
is what makes the combo train stably.

Typical usage in a training loop:

    criterion = ReIDLoss(num_classes=751, margin=0.3, epsilon=0.1)
    logits, features = model(images)           # model with loss='softmax_triplet'
    loss, logs = criterion(logits, features, labels)
    loss.backward()

References:
    - Luo et al., "Bag of Tricks and A Strong Baseline for Deep Person
      Re-Identification", CVPRW 2019.
    - Hermans et al., "In Defense of the Triplet Loss for Person
      Re-Identification", arXiv 2017.
    - Szegedy et al., "Rethinking the Inception Architecture for Computer
      Vision" (label smoothing), CVPR 2016.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "CrossEntropyLabelSmooth",
    "TripletLoss",
    "ReIDLoss",
    "pairwise_euclidean_distance",
    "pairwise_cosine_distance",
]


# =============================================================================
# Distance helpers
# =============================================================================

def pairwise_euclidean_distance(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute the pairwise Euclidean distance matrix in a gradient-safe way.

    Equivalent to ``torch.cdist(x, x, p=2)`` but adds a small ``eps`` before
    the square root to avoid NaN gradients at distance zero (which happens
    on the diagonal, and randomly when two embeddings collapse).

    Args:
        x: tensor of shape ``(N, D)``.
        eps: small positive constant clamped before sqrt.

    Returns:
        Tensor of shape ``(N, N)`` of pairwise Euclidean distances.
    """
    # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 * x_i . x_j
    sq = (x ** 2).sum(dim=1, keepdim=True)          # (N, 1)
    dist_sq = sq + sq.t() - 2.0 * x @ x.t()         # (N, N)
    dist_sq = dist_sq.clamp(min=eps)                # safety for sqrt grad
    return dist_sq.sqrt()


def pairwise_cosine_distance(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute the pairwise cosine distance matrix (1 - cosine similarity).

    Output lies in ``[0, 2]``. Used for triplet loss when features are
    L2-normalized or when one explicitly wants angular comparison.
    """
    x_norm = F.normalize(x, p=2, dim=1, eps=eps)
    sim = x_norm @ x_norm.t()
    return 1.0 - sim


# =============================================================================
# Cross-entropy with label smoothing
# =============================================================================

class CrossEntropyLabelSmooth(nn.Module):
    """Cross-entropy with label smoothing regularizer.

    Replaces the one-hot target with a soft distribution:

        q'(k) = (1 - eps)            if k == y
              + eps / num_classes    for all k

    so that ``q'(y) = 1 - eps + eps/K`` and ``q'(k != y) = eps/K``.
    This is the Inception-v3 / Bag-of-Tricks formulation; PyTorch's built-in
    ``label_smoothing`` argument uses ``eps/K`` on the other classes too and
    redistributes from the target, which is mathematically identical here.

    Args:
        num_classes: number of identities (output dimension of the classifier).
        epsilon: smoothing factor in ``[0, 1)``. Standard value is ``0.1``.
        reduction: ``'mean'`` (default) or ``'sum'``.
    """

    def __init__(self, num_classes: int, epsilon: float = 0.1, reduction: str = "mean") -> None:
        super().__init__()
        if not 0.0 <= epsilon < 1.0:
            raise ValueError(f"epsilon must be in [0, 1), got {epsilon}")
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction}")
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.reduction = reduction
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: ``(B, num_classes)`` raw scores from the classifier.
            targets: ``(B,)`` long tensor of class indices.
        """
        log_probs = self.log_softmax(logits)
        with torch.no_grad():
            # Build the smoothed target distribution
            true_dist = torch.zeros_like(log_probs)
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0)
            true_dist = (1.0 - self.epsilon) * true_dist + self.epsilon / self.num_classes

        # Cross-entropy = - sum_k q(k) * log p(k)
        loss = -(true_dist * log_probs).sum(dim=1)
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


# =============================================================================
# Triplet loss with batch-hard mining
# =============================================================================

class TripletLoss(nn.Module):
    """Triplet loss with online batch-hard mining (Hermans et al., 2017).

    For each anchor in the batch:

        d_ap = max_{p : y_p = y_a, p != a}  d(a, p)   # hardest positive
        d_an = min_{n : y_n != y_a}         d(a, n)   # hardest negative

    Loss per anchor:
        - hard margin :  max(0, d_ap - d_an + margin)
        - soft margin :  log(1 + exp(d_ap - d_an))    # margin-free variant

    Batch composition matters: this loss is only meaningful when the batch
    follows PK-sampling (P identities x K samples each). With K=1, no
    positive exists and the anchor is dropped.

    Args:
        margin: positive scalar. ``0.3`` is standard for Re-ID. Ignored if
            ``soft_margin=True``.
        distance: ``'euclidean'`` (default) or ``'cosine'``.
        soft_margin: use the margin-free softplus variant. Slightly slower
            to converge but no hyper-parameter to tune.
        normalize_features: L2-normalize the embeddings before computing
            distances. Should be ``False`` for the Bag-of-Tricks setup
            (pre-BNNeck features are not normalized).
    """

    def __init__(
        self,
        margin: float = 0.3,
        distance: str = "euclidean",
        soft_margin: bool = False,
        normalize_features: bool = False,
    ) -> None:
        super().__init__()
        if distance not in {"euclidean", "cosine"}:
            raise ValueError(f"distance must be 'euclidean' or 'cosine', got {distance}")
        if margin <= 0 and not soft_margin:
            raise ValueError(f"margin must be > 0 (or use soft_margin=True), got {margin}")

        self.margin = margin
        self.distance = distance
        self.soft_margin = soft_margin
        self.normalize_features = normalize_features

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            embeddings: ``(B, D)`` feature tensor. For BNNeck-trained models,
                pass the *pre-BN* features.
            labels: ``(B,)`` long tensor of identity labels.

        Returns:
            loss: scalar tensor.
            stats: dict with diagnostic tensors (hardest pos/neg distances
                and the fraction of active triplets) — useful for logging.
        """
        if embeddings.dim() != 2:
            raise ValueError(f"embeddings must be 2-D, got shape {tuple(embeddings.shape)}")
        if embeddings.size(0) != labels.size(0):
            raise ValueError("batch size mismatch between embeddings and labels")

        if self.normalize_features:
            embeddings = F.normalize(embeddings, p=2, dim=1)

        # Pairwise distance matrix
        if self.distance == "euclidean":
            dist = pairwise_euclidean_distance(embeddings)
        else:
            dist = pairwise_cosine_distance(embeddings)

        n = embeddings.size(0)
        device = embeddings.device

        # Build positive / negative masks
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)           # (N, N)
        eye = torch.eye(n, dtype=torch.bool, device=device)
        mask_pos = labels_eq & ~eye                                       # same label, not self
        mask_neg = ~labels_eq                                             # different label

        # Anchors that have at least one positive AND one negative are valid
        valid = mask_pos.any(dim=1) & mask_neg.any(dim=1)
        if not valid.any():
            # Degenerate batch (e.g., all same class or all distinct classes).
            # Return 0 with a grad path to keep the optimizer happy.
            zero = embeddings.sum() * 0.0
            return zero, {
                "dist_ap": torch.zeros(0, device=device),
                "dist_an": torch.zeros(0, device=device),
                "active_triplets": torch.tensor(0.0, device=device),
                "n_valid_anchors": torch.tensor(0.0, device=device),
            }

        # Hardest positive: max distance among same-label samples
        #   We replace invalid entries with -inf so they cannot win the max.
        dist_pos = dist.masked_fill(~mask_pos, float("-inf"))
        dist_ap = dist_pos.max(dim=1).values                              # (N,)

        # Hardest negative: min distance among different-label samples
        dist_neg = dist.masked_fill(~mask_neg, float("inf"))
        dist_an = dist_neg.min(dim=1).values                              # (N,)

        # Keep only valid anchors
        dist_ap = dist_ap[valid]
        dist_an = dist_an[valid]

        # Loss
        if self.soft_margin:
            # softplus(d_ap - d_an) = log(1 + exp(d_ap - d_an))
            loss = F.softplus(dist_ap - dist_an).mean()
        else:
            loss = F.relu(dist_ap - dist_an + self.margin).mean()

        # Diagnostics
        with torch.no_grad():
            margin_eff = self.margin if not self.soft_margin else 0.0
            active = (dist_ap - dist_an + margin_eff > 0).float().mean()

        stats = {
            "dist_ap": dist_ap.detach(),
            "dist_an": dist_an.detach(),
            "active_triplets": active.detach(),
            "n_valid_anchors": torch.tensor(float(valid.sum().item()), device=device),
        }
        return loss, stats


# =============================================================================
# Combined wrapper
# =============================================================================

class ReIDLoss(nn.Module):
    """Composite Re-ID loss: weighted sum of label-smoothed CE and triplet.

    This is the loss that pairs with ``OSNet(loss='softmax_triplet')``: the
    model returns ``(logits, features)``, this wrapper consumes both.

    Args:
        num_classes: number of identities.
        margin: triplet margin (ignored if ``soft_margin=True``).
        epsilon: label smoothing factor for the cross-entropy.
        ce_weight: scalar coefficient on the cross-entropy term.
        triplet_weight: scalar coefficient on the triplet term.
        use_label_smooth: if False, use plain ``nn.CrossEntropyLoss``.
        triplet_distance: ``'euclidean'`` or ``'cosine'``.
        soft_margin: pass-through to the triplet loss.
        normalize_triplet_features: pass-through to the triplet loss.
    """

    def __init__(
        self,
        num_classes: int,
        margin: float = 0.3,
        epsilon: float = 0.1,
        ce_weight: float = 1.0,
        triplet_weight: float = 1.0,
        use_label_smooth: bool = True,
        triplet_distance: str = "euclidean",
        soft_margin: bool = False,
        normalize_triplet_features: bool = False,
    ) -> None:
        super().__init__()
        if use_label_smooth:
            self.ce: nn.Module = CrossEntropyLabelSmooth(num_classes, epsilon=epsilon)
        else:
            self.ce = nn.CrossEntropyLoss()
        self.triplet = TripletLoss(
            margin=margin,
            distance=triplet_distance,
            soft_margin=soft_margin,
            normalize_features=normalize_triplet_features,
        )
        self.ce_weight = float(ce_weight)
        self.triplet_weight = float(triplet_weight)

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            logits: ``(B, num_classes)`` classifier output (post-BNNeck).
            features: ``(B, D)`` metric embedding (pre-BNNeck).
            labels: ``(B,)`` identity labels.

        Returns:
            total_loss: scalar tensor to backprop.
            logs: dict of python floats for logging (loss, components,
                hardest-pos/neg means, active-triplet fraction).
        """
        loss_ce = self.ce(logits, labels)
        loss_tri, tri_stats = self.triplet(features, labels)

        total = self.ce_weight * loss_ce + self.triplet_weight * loss_tri

        logs: Dict[str, float] = {
            "loss": float(total.detach().item()),
            "loss_ce": float(loss_ce.detach().item()),
            "loss_triplet": float(loss_tri.detach().item()),
            "active_triplets": float(tri_stats["active_triplets"].item()),
            "n_valid_anchors": float(tri_stats["n_valid_anchors"].item()),
        }
        if tri_stats["dist_ap"].numel() > 0:
            logs["dist_ap_mean"] = float(tri_stats["dist_ap"].mean().item())
            logs["dist_an_mean"] = float(tri_stats["dist_an"].mean().item())
            logs["dist_gap_mean"] = logs["dist_an_mean"] - logs["dist_ap_mean"]
        return total, logs


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)

    # Simulate a PK batch: P=4 identities, K=4 samples each => batch=16
    P, K, D, N_CLS = 4, 4, 512, 751
    labels = torch.arange(P).repeat_interleave(K)         # [0,0,0,0,1,1,...,3]
    logits = torch.randn(P * K, N_CLS, requires_grad=True)
    features = torch.randn(P * K, D, requires_grad=True)

    # Cross-entropy with label smoothing
    ce = CrossEntropyLabelSmooth(N_CLS, epsilon=0.1)
    print(f"CE label-smooth: {ce(logits, labels).item():.4f}")

    # Triplet batch-hard
    triplet = TripletLoss(margin=0.3)
    tri_loss, tri_stats = triplet(features, labels)
    print(f"Triplet:         {tri_loss.item():.4f}  "
          f"d_ap={tri_stats['dist_ap'].mean().item():.3f}  "
          f"d_an={tri_stats['dist_an'].mean().item():.3f}  "
          f"active={tri_stats['active_triplets'].item():.2%}")

    # Combined wrapper
    criterion = ReIDLoss(num_classes=N_CLS, margin=0.3, epsilon=0.1)
    total, logs = criterion(logits, features, labels)
    print(f"Combined:        {total.item():.4f}")
    for k, v in logs.items():
        print(f"  {k:>18s} = {v:.4f}")

    # Backprop check — must run without errors
    total.backward()
    print("Backward OK.")
