"""Re-Identification evaluation metrics.

Implements the standard Market-1501 evaluation protocol:

    1. Extract embeddings for query and gallery sets.
    2. Compute a Q x G distance matrix (cosine on L2-normalized features
       by default — same as DeepSORT uses at inference time).
    3. For each query, rank gallery items by ascending distance.
    4. If camera IDs are provided, remove same-identity-same-camera
       matches before ranking (cross-camera evaluation).
    5. Report CMC@k (Cumulative Matching Characteristics) and mAP.

References:
    - Zheng et al., "Scalable Person Re-identification: A Benchmark",
      ICCV 2015 (introduces the Market-1501 protocol).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


__all__ = [
    "compute_distance_matrix",
    "compute_cmc_map",
    "topk_accuracy",
    "evaluate_features",
    "extract_features",
]


# =============================================================================
# Distance matrices
# =============================================================================

def compute_distance_matrix(
    query_features: torch.Tensor,
    gallery_features: torch.Tensor,
    metric: str = "cosine",
) -> torch.Tensor:
    """Compute pairwise distance between every query and every gallery item.

    Args:
        query_features: (num_query, D) float tensor.
        gallery_features: (num_gallery, D) float tensor.
        metric: ``'cosine'`` (default, recommended for Re-ID) or
            ``'euclidean'``. Cosine is computed on L2-normalized features
            so the returned distance is in ``[0, 2]``.

    Returns:
        (num_query, num_gallery) distance matrix. Lower = more similar.
    """
    if query_features.dim() != 2 or gallery_features.dim() != 2:
        raise ValueError(
            f"Features must be 2-D, got query {tuple(query_features.shape)} "
            f"and gallery {tuple(gallery_features.shape)}"
        )
    if query_features.size(1) != gallery_features.size(1):
        raise ValueError(
            f"Embedding dim mismatch: query D={query_features.size(1)}, "
            f"gallery D={gallery_features.size(1)}"
        )

    metric = metric.lower()
    if metric == "cosine":
        q = F.normalize(query_features, p=2, dim=1)
        g = F.normalize(gallery_features, p=2, dim=1)
        return 1.0 - q @ g.t()
    if metric == "euclidean":
        q_sq = (query_features ** 2).sum(dim=1, keepdim=True)
        g_sq = (gallery_features ** 2).sum(dim=1, keepdim=True)
        dist_sq = q_sq + g_sq.t() - 2.0 * query_features @ gallery_features.t()
        return dist_sq.clamp(min=1e-12).sqrt()
    raise ValueError(f"Unknown metric: '{metric}'. Use 'cosine' or 'euclidean'.")


# =============================================================================
# CMC + mAP (Market-1501 protocol)
# =============================================================================

def compute_cmc_map(
    distmat: Union[torch.Tensor, np.ndarray],
    query_pids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    gallery_pids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    query_camids: Optional[Union[torch.Tensor, np.ndarray, Sequence[int]]] = None,
    gallery_camids: Optional[Union[torch.Tensor, np.ndarray, Sequence[int]]] = None,
    max_rank: int = 50,
) -> Tuple[np.ndarray, float, int]:
    """Compute CMC and mAP under the Market-1501 evaluation protocol.

    Args:
        distmat: (Q, G) distance matrix (numpy or torch).
        query_pids:   (Q,) identity labels.
        gallery_pids: (G,) identity labels.
        query_camids:   optional (Q,) camera labels.
        gallery_camids: optional (G,) camera labels. When both camid arrays
            are given, gallery items that share BOTH the query's identity
            AND camera are filtered out (cross-camera protocol). Pass
            ``None`` for single-camera or no-camera datasets.
        max_rank: maximum rank to report in CMC.

    Returns:
        cmc: (max_rank,) cumulative matching curve in ``[0, 1]``.
        mAP: scalar mean average precision in ``[0, 1]``.
        num_valid_queries: queries that had at least one valid match.
            Queries with zero valid match (e.g., their only same-pid item
            was filtered out) are excluded from both metrics.
    """
    distmat = _to_numpy(distmat)
    query_pids = _to_numpy(query_pids).astype(np.int64)
    gallery_pids = _to_numpy(gallery_pids).astype(np.int64)

    use_cam = query_camids is not None and gallery_camids is not None
    if use_cam:
        query_camids = _to_numpy(query_camids).astype(np.int64)
        gallery_camids = _to_numpy(gallery_camids).astype(np.int64)

    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g

    # Rank gallery by ascending distance for each query
    indices = np.argsort(distmat, axis=1)                              # (Q, G)
    matches = (gallery_pids[indices] == query_pids[:, None]).astype(np.int32)

    all_cmc: List[np.ndarray] = []
    all_AP: List[float] = []
    num_valid_q = 0

    for q_idx in range(num_q):
        order = indices[q_idx]

        # Junk filter: same identity AND same camera as the query
        if use_cam:
            remove = (gallery_pids[order] == query_pids[q_idx]) & \
                     (gallery_camids[order] == query_camids[q_idx])
            keep = ~remove
        else:
            keep = np.ones(num_g, dtype=bool)

        orig_cmc = matches[q_idx][keep]                                # filtered 0/1
        num_rel = int(orig_cmc.sum())
        if num_rel == 0:
            continue                                                   # no valid match
        num_valid_q += 1

        # ----- CMC: 1 once at least one match has been seen -----
        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank].astype(np.float32))

        # ----- AP: sum of precisions at correct ranks / num_rel -----
        ranks = np.arange(1, len(orig_cmc) + 1, dtype=np.float32)
        cum_match = orig_cmc.cumsum().astype(np.float32)
        precision_at_k = cum_match / ranks
        AP = float((precision_at_k * orig_cmc).sum() / num_rel)
        all_AP.append(AP)

    if num_valid_q == 0:
        return np.zeros(max_rank, dtype=np.float32), 0.0, 0

    cmc = np.stack(all_cmc, axis=0).mean(axis=0)
    mAP = float(np.mean(all_AP))
    return cmc, mAP, num_valid_q


# =============================================================================
# Quick top-k accuracy (training-time monitoring)
# =============================================================================

@torch.no_grad()
def topk_accuracy(
    distmat: torch.Tensor,
    query_pids: torch.Tensor,
    gallery_pids: torch.Tensor,
    k: int = 1,
) -> float:
    """Fraction of queries whose top-k retrieved items contain a correct match.

    Faster and simpler than ``compute_cmc_map`` — no camera filtering,
    no AP. Use it for in-loop logging where you want a single scalar.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if k > distmat.size(1):
        k = distmat.size(1)
    indices = distmat.argsort(dim=1)[:, :k]                            # (Q, k)
    matches = gallery_pids[indices] == query_pids.unsqueeze(1)
    return float(matches.any(dim=1).float().mean().item())


# =============================================================================
# Feature extraction
# =============================================================================

@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: Union[str, torch.device] = "cuda",
    use_tta: bool = True,
    desc: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the model on a dataloader and concatenate embeddings + labels + camids.

    Args:
        model: a Re-ID model. ``model.eval()`` is called; the previous
            training state is restored on return.
        dataloader: yields ``(images, labels)``, ``(images, labels, camids)``
            or ``(images, labels, camids, path)``. The camera id is picked up
            only when it is a tensor in position 2 (datasets built with
            ``return_camid=True``); otherwise camids default to ``-1``.
        device: where to run inference.
        use_tta: average embedding of the input and its horizontal flip.
            Cheap, typically +0.5% mAP. Set to False for ONNX export.
        desc: if given, wrap the iteration with a ``tqdm`` progress bar
            using this string as label. ``None`` (default) means no bar —
            useful when this function is chained inside a larger pipeline
            that already shows progress.

    Returns:
        features: (N, D) float tensor on CPU.
        labels:   (N,)   long tensor on CPU.
        camids:   (N,)   long tensor on CPU (``-1`` where unavailable).
    """
    from tqdm import tqdm                                         # local import

    was_training = model.training
    model.eval()
    model.to(device)

    iterator = dataloader if desc is None else tqdm(
        dataloader, desc=desc, leave=False, dynamic_ncols=True,
    )

    feats_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    camids_list: List[torch.Tensor] = []

    for batch in iterator:
        imgs, labels = batch[0], batch[1]
        # camid is position 2 only when it is a tensor (return_camid=True);
        # a return_path string tuple in that slot is ignored.
        if len(batch) > 2 and torch.is_tensor(batch[2]):
            camids = batch[2]
        else:
            camids = torch.full((labels.size(0),), -1, dtype=torch.long)
        imgs = imgs.to(device, non_blocking=True)

        feats = model(imgs)
        if use_tta:
            feats_flip = model(torch.flip(imgs, dims=[3]))
            feats = (feats + feats_flip) * 0.5

        feats_list.append(feats.detach().cpu())
        labels_list.append(labels.detach().cpu())
        camids_list.append(camids.detach().cpu())

    if was_training:
        model.train()

    return (
        torch.cat(feats_list, dim=0),
        torch.cat(labels_list, dim=0),
        torch.cat(camids_list, dim=0),
    )


# =============================================================================
# High-level wrapper
# =============================================================================

def evaluate_features(
    query_features: torch.Tensor,
    query_pids: torch.Tensor,
    gallery_features: torch.Tensor,
    gallery_pids: torch.Tensor,
    query_camids: Optional[torch.Tensor] = None,
    gallery_camids: Optional[torch.Tensor] = None,
    metric: str = "cosine",
    ranks: Sequence[int] = (1, 5, 10, 20),
    max_rank: int = 50,
) -> Dict[str, float]:
    """End-to-end: distance matrix + CMC + mAP, returned as a flat dict.

    Example output::

        {"mAP": 0.652, "rank_1": 0.812, "rank_5": 0.921, "rank_10": 0.945,
         "rank_20": 0.967, "num_query": 1234, "num_gallery": 5678,
         "num_valid_query": 1230}

    Suitable for direct merging into a logger or a Weights & Biases log.
    """
    distmat = compute_distance_matrix(query_features, gallery_features, metric=metric)
    cmc, mAP, num_valid = compute_cmc_map(
        distmat, query_pids, gallery_pids,
        query_camids=query_camids, gallery_camids=gallery_camids,
        max_rank=max_rank,
    )

    results: Dict[str, float] = {
        "mAP": mAP,
        "num_query": int(query_features.size(0)),
        "num_gallery": int(gallery_features.size(0)),
        "num_valid_query": int(num_valid),
    }
    for k in ranks:
        if k <= len(cmc):
            results[f"rank_{k}"] = float(cmc[k - 1])
    return results


# =============================================================================
# Internal helpers
# =============================================================================

def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)

    # Synthetic clean dataset: 20 identities, 6 samples each.
    # Each sample = identity centroid + small Gaussian noise.
    # Expected result: near-perfect ranking.
    num_ids, n_per_id, D = 20, 6, 128
    centroids = torch.randn(num_ids, D) * 3.0
    feats = []
    labels = []
    for pid in range(num_ids):
        for _ in range(n_per_id):
            feats.append(centroids[pid] + 0.1 * torch.randn(D))
            labels.append(pid)
    feats = torch.stack(feats)
    labels = torch.tensor(labels)

    # Split: 1 query per id, the rest as gallery
    q_idx = torch.tensor([i * n_per_id for i in range(num_ids)])
    q_mask = torch.zeros(len(feats), dtype=torch.bool)
    q_mask[q_idx] = True
    q_feats, q_pids = feats[q_mask], labels[q_mask]
    g_feats, g_pids = feats[~q_mask], labels[~q_mask]
    print(f"Query: {tuple(q_feats.shape)},  Gallery: {tuple(g_feats.shape)}")

    # --- Evaluate ---
    results = evaluate_features(q_feats, q_pids, g_feats, g_pids, metric="cosine")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:>16s} = {v:.4f}")
        else:
            print(f"  {k:>16s} = {v}")

    assert results["rank_1"] > 0.99, f"Expected ~1.0 rank-1, got {results['rank_1']}"
    assert results["mAP"] > 0.99, f"Expected ~1.0 mAP, got {results['mAP']}"

    # --- Hard case: same centroid, more noise -> not perfect ---
    centroids = torch.randn(num_ids, D)
    feats = torch.stack([centroids[i // n_per_id] + 0.8 * torch.randn(D) for i in range(num_ids * n_per_id)])
    q_feats, q_pids = feats[q_mask], labels[q_mask]
    g_feats, g_pids = feats[~q_mask], labels[~q_mask]
    hard = evaluate_features(q_feats, q_pids, g_feats, g_pids, metric="cosine")
    print(f"\nHarder case: mAP={hard['mAP']:.3f}, rank_1={hard['rank_1']:.3f}")
    print("Metrics OK.")
