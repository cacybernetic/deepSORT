"""IoU, cosine distance, Hungarian assignment and the matching cascade."""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman_filter import CHI2_INV95


INFTY_COST = 1e5


# =============================================================================
# IoU
# =============================================================================

def _iou(bbox: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """IoU between one tlwh box and an (N, 4) array of tlwh candidates."""
    bbox_tl, bbox_br = bbox[:2], bbox[:2] + bbox[2:]
    cand_tl = candidates[:, :2]
    cand_br = candidates[:, :2] + candidates[:, 2:]

    tl = np.maximum(bbox_tl, cand_tl)
    br = np.minimum(bbox_br, cand_br)
    wh = np.maximum(0.0, br - tl)
    inter = wh.prod(axis=1)

    area_bbox = bbox[2:].prod()
    area_cand = candidates[:, 2:].prod(axis=1)
    return inter / (area_bbox + area_cand - inter + 1e-12)


def iou_cost(tracks, detections, track_indices=None, detection_indices=None) -> np.ndarray:
    """Cost = 1 - IoU. ``infty`` for tracks lost more than one frame."""
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    cost_matrix = np.zeros((len(track_indices), len(detection_indices)), dtype=np.float64)
    for row, ti in enumerate(track_indices):
        if tracks[ti].time_since_update > 1:
            cost_matrix[row, :] = INFTY_COST
            continue
        bbox = tracks[ti].to_tlwh()
        cands = np.asarray([detections[di].tlwh for di in detection_indices])
        cost_matrix[row, :] = 1.0 - _iou(bbox, cands)
    return cost_matrix


# =============================================================================
# Cosine distance (between gallery features and detection features)
# =============================================================================

class NearestNeighborDistanceMetric:
    """Per-track feature gallery + min-cosine distance.

    For each track ID, we keep up to ``budget`` recent features. Given a
    set of detection features, the distance to a track is the *minimum*
    cosine distance to any feature in its gallery.
    """

    def __init__(self, matching_threshold: float, budget: Optional[int] = None) -> None:
        self.matching_threshold = float(matching_threshold)
        self.budget = budget
        self.samples: dict[int, np.ndarray] = {}

    def partial_fit(self, features: np.ndarray, targets: np.ndarray, active_targets: Sequence[int]) -> None:
        for feat, t in zip(features, targets):
            self.samples.setdefault(int(t), []).append(feat)
            if self.budget is not None and len(self.samples[int(t)]) > self.budget:
                self.samples[int(t)] = self.samples[int(t)][-self.budget:]
        # Drop galleries for dead tracks
        self.samples = {k: v for k, v in self.samples.items() if k in active_targets}

    def distance(self, features: np.ndarray, targets: Sequence[int]) -> np.ndarray:
        """Cost matrix (len(targets), len(features))."""
        cost = np.zeros((len(targets), len(features)), dtype=np.float64)
        for i, t in enumerate(targets):
            gallery = np.asarray(self.samples[int(t)], dtype=np.float32)
            # Both gallery and features are L2-normalized -> cosine sim = dot
            similarities = gallery @ features.T
            cost[i, :] = 1.0 - similarities.max(axis=0)
        return cost


# =============================================================================
# Hungarian min-cost matching
# =============================================================================

def min_cost_matching(
    distance_metric: Callable,
    max_distance: float,
    tracks,
    detections,
    track_indices: Optional[List[int]] = None,
    detection_indices: Optional[List[int]] = None,
):
    """Generic Hungarian matching with a max-distance reject threshold."""
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    if not track_indices or not detection_indices:
        return [], track_indices, detection_indices

    cost_matrix = distance_metric(tracks, detections, track_indices, detection_indices)
    cost_matrix[cost_matrix > max_distance] = max_distance + 1e-5

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches: List[Tuple[int, int]] = []
    unmatched_tracks = list(track_indices)
    unmatched_detections = list(detection_indices)
    for r, c in zip(row_ind, col_ind):
        ti, di = track_indices[r], detection_indices[c]
        if cost_matrix[r, c] > max_distance:
            continue
        matches.append((ti, di))
        if ti in unmatched_tracks: unmatched_tracks.remove(ti)
        if di in unmatched_detections: unmatched_detections.remove(di)
    return matches, unmatched_tracks, unmatched_detections


# =============================================================================
# Matching cascade by age (DeepSORT signature step)
# =============================================================================

def matching_cascade(
    distance_metric: Callable,
    max_distance: float,
    cascade_depth: int,
    tracks,
    detections,
    track_indices: Optional[List[int]] = None,
    detection_indices: Optional[List[int]] = None,
):
    """Solve association level-by-level on ``time_since_update`` age."""
    if track_indices is None:
        track_indices = list(range(len(tracks)))
    if detection_indices is None:
        detection_indices = list(range(len(detections)))

    unmatched_detections = list(detection_indices)
    matches: List[Tuple[int, int]] = []

    for level in range(cascade_depth):
        if not unmatched_detections:
            break
        ti_level = [k for k in track_indices if tracks[k].time_since_update == 1 + level]
        if not ti_level:
            continue
        matches_l, _, unmatched_detections = min_cost_matching(
            distance_metric, max_distance, tracks, detections, ti_level, unmatched_detections
        )
        matches += matches_l

    matched_track_ids = {m[0] for m in matches}
    unmatched_tracks = [t for t in track_indices if t not in matched_track_ids]
    return matches, unmatched_tracks, unmatched_detections


# =============================================================================
# Mahalanobis gating on a cost matrix
# =============================================================================

def gate_cost_matrix(
    kf,
    cost_matrix: np.ndarray,
    tracks,
    detections,
    track_indices: Sequence[int],
    detection_indices: Sequence[int],
    gated_cost: float = INFTY_COST,
    only_position: bool = False,
) -> np.ndarray:
    """Set entries with Mahalanobis distance > chi^2_{0.95, dof} to infinity."""
    gating_dim = 2 if only_position else 4
    threshold = CHI2_INV95[gating_dim]

    measurements = np.asarray([detections[di].to_xyah() for di in detection_indices])
    for row, ti in enumerate(track_indices):
        track = tracks[ti]
        d = kf.gating_distance(track.mean, track.covariance, measurements, only_position)
        cost_matrix[row, d > threshold] = gated_cost
    return cost_matrix
