"""Top-level DeepSORT tracker: orchestrates KF prediction, matching, lifecycle."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from . import matching
from .kalman_filter import KalmanFilter
from .track import Track


class Tracker:
    """Multi-object tracker with Kalman + cosine + IoU + cascade matching.

    Args:
        metric: ``NearestNeighborDistanceMetric`` with cosine threshold.
        max_iou_distance: IoU fallback threshold (cost = 1 - IoU).
        max_age: frames a track can stay unmatched before deletion.
        n_init: hits required before a tentative track is confirmed.
    """

    def __init__(
        self,
        metric: matching.NearestNeighborDistanceMetric,
        max_iou_distance: float = 0.7,
        max_age: int = 30,
        n_init: int = 3,
    ) -> None:
        self.metric = metric
        self.max_iou_distance = float(max_iou_distance)
        self.max_age = int(max_age)
        self.n_init = int(n_init)

        self.kf = KalmanFilter()
        self.tracks: List[Track] = []
        self._next_id = 1

    # ----- public ------------------------------------------------------------

    def predict(self) -> None:
        for track in self.tracks:
            track.predict(self.kf)

    def update(self, detections: Sequence) -> None:
        """One full association step for the current frame."""
        matches, unmatched_tracks, unmatched_dets = self._match(detections)

        # Matched: update KF + feature gallery
        for track_idx, det_idx in matches:
            self.tracks[track_idx].update(self.kf, detections[det_idx])
        # Unmatched tracks: missed
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        # Unmatched detections: spawn new tentative tracks
        for det_idx in unmatched_dets:
            self._initiate_track(detections[det_idx])

        # Drop deleted
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # Update the cosine metric's gallery
        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for t in self.tracks:
            if not t.is_confirmed():
                continue
            features += t.features
            targets += [t.track_id] * len(t.features)
            t.features = [t.features[-1]] if t.features else []   # keep only the latest in-track
        if features:
            self.metric.partial_fit(np.asarray(features), np.asarray(targets), active_targets)

    # ----- internals ---------------------------------------------------------

    def _match(self, detections: Sequence):
        def gated_cosine(tracks, dets, track_indices, det_indices):
            features = np.asarray([dets[i].feature for i in det_indices], dtype=np.float32)
            targets = np.asarray([tracks[i].track_id for i in track_indices])
            cost = self.metric.distance(features, targets)
            cost = matching.gate_cost_matrix(
                self.kf, cost, tracks, dets, track_indices, det_indices
            )
            return cost

        confirmed = [i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed = [i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        # 1. Appearance + gating, cascaded by age (confirmed tracks only)
        matches_a, unmatched_tracks_a, unmatched_dets = matching.matching_cascade(
            gated_cosine,
            self.metric.matching_threshold,
            self.max_age,
            self.tracks,
            detections,
            confirmed,
        )

        # 2. IoU on the remainder (unconfirmed + recently lost confirmed)
        iou_candidates = unconfirmed + [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update == 1
        ]
        iou_candidates = sorted(set(iou_candidates))
        rest_unmatched_a = [
            k for k in unmatched_tracks_a if self.tracks[k].time_since_update != 1
        ]

        matches_b, unmatched_tracks_b, unmatched_dets = matching.min_cost_matching(
            matching.iou_cost,
            self.max_iou_distance,
            self.tracks,
            detections,
            iou_candidates,
            unmatched_dets,
        )

        matches = matches_a + matches_b
        unmatched_tracks = sorted(set(rest_unmatched_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_dets

    def _initiate_track(self, detection) -> None:
        mean, cov = self.kf.initiate(detection.to_xyah())
        self.tracks.append(Track(
            mean=mean, covariance=cov, track_id=self._next_id,
            n_init=self.n_init, max_age=self.max_age,
            feature=detection.feature, class_id=detection.class_id,
        ))
        self._next_id += 1
