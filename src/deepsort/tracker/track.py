"""Single track state for DeepSORT."""
from __future__ import annotations

from enum import IntEnum
from typing import List, Optional

import numpy as np


class TrackState(IntEnum):
    """Tracks evolve through Tentative -> Confirmed -> Deleted."""
    TENTATIVE = 1
    CONFIRMED = 2
    DELETED = 3


class Track:
    """A tracked target with motion state (Kalman) and an appearance gallery."""

    def __init__(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        track_id: int,
        n_init: int,
        max_age: int,
        feature: Optional[np.ndarray] = None,
        class_id: int = 0,
    ) -> None:
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.class_id = class_id

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.state = TrackState.TENTATIVE

        self.features: List[np.ndarray] = []
        if feature is not None:
            self.features.append(feature)

        self._n_init = n_init
        self._max_age = max_age

    # ----- bounding-box helpers ----------------------------------------------

    def to_tlwh(self) -> np.ndarray:
        """Return ``[x, y, w, h]`` from internal ``xyah`` state."""
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]               # a * h = w
        ret[:2] -= ret[2:] / 2.0       # center -> top-left
        return ret

    def to_tlbr(self) -> np.ndarray:
        ret = self.to_tlwh()
        ret[2:] += ret[:2]
        return ret

    # ----- lifecycle ---------------------------------------------------------

    def predict(self, kf) -> None:
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, kf, detection) -> None:
        """Match this track with a detection: KF update + add feature."""
        self.mean, self.covariance = kf.update(self.mean, self.covariance, detection.to_xyah())
        self.features.append(detection.feature)
        self.hits += 1
        self.time_since_update = 0
        self.class_id = detection.class_id
        if self.state == TrackState.TENTATIVE and self.hits >= self._n_init:
            self.state = TrackState.CONFIRMED

    def mark_missed(self) -> None:
        """Called when no detection was associated with this track this frame."""
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.DELETED
        elif self.time_since_update > self._max_age:
            self.state = TrackState.DELETED

    # ----- state queries -----------------------------------------------------

    def is_tentative(self) -> bool: return self.state == TrackState.TENTATIVE
    def is_confirmed(self) -> bool: return self.state == TrackState.CONFIRMED
    def is_deleted(self) -> bool:   return self.state == TrackState.DELETED
