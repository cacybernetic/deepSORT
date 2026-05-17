"""8-state Kalman filter for DeepSORT (constant-velocity motion model).

State :   [cx, cy, a, h, vcx, vcy, va, vh]  (position + aspect + height + velocities)
Measure : [cx, cy, a, h]                    (taken from each detection)

Closely follows Wojke et al.'s original deep_sort implementation, with
covariance noises scaled to bounding box height (a "size-aware" KF that
behaves consistently across far / close objects).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


# Chi-square 0.95 quantiles for 1..9 degrees of freedom (Mahalanobis gating).
CHI2_INV95 = {
    1: 3.8415, 2: 5.9915, 3: 7.8147, 4: 9.4877,
    5: 11.070, 6: 12.592, 7: 14.067, 8: 15.507, 9: 16.919,
}


class KalmanFilter:
    """Standard DeepSORT Kalman filter."""

    def __init__(self) -> None:
        ndim, dt = 4, 1.0

        # Motion matrix F: position += velocity * dt
        self._motion_mat = np.eye(2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # Observation matrix H: extract position from state
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)

        # Noise weights (relative to object height h)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    # ----- initiate / predict / project / update ------------------------------

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create a track from an unassociated measurement (xyah)."""
        mean_pos = measurement.astype(np.float64)
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = measurement[3]
        std = [
            2 * self._std_weight_position * h,
            2 * self._std_weight_position * h,
            1e-2,
            2 * self._std_weight_position * h,
            10 * self._std_weight_velocity * h,
            10 * self._std_weight_velocity * h,
            1e-5,
            10 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray):
        """Propagate state forward one frame."""
        h = mean[3]
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray):
        """Project state distribution to measurement space (xyah)."""
        h = mean[3]
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))

        proj_mean = self._update_mat @ mean
        proj_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        return proj_mean, proj_cov

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray):
        """Run the Kalman correction step with the given measurement."""
        proj_mean, proj_cov = self.project(mean, covariance)

        # Kalman gain : K = P H^T S^-1, solved with Cholesky
        chol = np.linalg.cholesky(proj_cov)
        # Solving K^T = S^-1 H P^T  =>  K = (S^-1 H P^T)^T
        kalman_gain = np.linalg.solve(
            chol.T,
            np.linalg.solve(chol, (self._update_mat @ covariance.T)),
        ).T

        innovation = measurement - proj_mean
        new_mean = mean + kalman_gain @ innovation
        new_cov = covariance - kalman_gain @ proj_cov @ kalman_gain.T
        return new_mean, new_cov

    # ----- Mahalanobis gating -------------------------------------------------

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        """Squared Mahalanobis distance between projected state and each measurement.

        ``measurements`` shape: (N, 4). Returns ``(N,)`` distances.
        """
        proj_mean, proj_cov = self.project(mean, covariance)
        if only_position:
            proj_mean = proj_mean[:2]
            proj_cov = proj_cov[:2, :2]
            measurements = measurements[:, :2]

        chol = np.linalg.cholesky(proj_cov)
        diff = measurements - proj_mean
        z = np.linalg.solve(chol, diff.T)
        return np.sum(z * z, axis=0)
