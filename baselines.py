"""
Baseline Algorithms for CSI Subspace Extrapolation.

Implements:
  1. NoExtrapolation  : always use the previous observed subspace (hold).
  2. ManifoldKalman   : sub-space tracking via a linear Kalman filter on
                        the tangent-space residual (constant-velocity model).
  3. EuclideanLSTM    : standard LSTM operating on flattened complex CSI
                        (Euclidean space baseline, full CSI feedback).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Baseline 0: no extrapolation (hold previous)
# ---------------------------------------------------------------------------

class NoExtrapolation:
    """Always output the last observed subspace."""

    def predict(self, V_prev: np.ndarray) -> np.ndarray:
        return V_prev.copy()


# ---------------------------------------------------------------------------
# Baseline 1: Manifold Kalman filter (constant velocity on tangent space)
# ---------------------------------------------------------------------------

class ManifoldKalman:
    """Simplified Kalman filter on Grassmann tangent space.

    State: tangent velocity (first-order difference) projected onto the
    tangent space at the latest observed subspace.

    This is a lightweight linear state estimator that serves as a strong
    classical baseline against deep learning predictors.
    """

    def __init__(self, N: int, r: int, q: float = 1e-3, r_var: float = 1e-2):
        self.N = N
        self.r = r
        self.q = q          # process noise
        self.r_var = r_var  # measurement noise
        self.state = None   # flattened tangent velocity
        self.P = None       # scalar covariance (diagonal approximation)
        self.V_prev = None

    def initialize(self, V0: np.ndarray) -> None:
        self.V_prev = V0.copy()
        self.state = np.zeros(2 * self.N * self.r)  # zero velocity
        self.P = 0.1  # scalar variance

    def predict_step(self, tau_flat: np.ndarray | None = None) -> np.ndarray:
        """Predict next subspace based on current velocity."""
        from grassmann import grassmann_exp
        from model import flat_to_tangent

        if self.V_prev is None:
            raise RuntimeError("Call initialize() first.")

        # Constant-velocity prediction: tau_pred = state (velocity)
        tau_pred_flat = self.state.copy()
        if tau_flat is not None:
            tau_pred_flat = 0.9 * tau_pred_flat + 0.1 * tau_flat

        tau_pred = flat_to_tangent(tau_pred_flat, self.N, self.r)
        V_pred = grassmann_exp(self.V_prev, tau_pred)
        return V_pred

    def update(self, V_true: np.ndarray) -> None:
        """Update filter with new observation (scalar-gain constant velocity)."""
        from grassmann import grassmann_log
        from model import tangent_to_flat

        if self.V_prev is None:
            self.initialize(V_true)
            return

        # Compute tangent vector from V_prev to V_true (measurement)
        tau = grassmann_log(self.V_prev, V_true)
        tau_flat = tangent_to_flat(tau)

        # Predict step: P_pred = P + q
        P_pred = self.P + self.q
        # Scalar Kalman gain
        K = P_pred / (P_pred + self.r_var)
        # Innovation: measured position vs predicted (state = velocity)
        innovation = tau_flat - self.state
        self.state = self.state + K * innovation
        # Update covariance
        self.P = (1.0 - K) * P_pred

        self.V_prev = V_true.copy()


# ---------------------------------------------------------------------------
# Baseline 2: Euclidean LSTM on raw CSI
# ---------------------------------------------------------------------------

class EuclideanLSTM(nn.Module):
    """Standard LSTM operating on flattened complex CSI (Euclidean space).

    This baseline predicts the next H matrix directly in the Euclidean
    space, requiring full CSI feedback (no manifold projection).
    """

    def __init__(self, N_r: int, N_t: int, hidden_dim: int = 128, n_layers: int = 2):
        super().__init__()
        self.N_r = N_r
        self.N_t = N_t
        self.input_dim = 2 * N_r * N_t  # real + imag
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, self.input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, seq_len, 2*Nr*Nt) -> (B, 2*Nr*Nt)."""
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
#（注：内容由AI生成）
