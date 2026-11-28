"""
Evaluation Metrics for CSI Subspace Extrapolation.

Implements:
  - Subspace NMSE (normalized chordal distance).
  - Achievable spectral efficiency with linear precoding.
  - Average feedback bits per slot.
  - Beamforming gain.
"""

from __future__ import annotations

import numpy as np


def subspace_nmse(V_est: np.ndarray, V_true: np.ndarray, V_ref: np.ndarray | None = None) -> float:
    """Normalized Mean Square Error on the Grassmann manifold.

    NMSE = E[d_c(V_est, V_true)^2] / E[d_c(V_ref, V_true)^2]

    If V_ref is None, use the trivial (zero-error) normalization:
    NMSE = E[d_c(V_est, V_true)^2] / E[d_c(V_true, V_true_ref)]
    where V_true_ref is the first observed subspace.
    """
    from grassmann import chordal_distance_sq

    err = chordal_distance_sq(V_est, V_true)
    if V_ref is None:
        ref = 1.0
    else:
        ref = chordal_distance_sq(V_ref, V_true) + 1e-12
    return float(err / ref)


def compute_nmse_series(V_est_list: list[np.ndarray], V_true_list: list[np.ndarray]) -> float:
    """Average subspace NMSE over a sequence of (estimated, true) pairs.

    NMSE = E[ ||P_est - P_true||_F^2 ] / E[ ||P_true||_F^2 ]

    where P = V V^H is the rank-r projector. Since ||P_true||_F^2 = r
    (orthonormal V), the denominator is simply the subspace rank, making the
    metric interpretable: it is the fraction of projector energy contained in
    the estimation error. (Previously this normalized by the drift from the
    first sample, which depended on velocity and was hard to interpret.)
    """
    from grassmann import chordal_distance_sq

    num = np.mean([chordal_distance_sq(ve, vt) for ve, vt in zip(V_est_list, V_true_list)])
    # E[ ||P_true||_F^2 ] = rank r (V orthonormal)
    r = V_true_list[0].shape[1]
    den = float(r)
    return float(num / den)


def achievable_rate(
    H_true: np.ndarray,
    V_prec: np.ndarray,
    snr_lin: float,
) -> float:
    """Achievable spectral efficiency with rank-r linear precoding.

    R = log2 det( I + (P/Nt) H V V^H H^H / sigma^2 )

    Parameters
    ----------
    H_true : (N_r, N_t) true channel.
    V_prec : (N_t, r) precoding matrix (predicted right subspace).
    snr_lin : average SNR (linear scale, not dB).
    """
    N_r = H_true.shape[0]
    # Effective channel after precoding
    Heff = H_true @ V_prec  # (N_r, r)
    # MIMO capacity with equal power across streams
    cov = (snr_lin / V_prec.shape[1]) * (Heff @ Heff.conj().T)
    R = np.log2(np.linalg.det(np.eye(N_r) + cov))
    return float(np.real(R))


def average_feedback_bits(bit_history: list[int]) -> float:
    """Average uplink feedback bits per slot."""
    return float(np.mean(bit_history))


def beamforming_gain(V_est: np.ndarray, V_true: np.ndarray) -> float:
    """Beamforming alignment gain = |<V_est, V_true>|^2 / (||V_est||^2 ||V_true||^2).

    Equivalent to cos^2 of the principal angle (largest).
    """
    P_est = V_est @ V_est.conj().T
    P_true = V_true @ V_true.conj().T
    # Frobenius inner product of projectors
    gain = np.abs(np.trace(P_est.conj().T @ P_true)) / (
        np.linalg.norm(P_est, ord="fro") * np.linalg.norm(P_true, ord="fro") + 1e-12
    )
    return float(np.real(gain))
#（注：内容由AI生成）
