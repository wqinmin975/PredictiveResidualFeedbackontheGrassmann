"""
Grassmann Manifold Operations for CSI Subspace Extrapolation.

This module implements the core Riemannian operations on the complex Grassmann
manifold G(N, r):
  - SVD-based subspace extraction from a channel matrix.
  - Chordal distance between two subspaces.
  - Logarithmic map (Log) : point on manifold -> tangent vector.
  - Exponential map (Exp) : tangent vector -> point on manifold.
  - Orthonormal basis generation via QR.

All operations use NumPy for the off-line (training / evaluation) path.
A thin PyTorch-friendly wrapper is provided where needed.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Subspace extraction
# ---------------------------------------------------------------------------

def subspace_from_channel(H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract the dominant transmit subspace from a MIMO channel matrix.

    Given H in C^{Nr x Nt}, compute the SVD and return the first r columns
    of V (right singular vectors) as an orthonormal basis of the transmit
    subspace, together with the singular values and U.

    Returns
    -------
    V : np.ndarray, shape (Nt, r)
        Orthonormal basis of the transmit subspace (Grassmann point).
    s : np.ndarray, shape (r,)
        Singular values (channel power gains), descending.
    U : np.ndarray, shape (Nr, r)
        Left singular vectors.
    """
    U, s, Vh = np.linalg.svd(H, full_matrices=False)
    # Vh is r x Nt; V = Vh^H
    V = Vh.conj().T
    return V, s, U


def project_to_grassmann(A: np.ndarray) -> np.ndarray:
    """Project a generic N x r matrix onto the Stiefel manifold via QR.

    The resulting columns are orthonormal, representing a point on G(N, r).
    """
    Q, _ = np.linalg.qr(A)
    return Q


# ---------------------------------------------------------------------------
# Chordal distance
# ---------------------------------------------------------------------------

def chordal_distance(V1: np.ndarray, V2: np.ndarray) -> float:
    """Chordal distance between two subspaces on G(N, r).

    d_c(V1, V2) = (1/sqrt(2)) || V1 V1^H - V2 V2^H ||_F

    Parameters
    ----------
    V1, V2 : (N, r) orthonormal matrices.
    """
    P1 = V1 @ V1.conj().T
    P2 = V2 @ V2.conj().T
    return float(np.linalg.norm(P1 - P2, ord="fro") / np.sqrt(2.0))


def chordal_distance_sq(V1: np.ndarray, V2: np.ndarray) -> float:
    """Squared chordal distance."""
    P1 = V1 @ V1.conj().T
    P2 = V2 @ V2.conj().T
    return float(0.5 * np.linalg.norm(P1 - P2, ord="fro") ** 2)


# ---------------------------------------------------------------------------
# Log map : manifold point -> tangent vector
# ---------------------------------------------------------------------------

def grassmann_log(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Logarithmic map on the complex Grassmann manifold.

    Computes the horizontal tangent vector ``tau`` at ``X`` such that
    ``Exp_X(tau)`` spans (exactly) the same subspace as ``Y``.

    Implementation follows the authoritative complex-Grassmann map in
    Manopt (``grassmanncomplexfactory``), which is gauge-consistent for *all*
    principal-angle configurations -- including steps with a near-zero or
    near-pi/2 angle -- and closes ``Exp(Log(X, Y))`` to machine precision.

    The earlier in-house version (arcsin of SVD of the orthogonal component,
    Vh-only cos term on the X block) silently failed to close whenever the
    left/right principal-angle vectors of ``X^H Y`` differed, i.e. for any
    *large* step; it only looked correct for the residual step because there
    ``U_c ~= V_c ~= I``.  That bug contaminated whole-step closure and any
    geodesic with a non-trivial angle.  This version fixes it.

    Parameters
    ----------
    X : (N, r) orthonormal matrix (base point).
    Y : (N, r) orthonormal matrix (target point).

    Returns
    -------
    tau : (N, r) horizontal tangent vector at X (X^H tau = 0),
          with ||tau||_F equal to the Grassmann geodesic distance.
    """
    r = X.shape[1]
    yHx = Y.conj().T @ X                       # y^H x  :  (r, r)
    AH = Y.conj().T - yHx @ X.conj().T         # y^H - (y^H x) x^H
    BH = np.linalg.solve(yHx, AH)              # yHx \\ AH
    U, S, Vh = np.linalg.svd(BH.conj().T, full_matrices=False)  # svd(BH^H)
    S = S[:r]
    U = U[:, :r]
    V = Vh.conj().T[:, :r]
    tau = U @ np.diag(np.arctan(S)) @ V.conj().T
    return tau


# ---------------------------------------------------------------------------
# Exp map : tangent vector -> manifold point
# ---------------------------------------------------------------------------

def grassmann_exp(X: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Exponential map on the complex Grassmann manifold.

    Given the horizontal tangent vector ``tau`` at ``X`` (X^H tau = 0),
    compute ``Y = Exp_X(tau)`` (an orthonormal basis of the endpoint
    subspace).  This is the exact inverse of :func:`grassmann_log`.

    Implementation follows Manopt ``grassmanncomplexfactory``:
      1. Economy SVD:  tau = U S Vh   (U: N x r, S: r, Vh: r x r)
      2. Y = X Vh^H diag(cos S) Vh + U diag(sin S) Vh
      3. Re-orthonormalize Y via QR (polar-like cleanup, removes the tiny
         loss of orthonormality from the closed-form term).

    ``Exp(Log(X, Y))`` reproduces the *subspace* of ``Y`` (projector match)
    to machine precision for every principal-angle configuration.
    """
    U, S, Vh = np.linalg.svd(tau, full_matrices=False)
    cos_S = np.diag(np.cos(S))
    sin_S = np.diag(np.sin(S))
    Y = X @ Vh.conj().T @ cos_S @ Vh + U @ sin_S @ Vh
    # Re-orthonormalize (Manopt does qr(Y, 0)).  Returns an orthonormal
    # basis of the same subspace; the projector P = Y Y^H is unchanged.
    Q, _ = np.linalg.qr(Y)
    return Q


# ---------------------------------------------------------------------------
# Residual quantization on the tangent space
# ---------------------------------------------------------------------------

def quantize_tangent(tau: np.ndarray, n_bits: int) -> np.ndarray:
    """Uniform scalar quantization of a tangent vector (residual feedback).

    Each entry of tau is quantized independently with n_bits bits.
    The dynamic range is estimated from the data range of tau.

    Parameters
    ----------
    tau : (N, r) tangent vector.
    n_bits : number of bits per real/imag entry.

    Returns
    -------
    tau_q : quantized tangent vector (same shape).
    """
    if n_bits <= 0:
        return tau

    # Quantize real and imaginary parts independently
    tau_real = np.real(tau)
    tau_imag = np.imag(tau)

    levels = 2 ** n_bits

    def _quantize(x: np.ndarray) -> np.ndarray:
        lo, hi = x.min(), x.max()
        if hi - lo < 1e-12:
            return np.zeros_like(x)
        step = (hi - lo) / (levels - 1)
        idx = np.round((x - lo) / step).astype(np.int64)
        idx = np.clip(idx, 0, levels - 1)
        return lo + idx * step

    tau_q = _quantize(tau_real) + 1j * _quantize(tau_imag)
    return tau_q


def bits_per_residual(shape: tuple[int, ...], n_bits_per_entry: int) -> int:
    """Compute total feedback bits for a tangent vector of given shape.

    Each complex entry uses 2 * n_bits_per_entry (real + imaginary).
    Kept for backward compatibility (full-rate scalar residual reference).
    """
    n_elements = int(np.prod(shape))
    return 2 * n_bits_per_entry * n_elements


def quantize_full_tangent(tau: np.ndarray, n_bits: int, scale: float) -> np.ndarray:
    """Uniform scalar quantization of the FULL tangent residual over a FIXED
    offline-designed symmetric range [-scale, scale].

    Unlike ``quantize_tangent`` (which adapts the range per slot from the data
    min/max -- not realizable on a real feedback link because UE and BS must
    agree on one fixed codebook), this uses a *fixed* scale so both sides share
    a single quantizer. The scale is designed offline from the empirical
    prediction-residual distribution (see main.py).

    This is the redesigned proposed feedback: the predictor removes most of the
    subspace evolution, so the residual tau = Log(V_pred_ue, V_true) is small.
    Quantizing it over its tiny dynamic range (scale << v_scale) gives a far
    finer effective resolution than quantizing the full subspace at the same
    bit count -- which is exactly why predictive feedback needs fewer bits for
    the same accuracy.

    Bit cost: 2 * n_bits * (N*r)  (real + imaginary, all entries).
    """
    if n_bits <= 0:
        return np.zeros_like(tau)
    tq = _uniform_quantize(np.real(tau), scale, n_bits) \
        + 1j * _uniform_quantize(np.imag(tau), scale, n_bits)
    return tq


def full_tangent_bit_count(N: int, r: int, n_bits: int) -> int:
    """Bits to feed back a full N x r complex tangent at n_bits per real/imag."""
    return 2 * n_bits * N * r


# ---------------------------------------------------------------------------
# Lloyd-Max optimal scalar quantization + entropy coding (proposed feedback)
# ---------------------------------------------------------------------------

def design_lloyd_max(samples: np.ndarray, n_bits: int, n_iter: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Design a b-bit Lloyd-Max (Lloyd's algorithm) optimal scalar quantizer.

    Lloyd's algorithm iteratively finds the locally-optimal reproduction
    levels and decision boundaries for a fixed number of levels 2**n_bits,
    minimizing the mean-squared quantization error for the given sample
    distribution. Used to quantize the (small, strongly peaked) prediction
    residual with the lowest possible distortion at a given rate -- strictly
    better than a uniform quantizer on the same data.

    Parameters
    ----------
    samples : 1D real array of calibration data (residual entries).
    n_bits  : target bits per symbol -> 2**n_bits levels.
    n_iter  : Lloyd iterations.

    Returns
    -------
    levels     : (2**n_bits,) reproduction values.
    boundaries : (2**n_bits + 1,) decision bin edges (outer edges +/-inf).
    """
    samples = np.asarray(samples, dtype=np.float64)
    L = 2 ** n_bits
    # Init via uniform quantiles of the CDF (recommended Lloyd initialization).
    probs = np.linspace(0.0, 1.0, L + 1)
    boundaries = np.quantile(samples, probs)
    # Degenerate guard: constant data -> single level.
    if np.allclose(boundaries, boundaries[0]):
        levels = np.full(L, boundaries[0])
        boundaries = np.concatenate(
            [[-np.inf], np.full(L - 1, boundaries[0]), [np.inf]])
        return levels, boundaries
    levels = (boundaries[:-1] + boundaries[1:]) / 2.0
    for _ in range(n_iter):
        idx = np.digitize(samples, boundaries[1:-1])   # 0..L-1
        new_levels = np.empty(L)
        new_boundaries = np.empty(L + 1)
        new_boundaries[0] = -np.inf
        new_boundaries[-1] = np.inf
        for k in range(L):
            mask = idx == k
            if np.any(mask):
                new_levels[k] = samples[mask].mean()
            else:
                new_levels[k] = levels[k]
        for k in range(1, L):
            new_boundaries[k] = 0.5 * (new_levels[k - 1] + new_levels[k])
        levels, boundaries = new_levels, new_boundaries
    return levels, boundaries


def lloyd_quantize(x: np.ndarray, levels: np.ndarray, boundaries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 1D real array with a Lloyd-Max codebook.

    Returns (values, indices): the reproduction values and the integer index
    stream (which is what gets entropy-coded on the feedback link).
    """
    x = np.asarray(x, dtype=np.float64)
    idx = np.digitize(x, boundaries[1:-1])   # 0..L-1
    return levels[idx], idx


def entropy_bits_per_symbol(indices: np.ndarray, n_levels: int) -> float:
    """Empirical entropy (bits/symbol) of a quantizer index stream.

    The entropy rate is what an arithmetic coder achieves on the index stream
    when both ends share the offline-designed codebook (and hence its index
    distribution).
    """
    counts = np.bincount(np.asarray(indices).astype(np.int64), minlength=n_levels)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# ---------------------------------------------------------------------------
# Full-subspace scalar quantization (baseline "full CSI feedback")
# ---------------------------------------------------------------------------

def _uniform_quantize(x: np.ndarray, scale: float, n_bits: int) -> np.ndarray:
    """Uniform symmetric scalar quantizer mapping [-scale, scale] -> 2^n_bits levels."""
    if n_bits <= 0:
        return np.zeros_like(x)
    levels = 2 ** n_bits
    step = (2.0 * scale) / (levels - 1)
    idx = np.round((x + scale) / step)
    idx = np.clip(idx, 0, levels - 1)
    return -scale + idx * step


def quantize_full_subspace(V: np.ndarray, n_bits: int, scale: float) -> np.ndarray:
    """Quantize a full Grassmann point V (N x r complex) entry-wise.

    Both real and imaginary parts are quantized independently with n_bits
    each, over the fixed offline-designed symmetric range [-scale, scale].

    This models the classical "send the whole precoder every slot" feedback
    (e.g., an oversimplified Type-II-like scalar quantization). The bit count
    for this baseline is 2 * n_bits * N * r (see full_feedback_bit_count).
    """
    if n_bits <= 0:
        return V.copy()
    Vq = _uniform_quantize(np.real(V), scale, n_bits) \
        + 1j * _uniform_quantize(np.imag(V), scale, n_bits)
    return Vq


def full_feedback_bit_count(N: int, r: int, n_bits: int) -> int:
    """Bits to feed back a full N x r complex subspace, n_bits per real/imag entry."""
    return 2 * n_bits * N * r


# ---------------------------------------------------------------------------
# Sparse top-K residual quantization (proposed feedback)
# ---------------------------------------------------------------------------

def sparse_residual_bit_count(K: int, n_bits_value: int, n_total_real: int) -> int:
    """Bits for sparse residual feedback.

    We keep the K largest-magnitude entries of the 2*N*r real-valued flattened
    tangent (real + imaginary interleaved). For each kept entry we send:
      - an index  : ceil(log2(n_total_real)) bits
      - a value   : n_bits_value bits (uniform, symmetric range [-scale, scale])
    so total = K * (index_bits + n_bits_value).
    """
    index_bits = int(np.ceil(np.log2(max(n_total_real, 2))))
    return K * (index_bits + n_bits_value)


def sparse_quantize_tangent(
    tau: np.ndarray,
    K: int,
    n_bits_value: int,
    scale: float,
) -> np.ndarray:
    """Top-K sparse scalar quantization of a tangent residual tau (N x r complex).

    Flattens tau into real+imag parts, keeps the K entries with the largest
    magnitude (zeroing the rest), and uniformly quantizes the kept values over
    [-scale, scale] with n_bits_value bits each. The (index, value) pairs are
    what the UE feeds back; the BS reconstructs the same sparse tangent.

    Because the predictor already captures most of the subspace evolution, the
    residual is small and energy-concentrated, so a modest K recovers almost all
    of it -- yielding far fewer bits than quantizing the full subspace.
    """
    N, r = tau.shape
    half = N * r
    flat = np.concatenate([tau.real.flatten(), tau.imag.flatten()])
    n_total = flat.shape[0]
    K = min(K, n_total)

    if n_bits_value <= 0:
        q = np.zeros_like(flat)
    else:
        order = np.argsort(np.abs(flat))[::-1]
        keep = order[:K]
        q = np.zeros_like(flat)
        q[keep] = _uniform_quantize(flat[keep], scale, n_bits_value)

    real = q[:half].reshape(N, r)
    imag = q[half:].reshape(N, r)
    return real + 1j * imag


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------

def drift_metric(V_bs: np.ndarray, V_ue: np.ndarray) -> float:
    """Chordal distance between BS-side and UE-side predicted subspaces."""
    return chordal_distance(V_bs, V_ue)
#（注：内容由AI生成）
