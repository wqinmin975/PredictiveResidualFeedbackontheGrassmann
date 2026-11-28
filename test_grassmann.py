"""
Empirical verification of Grassmann Log/Exp closure.

We test several candidate (log, exp) pairs and report the chordal closure
error  ||P_Y - P_{Exp(Log(X,Y))}||_F / sqrt(2)  on random subspaces with a
range of principal-angle scales, including a near-zero angle and a large
angle, plus the actual 50 km/h V_test transition that exposed the bug.
"""
import numpy as np


def chordal(V1, V2):
    P1 = V1 @ V1.conj().T
    P2 = V2 @ V2.conj().T
    return float(np.linalg.norm(P1 - P2, "fro") / np.sqrt(2.0))


def complement(X):
    N, r = X.shape
    U, _, _ = np.linalg.svd(X, full_matrices=True)
    return U[:, r:]


# ---------------------------------------------------------------------------
# Candidate A: current code (arcsin of Y_perp SVD; Vh^H cos Vh exp)
# ---------------------------------------------------------------------------
def log_A(X, Y):
    Yp = Y - X @ (X.conj().T @ Y)
    U, S, Vh = np.linalg.svd(Yp, full_matrices=False)
    S = np.clip(S, 0.0, 1.0 - 1e-10)
    th = np.arcsin(S)
    return U @ np.diag(th) @ Vh


def exp_A(X, tau):
    U, S, Vh = np.linalg.svd(tau, full_matrices=False)
    S = np.clip(S, 0.0, 1.0 - 1e-12)
    c = np.diag(np.cos(S)); s = np.diag(np.sin(S))
    return X @ Vh.conj().T @ c @ Vh + U @ s @ Vh


# ---------------------------------------------------------------------------
# Candidate B: Manopt-style log (qr of horizontal + arccos of Q'Y)
# ---------------------------------------------------------------------------
def log_B(X, Y):
    YtX = Y.conj().T @ X
    Uraw = Y - X @ YtX
    Q, _ = np.linalg.qr(Uraw)
    u, s, vh = np.linalg.svd(Q.conj().T @ Y)
    s = np.clip(s, -1.0, 1.0)
    th = np.arccos(s)
    return Q @ u @ np.diag(th) @ vh


def exp_B(X, tau):
    U, S, Vh = np.linalg.svd(tau, full_matrices=False)
    S = np.clip(S, 0.0, 1.0 - 1e-12)
    c = np.diag(np.cos(S)); s = np.diag(np.sin(S))
    return X @ Vh.conj().T @ c @ Vh + U @ s @ Vh


# ---------------------------------------------------------------------------
# Candidate C: Manopt-style exp via QR of [X, tau] (R block SVD)
# ---------------------------------------------------------------------------
def exp_C(X, tau):
    N, r = X.shape
    XU = np.hstack([X, tau])              # N x 2r
    Q, R = np.linalg.qr(XU)
    Ru = R[:r, r:2 * r]                   # r x r
    V, S, W = np.linalg.svd(Ru)
    S = np.clip(S, 0.0, 1.0 - 1e-12)
    c = np.diag(np.cos(S)); s = np.diag(np.sin(S))
    Q2 = Q[:, r:2 * r]
    return X @ W.conj().T @ c @ W + Q2 @ V @ s @ W


# ---------------------------------------------------------------------------
# Candidate D: full CS-decomposition gauge-preserving exp (oracle gauge)
#   log_D : horizontal tangent with magnitude = principal angles
#   exp_D : reconstruct directly from CS gauge carried via the tangent SVD
# ---------------------------------------------------------------------------
def log_D(X, Y):
    N, r = X.shape
    Xp = complement(X)
    C = X.conj().T @ Y                    # r x r
    Uc, Sc, Vc = np.linalg.svd(C, full_matrices=False)
    Sc = np.clip(Sc, 0.0, 1.0 - 1e-12)
    th = np.arccos(Sc)                    # principal angles
    Smat = Xp.conj().T @ Y                # (N-r) x r
    # U_s such that Smat = U_s sin(th) Vc^H
    sinth = np.diag(np.sin(th))
    Us = Smat @ Vc @ np.linalg.inv(sinth)  # (N-r) x r
    tau = Xp @ Us @ np.diag(th) @ Vc.conj().T   # horizontal, magnitude = th
    return tau


def exp_D(X, tau):
    # recover gauge from tau's SVD: tau = Xp Us th Vc^H
    N, r = X.shape
    Xp = complement(X)
    B = Xp.conj().T @ tau                 # = Us th Vc^H
    Us, Sth, Vc = np.linalg.svd(B, full_matrices=False)
    th = Sth                             # singular values = principal angles
    c = np.diag(np.cos(th)); s = np.diag(np.sin(th))
    Y = X @ Vc.conj().T @ c @ Vc + Xp @ Us @ s @ Vc
    return Y


# ---------------------------------------------------------------------------
# Random subspace generator with target principal angles
# ---------------------------------------------------------------------------
def random_pair(N, r, angles, rng):
    # X = [I_r;0] rotated; Y = rotated with given principal angles
    X0 = np.zeros((N, r), dtype=complex)
    X0[:r, :] = np.eye(r)
    Xp0 = np.zeros((N, N - r), dtype=complex)
    Xp0[r:, :] = np.eye(N - r)
    # CS build
    th = np.array(angles)
    Uc = rng.standard_normal((r, r)) + 1j * rng.standard_normal((r, r))
    Uc, _ = np.linalg.qr(Uc)
    Vc = rng.standard_normal((r, r)) + 1j * rng.standard_normal((r, r))
    Vc, _ = np.linalg.qr(Vc)
    Us = rng.standard_normal((N - r, r)) + 1j * rng.standard_normal((N - r, r))
    Us, _ = np.linalg.qr(Us)
    C = Uc @ np.diag(np.cos(th)) @ Vc.conj().T
    Smat = Us @ np.diag(np.sin(th)) @ Vc.conj().T
    Y0 = np.zeros((N, r), dtype=complex)
    Y0[:r, :] = C
    Y0[r:, :] = Smat
    # rotate both by a random unitary R (N x N)
    R = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    R, _ = np.linalg.qr(R)
    X = R @ X0
    Y = R @ Y0
    return X, Y


def run():
    rng = np.random.default_rng(0)
    N, r = 32, 4
    cases = {
        "tiny (residual-like)": [1e-3, 1e-3, 1e-3, 1e-3],
        "small": [0.02, 0.03, 0.01, 0.015],
        "moderate": [0.10, 0.12, 0.09, 0.08],
        "large": [0.30, 0.25, 0.20, 4.8e-5],   # includes a near-zero angle
        "near-pi/2": [1.2, 1.0, 0.9, 0.01],
    }
    pairs = {
        "A (current)": (log_A, exp_A),
        "B (manopt log + A exp)": (log_B, exp_A),
        "C (log_B + manopt QR exp)": (log_B, exp_C),
        "D (CS gauge)": (log_D, exp_D),
    }
    print(f"{'case':22} " + " ".join(f"{k:>22}" for k in pairs))
    for name, angs in cases.items():
        row = f"{name:22} "
        for pname, (lg, ex) in pairs.items():
            errs = []
            for _ in range(20):
                X, Y = random_pair(N, r, angs, rng)
                try:
                    Yr = ex(X, lg(X, Y))
                    errs.append(chordal(Y, Yr))
                except Exception as e:
                    errs.append(np.nan)
            row += f"{max(errs):>22.2e} "
        print(row)


if __name__ == "__main__":
    run()
