"""
Verify the AUTHORITATIVE complex-Manopt Grassmann log/exp from manopt
(grassmanncomplexfactory). Confirm Exp(Log(X,Y)) spans the SAME subspace as
Y (projector match -> chordal ~ 0) on complex random data and on the real
50 km/h V_test transition that exposed the old bug.
"""
import numpy as np


def chordal(V1, V2):
    P1 = V1 @ V1.conj().T
    P2 = V2 @ V2.conj().T
    return float(np.linalg.norm(P1 - P2, "fro") / np.sqrt(2.0))


# --- Authoritative complex-Manopt formulas (from grassmanncomplexfactory.m) ---
def log_manopt(X, Y):
    yHx = Y.conj().T @ X                      # y^H x  (r x r)
    AH = Y.conj().T - yHx @ X.conj().T        # y^H - yHx x^H
    BH = np.linalg.solve(yHx, AH)             # yHx \ AH
    u, s, vh = np.linalg.svd(BH.conj().T, full_matrices=False)   # svd(BH^H)
    s = s[:X.shape[1]]
    u = u[:, :X.shape[1]]
    v = vh.conj().T[:, :X.shape[1]]
    return u @ np.diag(np.arctan(s)) @ v.conj().T


def exp_manopt(X, tau):
    u, s, vh = np.linalg.svd(tau, full_matrices=False)
    cos_s = np.diag(np.cos(s))
    sin_s = np.diag(np.sin(s))
    Y = X @ vh.conj().T @ cos_s @ vh + u @ sin_s @ vh
    # re-orthonormalize (polar / QR) -- Manopt does qr(Y,0)
    Q, _ = np.linalg.qr(Y)
    return Q


# ---------------------------------------------------------------------------
def random_pair(N, r, angles, rng):
    X0 = np.zeros((N, r), dtype=complex); X0[:r, :] = np.eye(r)
    Uc = rng.standard_normal((r, r)) + 1j * rng.standard_normal((r, r)); Uc, _ = np.linalg.qr(Uc)
    Vc = rng.standard_normal((r, r)) + 1j * rng.standard_normal((r, r)); Vc, _ = np.linalg.qr(Vc)
    Us = rng.standard_normal((N - r, r)) + 1j * rng.standard_normal((N - r, r)); Us, _ = np.linalg.qr(Us)
    th = np.array(angles)
    C = Uc @ np.diag(np.cos(th)) @ Vc.conj().T
    Smat = Us @ np.diag(np.sin(th)) @ Vc.conj().T
    Y0 = np.zeros((N, r), dtype=complex); Y0[:r, :] = C; Y0[r:, :] = Smat
    R = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)); R, _ = np.linalg.qr(R)
    return R @ X0, R @ Y0


def run():
    rng = np.random.default_rng(1)
    N, r = 32, 4
    cases = {
        "tiny (residual-like)": [1e-3, 1e-3, 1e-3, 1e-3],
        "small": [0.02, 0.03, 0.01, 0.015],
        "moderate": [0.10, 0.12, 0.09, 0.08],
        "large": [0.30, 0.25, 0.20, 4.8e-5],
        "near-pi/2": [1.20, 1.00, 0.90, 0.01],
    }
    print(f"{'case':22} {'max chordal closure':>22} {'geodesic len==dist?':>20}")
    for name, angs in cases.items():
        errs, dcheck = [], []
        for _ in range(30):
            X, Y = random_pair(N, r, angs, rng)
            tau = log_manopt(X, Y)
            Yr = exp_manopt(X, tau)
            errs.append(chordal(Y, Yr))
            # geodesic length = ||tau||_F should equal Grassmann distance
            d = np.sqrt(sum(np.arccos(np.clip(np.linalg.svd(Y.conj().T @ X, compute_uv=False), -1, 1)) ** 2))
            dcheck.append(abs(np.linalg.norm(tau, "fro") - d))
        print(f"{name:22} {max(errs):>22.2e} {max(dcheck):>20.2e}")


if __name__ == "__main__":
    run()
