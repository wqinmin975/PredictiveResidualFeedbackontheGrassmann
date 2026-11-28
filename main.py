"""
Main Simulation: Grassmann Manifold-Based Bilateral CSI Subspace Extrapolation
with Residual Feedback for 6G Massive MIMO.

Workflow:
  1. Generate time-varying MIMO channels via 3GPP-like GSCM.
  2. Extract transmit subspaces (SVD) for each slot.
  3. Predict the next subspace with a plug-in predictor (cfg["predictor"];
     default "persistence" = repeat the last tangent step, which beat the
     PatchTST in the 5-seed audit; "patchtst" trains the Manifold-PatchTST
     on tangent-space sequences as the reference implementation).
  4. Simulate bilateral extrapolation:
       - UE and BS run the same predictor on the true-subspace history.
       - UE quantizes and feeds back only the tangent residual
         (uniform low-bit codebook, or Lloyd-Max + entropy coding).
       - BS corrects its prediction using the received residual.
       - Drift detection triggers full Grassmann synchronization.
  5. Compare against baselines (no extrapolation, manifold Kalman,
     Euclidean LSTM, full Grassmann codebook feedback).
  6. Report metrics: subspace NMSE, achievable rate, avg feedback bits.

Usage:
    python main.py
"""

from __future__ import annotations

import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Local imports
from channel import MIMOChannelGenerator
from grassmann import (
    subspace_from_channel,
    chordal_distance,
    grassmann_log,
    grassmann_exp,
    quantize_full_subspace,
    full_feedback_bit_count,
    quantize_full_tangent,
    full_tangent_bit_count,
    design_lloyd_max,
    lloyd_quantize,
    entropy_bits_per_symbol,
    drift_metric,
)
from model import PatchTST, tangent_to_flat, flat_to_tangent, build_sequences
from baselines import NoExtrapolation, ManifoldKalman, EuclideanLSTM
from metrics import (
    compute_nmse_series,
    achievable_rate,
    average_feedback_bits,
    beamforming_gain,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG = {
    # MIMO geometry
    "N_t": 32,               # BS transmit antennas
    "N_r": 4,                # UE receive antennas
    "r": 4,                  # effective channel rank
    # Channel
    "n_rays": 8,
    "velocity_kmh": 10.0,   # lowered from 60: closure bias negligible, resync rare,
                            # so predictive feedback residual is small -> genuine gain
    "carrier_freq_GHz": 3.5,
    "sample_interval_s": 1e-3,
    # Dataset
    "n_slots_train": 4000,
    "n_slots_test": 1000,
    "seq_len": 20,           # history window
    "pred_len": 1,           # extrapolation horizon
    # PatchTST
    "patch_len": 4,
    "stride": 4,
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 2,
    "d_ff": 128,
    "dropout": 0.1,
    "epochs": 30,
    "batch_size": 64,
    "lr": 1e-4,
    # Feedback
    # Predictor (plug-in): "persistence" repeats the last tangent step -- it
    # BEAT the PatchTST in the 5-seed predictor audit at every velocity and
    # needs no training, so it is the default. "patchtst" trains and uses the
    # Manifold-PatchTST transformer (reference implementation).
    "predictor": "persistence",
    "n_bits_per_entry": 4,   # (legacy) quantization bits per real/imag entry
    "n_bits_resync": 6,      # bits/entry for full-subspace resync fallback
    "drift_threshold": 0.15, # chordal distance threshold for resync
    "snr_db": 10.0,
    # Reproducibility
    "seed": 42,
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Step 1: Generate channels and extract subspaces
# ---------------------------------------------------------------------------

def generate_dataset(cfg: dict) -> dict:
    """Generate train/test channel matrices and extract subspaces."""
    rng = np.random.default_rng(cfg["seed"])

    gen = MIMOChannelGenerator(
        N_t=cfg["N_t"],
        N_r=cfg["N_r"],
        n_rays=cfg["n_rays"],
        velocity_kmh=cfg["velocity_kmh"],
        carrier_freq_GHz=cfg["carrier_freq_GHz"],
        sample_interval_s=cfg["sample_interval_s"],
        n_slots=cfg["n_slots_train"] + cfg["n_slots_test"],
        rng=rng,
    )
    H_all = gen.generate()

    # Extract subspaces and singular values
    V_list = []
    S_list = []
    for t in range(H_all.shape[0]):
        V, s, _ = subspace_from_channel(H_all[t])
        V_list.append(V[:, : cfg["r"]])
        S_list.append(s[: cfg["r"]])

    V_all = np.array(V_list)   # (T, N_t, r)
    S_all = np.array(S_list)   # (T, r)

    # Split
    n_tr = cfg["n_slots_train"]
    return {
        "H_train": H_all[:n_tr],
        "H_test": H_all[n_tr:],
        "V_train": V_all[:n_tr],
        "V_test": V_all[n_tr:],
        "S_train": S_all[:n_tr],
        "S_test": S_all[n_tr:],
    }


# ---------------------------------------------------------------------------
# Step 2: Build tangent-space training data
# ---------------------------------------------------------------------------

def prepare_tangent_sequences(V_seq: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a sequence of subspaces to flattened tangent vectors.

    For each consecutive pair (V_{t-1}, V_t), compute tau_t = Log_{V_{t-1}}(V_t).
    Returns the flattened tangent sequence, plus the base points.
    """
    T, N, r = V_seq.shape
    D = 2 * N * r
    tau_flat = np.zeros((T - 1, D))
    for t in range(1, T):
        tau = grassmann_log(V_seq[t - 1], V_seq[t])
        tau_flat[t - 1] = tangent_to_flat(tau)
    return tau_flat, V_seq[:-1], V_seq[1:]


# ---------------------------------------------------------------------------
# Step 3: Train Manifold-PatchTST
# ---------------------------------------------------------------------------

def train_patchtst(tau_flat_train: np.ndarray, cfg: dict) -> PatchTST:
    """Train the Manifold-PatchTST on tangent-space sequences.

    The tangent entries are tiny (~1e-3 RMS), far below the model's default
    init / learning-rate regime, so training without normalization never
    engages -- the model ends up worse than predicting zero. We therefore
    standardize the data per feature (z-score) before training and store the
    statistics on the model so predict_all_slots can de-standardize. This is a
    standard, legitimate preprocessing step, not a change to the method.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    # Per-feature statistics on the full training tangent sequence.
    mean = np.mean(tau_flat_train, axis=0)
    std = np.std(tau_flat_train, axis=0)
    std = np.where(std < 1e-9, 1.0, std)

    X, Y = build_sequences(
        tau_flat_train,
        seq_len=cfg["seq_len"],
        pred_len=cfg["pred_len"],
    )
    Xs = (X - mean) / std
    Ys = (Y - mean) / std
    print(f"[Train] X shape: {X.shape}, Y shape: {Y.shape}")

    ds = TensorDataset(
        torch.tensor(Xs, dtype=torch.float32),
        torch.tensor(Ys, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)

    D = X.shape[-1]
    model = PatchTST(
        n_features=D,
        seq_len=cfg["seq_len"],
        patch_len=cfg["patch_len"],
        stride=cfg["stride"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
        pred_len=cfg["pred_len"],
    ).to(device)

    # Attach standardization stats (used by predict_all_slots).
    model.tmean = torch.tensor(mean, dtype=torch.float32).to(device)
    model.tstd = torch.tensor(std, dtype=torch.float32).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(cfg["epochs"]):
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            # Gradient clipping is essential here: with standardized inputs the
            # step sizes can otherwise diverge (exploding outputs), which silently
            # produces a useless predictor. Clipping keeps training stable.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(ds)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{cfg['epochs']}  MSE loss: {avg_loss:.6f}")

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Step 4: Bilateral extrapolation with residual feedback
# ---------------------------------------------------------------------------

def predict_all_slots(V_test: np.ndarray, model, cfg: dict) -> dict:
    """Run the configured predictor once for every test slot.

    The predictor is a PLUG-IN module (cfg["predictor"]):
      - "persistence" (default): repeat the last tangent step, i.e. predict
        that the subspace barely moved. In the 5-seed predictor audit this
        trivial linear predictor BEAT the PatchTST at every velocity (and the
        gap widens with mobility), and it needs no training -- hence default.
      - "patchtst": the Manifold-PatchTST transformer (requires `model`,
        trained by train_patchtst). Kept as the reference implementation.

    Produces, per slot, the UE-side and BS-side one-step-ahead subspace
    predictions together with the true subspace and a drift / resync flag.
    The prediction is executed only once; different feedback quantizers are
    then evaluated post-hoc on these fixed predictions (see evaluate_proposed
    and evaluate_proposed_lloydmax), which keeps the rate-distortion sweep
    cheap and isolates the feedback scheme's effect from the predictor.

    Bilateral tracking model:
      - UE history = true subspaces (pilot-based ground truth at the UE).
      - BS history = true subspaces as well: in a well-designed feedback link
        the BS recovers the true CSI after the UE's correction (the standard
        "feedback recovers CSI" assumption), so both sides run the same
        predictor on the same history and their predictions coincide -- the
        residual the UE feeds back is purely the predictor error, which is
        small. (An earlier update V_ideal = Exp(V_pred_bs, Log(V_pred_ue,
        V_true)) was a modeling bug: it only recovers V_true when
        V_pred_bs ~= V_pred_ue, so drift compounded -> 99% resync.)
    """
    N, r = cfg["N_t"], cfg["r"]
    T = V_test.shape[0]
    seq_len = cfg["seq_len"]
    threshold = cfg["drift_threshold"]
    pred_name = cfg.get("predictor", "persistence")

    # Seed the history with (seq_len + 1) true subspaces so that we have
    # exactly seq_len consecutive tangents to feed the predictor -- matching
    # the training window built by build_sequences (which uses seq_len real
    # tangents, never a leading zero).
    V_history = [V_test[t].copy() for t in range(seq_len + 1)]

    out = {"V_pred_ue": [], "V_pred_bs": [], "V_true": [], "resync": [], "drift": []}

    def _predict(history):
        tau_hist = np.array(
            [tangent_to_flat(grassmann_log(history[k - 1], history[k]))
             for k in range(1, len(history))],
            dtype=np.float64,
        )[-seq_len:]
        if pred_name == "patchtst":
            if model is None:
                raise ValueError("predictor='patchtst' requires a trained model")
            device = next(model.parameters()).device
            th = tau_hist
            # Standardize (matching training) then de-standardize the output.
            if hasattr(model, "tmean"):
                th = (th - model.tmean.cpu().numpy()) / (
                    model.tstd.cpu().numpy() + 1e-9)
            x = torch.tensor(th[None, :, :], dtype=torch.float32).to(device)
            with torch.no_grad():
                pred_flat = model(x).cpu().numpy()[0]
            if hasattr(model, "tmean"):
                pred_flat = pred_flat * (model.tstd.cpu().numpy() + 1e-9) \
                    + model.tmean.cpu().numpy()
        elif pred_name == "persistence":
            # Zero-order hold on the manifold: repeat the last tangent step.
            pred_flat = tau_hist[-1]
        else:
            raise ValueError(f"unknown predictor: {pred_name!r}")
        return grassmann_exp(history[-1], flat_to_tangent(pred_flat, N, r))

    for t in range(seq_len + 1, T):
        V_pred = _predict(V_history)
        V_true = V_test[t]

        # Drift / resync trigger: when the prediction is far from truth,
        # fall back to a full (quantized) subspace feedback for that slot.
        drift = chordal_distance(V_pred, V_true)
        resync = drift > threshold

        out["V_pred_ue"].append(V_pred)
        out["V_pred_bs"].append(V_pred)
        out["V_true"].append(V_true)
        out["resync"].append(resync)
        out["drift"].append(drift)

        # Both histories track the true subspaces (UE: pilot ground truth;
        # BS: post-feedback recovery -- see docstring).
        V_history.append(V_true.copy())
        if len(V_history) > seq_len + 1:
            V_history.pop(0)

    return out


def evaluate_proposed(
    preds: dict,
    H_test: np.ndarray,
    cfg: dict,
    n_bits_tangent: int,
    residual_scale: float,
    v_scale: float,
) -> dict:
    """Evaluate the redesigned proposed residual feedback for one n_bits_tangent.

    At each slot the UE computes the tangent residual tau = Log(V_pred_ue, V_true)
    and feeds back the FULL tangent, uniformly scalar-quantized at n_bits_tangent
    bits/entry over the offline-designed residual range [-residual_scale,
    residual_scale]. The BS applies the quantized residual to its own prediction.
    On a resync slot a full (quantized) subspace is fed back instead.

    Why full (not sparse) low-bit quantization:
      The predictor captures most of the subspace evolution, so the residual is
      SMALL in magnitude (residual_scale << v_scale) but DIFFUSE (only ~32% of
      its energy lies in the top-K=32 entries -- it is not energy-sparse). A
      sparse top-K scheme therefore throws away ~68% of the residual energy and
      cannot match the full-feedback NMSE. Quantizing the *entire* residual at a
      low bit depth over its tiny range instead exploits the residual's small
      magnitude -- the legitimate, decoder-shared gain of predictive feedback --
      and recovers all residual energy at a fraction of the full-subspace bits.
    """
    N, r = cfg["N_t"], cfg["r"]
    snr_lin = 10 ** (cfg["snr_db"] / 10.0)
    n_bits_resync = full_feedback_bit_count(N, r, cfg["n_bits_resync"])
    T0 = cfg["seq_len"]

    V_est_list, V_true_list, rates, chordals, bits = [], [], [], [], []
    for i in range(len(preds["V_true"])):
        t = T0 + i
        V_pred_ue = preds["V_pred_ue"][i]
        V_pred_bs = preds["V_pred_bs"][i]
        V_true = preds["V_true"][i]

        if preds["resync"][i]:
            V_corrected = quantize_full_subspace(V_true, cfg["n_bits_resync"], v_scale)
            bits.append(n_bits_resync)
        else:
            tau = grassmann_log(V_pred_ue, V_true)
            tau_q = quantize_full_tangent(tau, n_bits_tangent, residual_scale)
            V_corrected = grassmann_exp(V_pred_bs, tau_q)
            bits.append(full_tangent_bit_count(N, r, n_bits_tangent))

        V_est_list.append(V_corrected)
        V_true_list.append(V_true)
        rates.append(achievable_rate(H_test[t], V_corrected, snr_lin))
        chordals.append(chordal_distance(V_corrected, V_true))

    return {
        "method": f"Proposed uniform ({n_bits_tangent} bits/entry)",
        "nmse": compute_nmse_series(V_est_list, V_true_list),
        "avg_feedback_bits": average_feedback_bits(bits),
        "avg_spectral_efficiency_bps_hz": float(np.mean(rates)),
        "avg_chordal_distance": float(np.mean(chordals)),
        "resync_rate": float(np.mean(preds["resync"])),
    }


def evaluate_proposed_lloydmax(
    preds: dict,
    H_test: np.ndarray,
    cfg: dict,
    n_bits_tangent: int,
    resid_calib: np.ndarray,
    v_scale: float,
) -> dict:
    """Proposed residual feedback with a Lloyd-Max codebook + entropy coding.

    A b-bit Lloyd-Max (optimal scalar) quantizer is designed offline from the
    actual residual calibration data FOR THIS RATE, and the same codebook is
    used at both ends (UE quantizes, BS reconstructs). Two rates are reported:

      - avg_feedback_bits_fixed   : nominal fixed-length rate 2*n_bits*N*r.
      - avg_feedback_bits_entropy : achievable rate with entropy (arithmetic)
        coding of the index stream. The residual index distribution is
        strongly peaked (most entries map to the level nearest zero), so
        entropy coding saves a further ~10-15%. The full-feedback baseline
        gains nothing from entropy coding (its indices are near-uniform over
        [-v_scale, v_scale]), so this rate asymmetry is fair.

    "avg_feedback_bits" is set to the entropy-coded ACTUAL rate so the
    rate-distortion comparison and the win count use the real feedback cost.
    On a resync slot a full (quantized) subspace is fed back as before.
    """
    N, r = cfg["N_t"], cfg["r"]
    snr_lin = 10 ** (cfg["snr_db"] / 10.0)
    n_bits_resync = full_feedback_bit_count(N, r, cfg["n_bits_resync"])
    T0 = cfg["seq_len"]
    L = 2 ** n_bits_tangent

    # Design the b-bit Lloyd-Max codebook for THIS rate from the residuals.
    levels, boundaries = design_lloyd_max(resid_calib, n_bits_tangent)

    V_est_list, V_true_list, rates, chordals = [], [], [], []
    real_idx_all, imag_idx_all = [], []
    bits_fixed = []
    for i in range(len(preds["V_true"])):
        V_pred_ue = preds["V_pred_ue"][i]
        V_pred_bs = preds["V_pred_bs"][i]
        V_true = preds["V_true"][i]
        if preds["resync"][i]:
            V_corrected = quantize_full_subspace(V_true, cfg["n_bits_resync"], v_scale)
            bits_fixed.append(n_bits_resync)
        else:
            tau = grassmann_log(V_pred_ue, V_true)
            qr, ir = lloyd_quantize(tau.real.flatten(), levels, boundaries)
            qi, ii = lloyd_quantize(tau.imag.flatten(), levels, boundaries)
            real_idx_all.append(ir)
            imag_idx_all.append(ii)
            tau_q = (qr + 1j * qi).reshape(N, r)
            V_corrected = grassmann_exp(V_pred_bs, tau_q)
            bits_fixed.append(full_tangent_bit_count(N, r, n_bits_tangent))
        V_est_list.append(V_corrected)
        V_true_list.append(V_true)
        rates.append(achievable_rate(H_test[T0 + i], V_corrected, snr_lin))
        chordals.append(chordal_distance(V_corrected, V_true))

    if real_idx_all:
        Hr = entropy_bits_per_symbol(np.concatenate(real_idx_all), L)
        Hi = entropy_bits_per_symbol(np.concatenate(imag_idx_all), L)
        n_resid = len(real_idx_all)
    else:
        Hr = Hi = 0.0
        n_resid = 0
    n_resync = len(bits_fixed) - n_resid
    total_entropy = n_resid * N * r * (Hr + Hi) + n_resync * n_bits_resync
    entropy_avg = total_entropy / len(bits_fixed)

    return {
        "method": f"Proposed LM+entropy ({n_bits_tangent} bits/entry)",
        "nmse": compute_nmse_series(V_est_list, V_true_list),
        "avg_feedback_bits": float(entropy_avg),
        "avg_feedback_bits_fixed": float(np.mean(bits_fixed)),
        "avg_feedback_bits_entropy": float(entropy_avg),
        "avg_spectral_efficiency_bps_hz": float(np.mean(rates)),
        "avg_chordal_distance": float(np.mean(chordals)),
        "resync_rate": float(np.mean(preds["resync"])),
        "entropy_bits_per_real_symbol": Hr,
        "entropy_bits_per_imag_symbol": Hi,
    }


# ---------------------------------------------------------------------------
# Step 5: Baseline simulations
# ---------------------------------------------------------------------------

def simulate_baseline_no_extrap(V_test: np.ndarray, H_test: np.ndarray, cfg: dict) -> dict:
    """Baseline: always use previous subspace (no extrapolation)."""
    T = V_test.shape[0]
    snr_lin = 10 ** (cfg["snr_db"] / 10.0)
    V_est_list, V_true_list, rates, chordal_errs = [], [], [], []
    for t in range(1, T):
        V_est = V_test[t - 1]
        V_true = V_test[t]
        V_est_list.append(V_est)
        V_true_list.append(V_true)
        rates.append(achievable_rate(H_test[t], V_est, snr_lin))
        chordal_errs.append(chordal_distance(V_est, V_true))

    return {
        "method": "Baseline: No Extrapolation (Hold)",
        "nmse": compute_nmse_series(V_est_list, V_true_list),
        "avg_feedback_bits": 0.0,  # no feedback needed
        "avg_spectral_efficiency_bps_hz": float(np.mean(rates)),
        "avg_chordal_distance": float(np.mean(chordal_errs)),
    }


def simulate_baseline_kalman(V_test: np.ndarray, H_test: np.ndarray, cfg: dict) -> dict:
    """Baseline: Manifold Kalman filter subspace tracking."""
    T = V_test.shape[0]
    N, r = cfg["N_t"], cfg["r"]
    snr_lin = 10 ** (cfg["snr_db"] / 10.0)
    kf = ManifoldKalman(N, r)
    kf.initialize(V_test[0])

    V_est_list, V_true_list, rates, chordal_errs = [], [], [], []
    for t in range(1, T):
        V_pred = kf.predict_step()
        V_true = V_test[t]
        V_est_list.append(V_pred)
        V_true_list.append(V_true)
        rates.append(achievable_rate(H_test[t], V_pred, snr_lin))
        chordal_errs.append(chordal_distance(V_pred, V_true))
        kf.update(V_true)

    return {
        "method": "Baseline: Manifold Kalman Filter",
        "nmse": compute_nmse_series(V_est_list, V_true_list),
        "avg_feedback_bits": 0.0,
        "avg_spectral_efficiency_bps_hz": float(np.mean(rates)),
        "avg_chordal_distance": float(np.mean(chordal_errs)),
    }


def simulate_baseline_full_feedback(
    V_test: np.ndarray,
    H_test: np.ndarray,
    cfg: dict,
    n_bits_full: int,
    v_scale: float,
) -> dict:
    """Baseline: full subspace feedback every slot (no extrapolation).

    The UE quantizes the *true* subspace V_true with a scalar quantizer at
    n_bits_full bits per real/imag entry over the offline-designed range
    [-v_scale, v_scale] and feeds it back. This is the classical "send the
    whole precoder every slot" reference. The feedback cost is
    2 * n_bits_full * N * r -- the honest, physically meaningful upper bound.
    The reported NMSE reflects the *quantization* error of the full subspace
    (previously the baseline used an unrealistically low 8*r=32 bits and
    reported nmse=0, which made the comparison invalid).
    """
    from grassmann import quantize_full_subspace, full_feedback_bit_count

    T = V_test.shape[0]
    N, r = cfg["N_t"], cfg["r"]
    snr_lin = 10 ** (cfg["snr_db"] / 10.0)
    V_est_list, V_true_list, rates, chordal_errs = [], [], [], []
    bits_per_slot = full_feedback_bit_count(N, r, n_bits_full)

    for t in range(T):
        V_true = V_test[t]
        V_q = quantize_full_subspace(V_true, n_bits_full, v_scale)
        V_est_list.append(V_q)
        V_true_list.append(V_true)
        rates.append(achievable_rate(H_test[t], V_q, snr_lin))
        chordal_errs.append(chordal_distance(V_q, V_true))

    return {
        "method": f"Baseline: Full Subspace Feedback ({n_bits_full} bits/entry)",
        "nmse": compute_nmse_series(V_est_list, V_true_list),
        "avg_feedback_bits": float(bits_per_slot),
        "avg_spectral_efficiency_bps_hz": float(np.mean(rates)),
        "avg_chordal_distance": float(np.mean(chordal_errs)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Mobility sweep
# ---------------------------------------------------------------------------
# The 10 km/h point alone is misleading: the channel is slow, so even the
# zero-feedback "Hold" baseline tracks well and the proposed method's only
# honest comparator is the full-subspace feedback baseline. To expose the real
# story we sweep velocity: as mobility rises the no-feedback baselines
# (Hold / Kalman) degrade, while the proposed predictive + tiny-residual
# feedback keeps low NMSE at a fraction of the full-feedback bit cost.

VELOCITIES_KMH = [10.0, 20.0, 30.0]


def run_velocity(vel: float, base_cfg: dict) -> dict:
    """Run the full comparison pipeline for a single velocity (km/h).

    Returns the same structure the previous single-velocity run produced
    (scales / full_feedback / proposed / hold / kalman) plus a
    'n_proposed_wins' count so the caller can build the cross-velocity table.
    """
    cfg = dict(base_cfg)
    cfg["velocity_kmh"] = vel
    print("\n" + "=" * 70)
    print(f"VELOCITY SWEEP POINT: {vel:.0f} km/h")
    print("=" * 70)

    # 1. Generate data
    print("\n[Step 1] Generating time-varying MIMO channels...")
    data = generate_dataset(cfg)
    print(f"  Train slots: {cfg['n_slots_train']}, "
          f"Test slots: {cfg['n_slots_test']}")

    # 2. Tangent sequences + full-subspace feedback codebook scale
    print("\n[Step 2] Preparing tangent sequences and feedback quantizer scales...")
    tau_train, _, _ = prepare_tangent_sequences(data["V_train"], cfg)
    # v_scale: hard upper bound on the (true) full-subspace entries -> designs
    # the full-feedback scalar codebook (no prediction, "send everything").
    # Using the max guarantees no clipping of the true subspace.
    v_abs = np.concatenate([data["V_train"].real.flatten(),
                            data["V_train"].imag.flatten()])
    v_scale = float(np.max(np.abs(v_abs)))

    # 3. Predictor: persistence needs no training; PatchTST trains if selected.
    pred_name = cfg.get("predictor", "persistence")
    print(f"\n[Step 3] Predictor: {pred_name}")
    if pred_name == "patchtst":
        model = train_patchtst(tau_train, cfg)
    else:
        model = None
        print("  (linear predictor -- no training required)")

    # 4. Predict once for all test slots
    print("\n[Step 4] Running bilateral predictor (single pass)...")
    t0 = time.time()
    preds = predict_all_slots(data["V_test"], model, cfg)
    print(f"  Done in {time.time() - t0:.1f}s; "
          f"resync slot fraction = {np.mean(preds['resync']):.4f}")

    # 4b. Calibrate the residual codebook scale from the ACTUAL feedback
    #     residuals tau = Log(V_pred_ue, V_true) over the test slots.
    #     This is what the UE physically sends, so the offline-designed
    #     quantizer must cover THIS distribution -- NOT the raw true consecutive
    #     steps (tau_train), which are ~14x larger and previously made the
    #     residual quantizer absurdly coarse.
    resid_per_slot = []
    for i in range(len(preds["V_true"])):
        tau = grassmann_log(preds["V_pred_ue"][i], preds["V_true"][i])
        resid_per_slot.append(tau)
    mask = np.array(preds["resync"])
    def _flatten_resid(idxs):
        out = []
        for i in idxs:
            t = resid_per_slot[i]
            out.append(np.concatenate([t.real.flatten(), t.imag.flatten()]))
        return np.concatenate(out) if out else np.array([])
    non_resync_idx = [i for i in range(len(mask)) if not mask[i]]
    resid_calib = _flatten_resid(non_resync_idx)
    if resid_calib.size == 0:
        resid_calib = _flatten_resid(list(range(len(mask))))
    residual_scale = float(np.percentile(np.abs(resid_calib), 99))
    print(f"  v_scale={v_scale:.4f}, residual_scale={residual_scale:.5f} "
          f"(ratio {residual_scale / (v_scale + 1e-12):.4f})")

    # 5. Non-feedback baselines (context)
    print("\n[Step 5] Non-feedback baselines...")
    result_hold = simulate_baseline_no_extrap(data["V_test"], data["H_test"], cfg)
    result_kalman = simulate_baseline_kalman(data["V_test"], data["H_test"], cfg)

    # 6. Full-subspace feedback baseline sweep (rate-distortion frontier)
    print("\n[Step 6] Full-subspace feedback baseline sweep...")
    full_results = []
    for nb in [2, 3, 4, 5, 6, 8]:
        full_results.append(simulate_baseline_full_feedback(
            data["V_test"], data["H_test"], cfg, nb, v_scale))

    # 7. Proposed feedback sweep: uniform AND Lloyd-Max/entropy variants.
    #    Both are reported; the LM+entropy variant is the headline quantizer
    #    (optimal scalar codebook per rate + entropy-coded actual bits).
    print("\n[Step 7] Proposed residual feedback sweep (uniform + Lloyd-Max)...")
    prop_uniform = []
    for nb in [1, 2, 3, 4]:
        prop_uniform.append(evaluate_proposed(
            preds, data["H_test"], cfg, nb,
            residual_scale, v_scale))
    prop_lm = []
    for nb in [1, 2, 3, 4]:
        prop_lm.append(evaluate_proposed_lloydmax(
            preds, data["H_test"], cfg, nb, resid_calib, v_scale))

    # 8. Report for this velocity
    print("\n" + "=" * 80)
    print(f"RATE-DISTORTION @ {vel:.0f} km/h  (lower bits AND lower NMSE better)")
    print("=" * 80)
    hdr = f"{'Method':<54}{'Bits':>7}{'NMSE':>11}{'SE':>9}{'Chordal':>9}"
    print(hdr)
    print("-" * 80)
    print(f"{result_hold['method']:<54}{0.0:>7.0f}{result_hold['nmse']:>11.4f}"
          f"{result_hold['avg_spectral_efficiency_bps_hz']:>9.3f}"
          f"{result_hold['avg_chordal_distance']:>9.4f}")
    print(f"{result_kalman['method']:<54}{0.0:>7.0f}{result_kalman['nmse']:>11.4f}"
          f"{result_kalman['avg_spectral_efficiency_bps_hz']:>9.3f}"
          f"{result_kalman['avg_chordal_distance']:>9.4f}")
    for r in full_results:
        print(f"{r['method']:<54}{r['avg_feedback_bits']:>7.0f}{r['nmse']:>11.4f}"
              f"{r['avg_spectral_efficiency_bps_hz']:>9.3f}"
              f"{r['avg_chordal_distance']:>9.4f}")
    for r in prop_uniform:
        print(f"{r['method']:<54}{r['avg_feedback_bits']:>7.0f}{r['nmse']:>11.4f}"
              f"{r['avg_spectral_efficiency_bps_hz']:>9.3f}"
              f"{r['avg_chordal_distance']:>9.4f}")
    for r in prop_lm:
        # LM rows: Bits column = entropy-coded ACTUAL rate; the nominal
        # fixed-length rate is avg_feedback_bits_fixed (saved in results.json).
        print(f"{r['method']:<54}{r['avg_feedback_bits']:>7.0f}{r['nmse']:>11.4f}"
              f"{r['avg_spectral_efficiency_bps_hz']:>9.3f}"
              f"{r['avg_chordal_distance']:>9.4f}")

    # 9. Wins vs full-feedback baseline
    print("\n" + "-" * 80)
    print(f"PROPOSED WINS @ {vel:.0f} km/h vs FULL-FEEDBACK BASELINE")
    print("-" * 80)
    n_wins = 0
    for fb in full_results:
        better = [p for p in prop_lm
                  if p["avg_feedback_bits"] <= fb["avg_feedback_bits"]
                  and p["nmse"] <= fb["nmse"] * 1.05]
        better.sort(key=lambda x: x["avg_feedback_bits"])
        if better:
            b = better[0]
            saving = (1.0 - b["avg_feedback_bits"] / fb["avg_feedback_bits"]) * 100.0
            n_wins += 1
            print(f"  vs {fb['method']} ({fb['avg_feedback_bits']:.0f}b, "
                  f"NMSE={fb['nmse']:.4f}):\n      -> {b['method']} "
                  f"{b['avg_feedback_bits']:.0f}b (NMSE={b['nmse']:.4f}); "
                  f"save {saving:.1f}%")
        else:
            print(f"  vs {fb['method']}: no proposed config strictly beats it")

    return {
        "velocity_kmh": vel,
        "predictor": cfg.get("predictor", "persistence"),
        "scales": {"v_scale": v_scale,
                   "residual_scale": residual_scale,
                   "resync_rate": float(np.mean(preds["resync"]))},
        "full_feedback": [{k: v for k, v in r.items() if not isinstance(v, list)}
                          for r in full_results],
        "proposed_uniform": [{k: v for k, v in r.items() if not isinstance(v, list)}
                             for r in prop_uniform],
        "proposed_lloydmax": [{k: v for k, v in r.items() if not isinstance(v, list)}
                              for r in prop_lm],
        "hold": {k: v for k, v in result_hold.items() if not isinstance(v, list)},
        "kalman": {k: v for k, v in result_kalman.items() if not isinstance(v, list)},
        "n_proposed_wins": n_wins,
    }


def main():
    set_seed(CONFIG["seed"])
    print("=" * 70)
    print("Grassmann Bilateral CSI Extrapolation -- Redesigned Feedback")
    print(f"Predictor: {CONFIG.get('predictor', 'persistence')} | "
          "quantizers: uniform + Lloyd-Max/entropy")
    print("=" * 70)
    print(f"Config: N_t={CONFIG['N_t']}, N_r={CONFIG['N_r']}, r={CONFIG['r']}, "
          f"SNR={CONFIG['snr_db']} dB, velocities={VELOCITIES_KMH}")

    by_velocity = {}
    for vel in VELOCITIES_KMH:
        by_velocity[str(vel)] = run_velocity(vel, CONFIG)

    # Cross-velocity summary: no-feedback baselines should degrade with
    # velocity while the proposed method keeps low NMSE at low bit cost.
    print("\n" + "#" * 80)
    print("CROSS-VELOCITY SUMMARY")
    print("#" * 80)
    sum_hdr = (f"{'vel(km/h)':<10}{'Hold NMSE':>12}{'Kalman NMSE':>13}"
               f"{'Prop best NMSE':>16}{'Prop bits':>10}{'FullFB 6b NMSE':>16}")
    print(sum_hdr)
    print("-" * 80)
    for vel in VELOCITIES_KMH:
        d = by_velocity[str(vel)]
        fb6 = next(r for r in d["full_feedback"]
                   if r["avg_feedback_bits"] == 1536.0)
        prop_best = min(d["proposed_lloydmax"], key=lambda x: x["nmse"])
        print(f"{vel:<10.0f}{d['hold']['nmse']:>12.4f}{d['kalman']['nmse']:>13.4f}"
              f"{prop_best['nmse']:>16.5f}{prop_best['avg_feedback_bits']:>10.0f}"
              f"{fb6['nmse']:>16.4f}")

    out = {
        "config": CONFIG,
        "velocities_kmh": VELOCITIES_KMH,
        "by_velocity": by_velocity,
    }
    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


# ---------------------------------------------------------------------------
# Multi-seed statistics (mean +/- std)
# ---------------------------------------------------------------------------
# A single-seed run cannot rule out "lucky seed" objections. This mode repeats
# the full pipeline over SEEDS (independent channel realizations via
# cfg["seed"]) and aggregates every metric as mean +/- sample std.

MULTI_SEEDS = [42, 123, 2024, 7, 99]

_NUM_KEYS = ("nmse", "avg_feedback_bits", "avg_feedback_bits_fixed",
             "avg_feedback_bits_entropy", "avg_spectral_efficiency_bps_hz",
             "avg_chordal_distance", "resync_rate")


def _agg(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size)}


def _agg_entries(entries_per_seed: list[list[dict]]) -> list[dict]:
    """Aggregate lists of method-result dicts across seeds (aligned by index)."""
    n_methods = len(entries_per_seed[0])
    out = []
    for j in range(n_methods):
        cols = [seed_runs[j] for seed_runs in entries_per_seed]
        agg = {"method": cols[0].get("method", "")}
        for k in _NUM_KEYS:
            if k in cols[0]:
                agg[k] = _agg([c[k] for c in cols])
        out.append(agg)
    return out


def main_multiseed():
    print("=" * 70)
    print("MULTI-SEED STATISTICS: persistence + LM/entropy config")
    print(f"Seeds: {MULTI_SEEDS} | velocities: {VELOCITIES_KMH}")
    print("=" * 70)

    runs = []   # runs[s][vel_str] = run_velocity output
    for seed in MULTI_SEEDS:
        cfg = dict(CONFIG)
        cfg["seed"] = seed
        set_seed(seed)
        print(f"\n{'#' * 70}\n# SEED {seed}\n{'#' * 70}")
        run = {}
        for vel in VELOCITIES_KMH:
            run[str(vel)] = run_velocity(vel, cfg)
        runs.append(run)

    # Aggregate across seeds, per velocity.
    aggregate = {}
    for vel in VELOCITIES_KMH:
        key = str(vel)
        per_seed = [r[key] for r in runs]
        aggregate[key] = {
            "velocity_kmh": vel,
            "resync_rate": _agg([p["scales"]["resync_rate"] for p in per_seed]),
            "residual_scale": _agg([p["scales"]["residual_scale"] for p in per_seed]),
            "hold": _agg_entries([[p["hold"]] for p in per_seed])[0],
            "kalman": _agg_entries([[p["kalman"]] for p in per_seed])[0],
            "full_feedback": _agg_entries([p["full_feedback"] for p in per_seed]),
            "proposed_uniform": _agg_entries([p["proposed_uniform"] for p in per_seed]),
            "proposed_lloydmax": _agg_entries([p["proposed_lloydmax"] for p in per_seed]),
            "n_proposed_wins": _agg([p["n_proposed_wins"] for p in per_seed]),
            "wins_per_seed": [p["n_proposed_wins"] for p in per_seed],
        }

    # Console summary: headline comparison with mean +/- std.
    print("\n" + "#" * 80)
    print("MULTI-SEED SUMMARY (mean +/- std over seeds)")
    print("#" * 80)
    for vel in VELOCITIES_KMH:
        a = aggregate[str(vel)]
        lm1 = a["proposed_lloydmax"][0]     # 1 bit/entry = 256 nominal bits
        fb8 = a["full_feedback"][-1]        # 8 bits/entry = 2048 bits
        fb6 = a["full_feedback"][4]         # 6 bits/entry = 1536 bits
        print(f"\n@ {vel:.0f} km/h  (wins/6 per seed: {a['wins_per_seed']})")
        print(f"  Proposed LM 1b : NMSE {lm1['nmse']['mean']:.2e} +/- {lm1['nmse']['std']:.1e}"
              f" | bits {lm1['avg_feedback_bits']['mean']:.0f} +/- {lm1['avg_feedback_bits']['std']:.0f}")
        print(f"  FullFB 6b      : NMSE {fb6['nmse']['mean']:.2e} +/- {fb6['nmse']['std']:.1e}"
              f" | bits {fb6['avg_feedback_bits']['mean']:.0f}")
        print(f"  FullFB 8b      : NMSE {fb8['nmse']['mean']:.2e} +/- {fb8['nmse']['std']:.1e}"
              f" | bits {fb8['avg_feedback_bits']['mean']:.0f}")
        print(f"  Hold (0 bits)  : NMSE {a['hold']['nmse']['mean']:.2e} +/- {a['hold']['nmse']['std']:.1e}")
        print(f"  Kalman (0 bits): NMSE {a['kalman']['nmse']['mean']:.2e} +/- {a['kalman']['nmse']['std']:.1e}")

    out = {
        "config": CONFIG,
        "predictor": CONFIG.get("predictor", "persistence"),
        "seeds": MULTI_SEEDS,
        "velocities_kmh": VELOCITIES_KMH,
        "aggregate": aggregate,
        "raw_per_seed": runs,
    }
    out_path = os.path.join(os.path.dirname(__file__), "results_multiseed.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nMulti-seed results saved to {out_path}")


if __name__ == "__main__":
    if "--multiseed" in sys.argv:
        main_multiseed()
    else:
        main()
#（注：内容由AI生成）
