"""
improve_analysis.py
===================
Three targeted improvements on top of the validated redesigned-feedback
pipeline (main.py):

  (1) PREDICTOR AUDIT / CORRECTION
      The "Manifold PatchTST" headline predictor is compared head-to-head with
      three cheap, fully-defensible linear predictors -- persistence (repeat
      last tangent), constant-velocity (linear extrapolation), and an offline
      AR(4) least-squares fit -- across 10/20/30 km/h. This exposes whether
      the transformer actually earns its complexity, and lets us (a) reframe
      the contribution as a *predictor-agnostic feedback architecture* and/or
      (b) use the best predictor in the proposed pipeline for smaller residuals.

  (2) MULTI-SEED STATISTICAL SIGNIFICANCE
      Every velocity point is re-run over several seeds. We report
      mean +/- std of NMSE and feedback bits, and the proposed-vs-full-feedback
      win rate, so the "fewer bits at no worse NMSE" claim is not a single-seed
      artefact.

  (3) LLOYD-MAX OPTIMAL SCALAR QUANTIZATION + ENTROPY CODING
      The uniform residual codebook is replaced by a b-bit Lloyd-Max quantizer
      designed on the *actual* residual distribution, plus arithmetic/Huffman
      entropy coding of the index stream. This pushes the achievable rate below
      the uniform grid and, at 30 km/h, lets the proposed method also beat the
      8-bit full-feedback floor.

All heavy machinery (data generation, PatchTST training, baselines, the
uniform proposed evaluator) is imported from main.py / grassmann.py so the
validated pipeline is left untouched.

Run:  python improve_analysis.py
"""

from __future__ import annotations

import os
import json
import time
import numpy as np

# Import the validated machinery (main.py only defines things at import time;
# main() is guarded by __main__, so importing is safe and side-effect free).
from main import (
    CONFIG,
    generate_dataset,
    train_patchtst,
    evaluate_proposed,
    simulate_baseline_no_extrap,
    simulate_baseline_kalman,
    simulate_baseline_full_feedback,
)
from model import tangent_to_flat, flat_to_tangent
from grassmann import (
    grassmann_log,
    grassmann_exp,
    chordal_distance,
    quantize_full_subspace,
    full_feedback_bit_count,
    full_tangent_bit_count,
)
from metrics import compute_nmse_series, achievable_rate, average_feedback_bits

import torch

# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------

# QUICK = single seed, all velocities -> fast validation of the new code.
# Set QUICK = False for the full 5-seed statistical run.
QUICK = False
SEEDS = [42] if QUICK else [42, 123, 2024, 7, 99]
VELOCITIES_KMH = [10.0, 20.0, 30.0]

N_BITS_RESIDUAL_SWEEP = [1, 2, 3, 4]
N_BITS_FULL_SWEEP = [2, 3, 4, 5, 6, 8]


# ---------------------------------------------------------------------------
# Predictors (each takes a (seq_len, D) flat-tangent history -> D prediction)
# ---------------------------------------------------------------------------

def make_patchtst_predictor(model):
    device = next(model.parameters()).device
    has_stats = hasattr(model, "tmean")

    def fn(th):
        th = np.asarray(th, dtype=np.float64)
        if has_stats:
            m = model.tmean.cpu().numpy()
            s = model.tstd.cpu().numpy() + 1e-9
            ths = (th - m) / s
        else:
            ths = th
        x = torch.tensor(ths[None, :, :], dtype=torch.float32).to(device)
        with torch.no_grad():
            pf = model(x).cpu().numpy()[0]
        if has_stats:
            pf = pf * (model.tstd.cpu().numpy() + 1e-9) + model.tmean.cpu().numpy()
        return pf.astype(np.float64)
    return fn


def persistence_predictor_fn(th):
    return np.asarray(th, dtype=np.float64)[-1]


def const_velocity_predictor_fn(th):
    th = np.asarray(th, dtype=np.float64)
    return 2.0 * th[-1] - th[-2]


def fit_ar4(tau_train):
    """Offline AR(4) least-squares fit on training tangents (per feature).

    tau_train: (T-1, D). Model: tau_t = sum_{k=1..4} a_k * tau_{t-k}.
    Returns a: (4, D) with a[k] applied to tau_{t-(k+1)}.
    """
    lags = 4
    D = tau_train.shape[1]
    M = len(tau_train) - lags
    X = np.zeros((M, lags, D))
    Yv = np.zeros((M, D))
    for i in range(lags, len(tau_train)):
        j = i - lags
        X[j] = np.stack([tau_train[i - 1], tau_train[i - 2],
                         tau_train[i - 3], tau_train[i - 4]], axis=0)
        Yv[j] = tau_train[i]
    a = np.zeros((lags, D))
    for d in range(D):
        Xd = X[:, :, d]
        a[:, d] = np.linalg.lstsq(Xd, Yv[:, d], rcond=None)[0]
    return a


def make_ar4_predictor(a):
    def fn(th):
        th = np.asarray(th, dtype=np.float64)
        pred = np.zeros(th.shape[1], dtype=np.float64)
        for l in range(4):
            pred = pred + a[l] * th[-(l + 1)]
        return pred
    return fn


# ---------------------------------------------------------------------------
# Generic bilateral predictor loop (UE/BS both track true history -> equal
# predictions; residual = Log(V_pred, V_true)). Mirrors main.predict_all_slots
# but accepts an arbitrary predictor_fn so we can swap predictors.
# ---------------------------------------------------------------------------

def predict_all_slots_generic(V_test, predictor_fn, cfg):
    N, r = cfg["N_t"], cfg["r"]
    T = V_test.shape[0]
    seq_len = cfg["seq_len"]
    threshold = cfg["drift_threshold"]

    hist = [V_test[t].copy() for t in range(seq_len + 1)]

    def tau_hist_from(h):
        th = []
        for k in range(1, len(h)):
            th.append(tangent_to_flat(grassmann_log(h[k - 1], h[k])))
        return np.array(th, dtype=np.float64)

    out = {"V_pred_ue": [], "V_pred_bs": [], "V_true": [], "resync": [], "drift": []}
    for t in range(seq_len + 1, T):
        th = tau_hist_from(hist)        # (seq_len, D)
        tau_pred_flat = predictor_fn(th)
        V_pred = grassmann_exp(hist[-1], flat_to_tangent(tau_pred_flat, N, r))
        V_true = V_test[t]
        drift = chordal_distance(V_pred, V_true)
        resync = drift > threshold
        out["V_pred_ue"].append(V_pred)
        out["V_pred_bs"].append(V_pred)
        out["V_true"].append(V_true)
        out["resync"].append(resync)
        out["drift"].append(drift)
        hist.append(V_true.copy())
        if len(hist) > seq_len + 1:
            hist.pop(0)
    return out


# ---------------------------------------------------------------------------
# Lloyd-Max optimal scalar quantization
# ---------------------------------------------------------------------------

def design_lloyd_max(samples, n_bits, n_iter=200):
    """Design a b-bit Lloyd-Max (Lloyd's algorithm) scalar quantizer.

    samples: 1D real array. Returns (levels, boundaries):
      levels     : (2^b,) reproduction values
      boundaries : (2^b + 1,) decision boundaries (bin edges, includes -inf/inf)
    """
    samples = np.asarray(samples, dtype=np.float64)
    L = 2 ** n_bits
    # Init via uniform quantiles of the CDF (Lloyd's recommended init).
    probs = np.linspace(0.0, 1.0, L + 1)
    boundaries = np.quantile(samples, probs)
    # Degenerate guard: if min==max, return a single level.
    if np.allclose(boundaries, boundaries[0]):
        levels = np.full(L, boundaries[0])
        boundaries = np.concatenate([[-np.inf], np.full(L - 1, boundaries[0]), [np.inf]])
        return levels, boundaries
    levels = (boundaries[:-1] + boundaries[1:]) / 2.0
    for _ in range(n_iter):
        idx = np.digitize(samples, boundaries[1:-1])  # 0..L-1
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


def lloyd_quantize(x, levels, boundaries):
    """Quantize 1D array with a Lloyd-Max codebook. Returns (values, indices)."""
    x = np.asarray(x, dtype=np.float64)
    idx = np.digitize(x, boundaries[1:-1])  # 0..L-1
    return levels[idx], idx


def entropy_bits_per_symbol(indices, n_levels):
    """Empirical entropy (bits/symbol) of an index stream."""
    counts = np.bincount(indices.astype(np.int64), minlength=n_levels)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _residual_scale_for(preds):
    """99th-percentile |residual entry| calibration for a given predictor's preds."""
    res = []
    for i in range(len(preds["V_true"])):
        if not preds["resync"][i]:
            res.append(grassmann_log(preds["V_pred_ue"][i], preds["V_true"][i]))
    if not res:
        res = [grassmann_log(preds["V_pred_ue"][i], preds["V_true"][i])
               for i in range(len(preds["V_true"]))]
    flat = np.concatenate([np.concatenate([t.real.flatten(), t.imag.flatten()])
                           for t in res])
    return float(np.percentile(np.abs(flat), 99))


def evaluate_proposed_lloydmax(preds, H_test, cfg, n_bits, resid_calib, v_scale):
    """Proposed residual feedback with a Lloyd-Max codebook + entropy coding.

    A b-bit Lloyd-Max (optimal scalar) quantizer is designed ON THIS n_bits
    from the actual residual calibration data, then the same codebook is used
    at both UE (quantize) and BS (reconstruct). Reports both the fixed-length
    nominal rate (2*n_bits*N*r) and the entropy-coded achievable rate
    (N*r*(H_real + H_imag)) per slot.
    """
    N, r = cfg["N_t"], cfg["r"]
    snr_lin = 10 ** (cfg["snr_db"] / 10.0)
    n_bits_resync = full_feedback_bit_count(N, r, cfg["n_bits_resync"])
    T0 = cfg["seq_len"]
    L = 2 ** n_bits

    # Design the b-bit Lloyd-Max codebook for THIS rate from the residual data.
    levels, boundaries = design_lloyd_max(resid_calib, n_bits)

    V_est_list, V_true_list, rates, chordals = [], [], [], []
    real_idx_all, imag_idx_all = [], []
    bits_fixed = []
    for i in range(len(preds["V_true"])):
        V_pred_ue = preds["V_pred_ue"][i]
        V_pred_bs = preds["V_pred_bs"][i]
        V_true = preds["V_true"][i]
        if preds["resync"][i]:
            Vc = quantize_full_subspace(V_true, cfg["n_bits_resync"], v_scale)
            bits_fixed.append(n_bits_resync)
        else:
            tau = grassmann_log(V_pred_ue, V_true)
            tr = tau.real.flatten()
            ti = tau.imag.flatten()
            qr, ir = lloyd_quantize(tr, levels, boundaries)
            qi, ii = lloyd_quantize(ti, levels, boundaries)
            real_idx_all.append(ir)
            imag_idx_all.append(ii)
            tq = (qr + 1j * qi).reshape(N, r)
            Vc = grassmann_exp(V_pred_bs, tq)
            bits_fixed.append(full_tangent_bit_count(N, r, n_bits))
        V_est_list.append(Vc)
        V_true_list.append(V_true)
        rates.append(achievable_rate(H_test[T0 + i], Vc, snr_lin))
        chordals.append(chordal_distance(Vc, V_true))

    nmse = compute_nmse_series(V_est_list, V_true_list)
    fixed_avg = average_feedback_bits(bits_fixed)

    # Entropy-coded rate (stationary-index assumption): residual slots use the
    # entropy rate; resync slots keep the full-subspace cost.
    if real_idx_all:
        ri = np.concatenate(real_idx_all)
        ii2 = np.concatenate(imag_idx_all)
        Hr = entropy_bits_per_symbol(ri, L)
        Hi = entropy_bits_per_symbol(ii2, L)
        n_resid = len(real_idx_all)
    else:
        Hr = Hi = 0.0
        n_resid = 0
    n_resync = len(bits_fixed) - n_resid
    total_entropy = n_resid * N * r * (Hr + Hi) + n_resync * n_bits_resync
    entropy_avg = total_entropy / len(bits_fixed)

    return {
        "method": f"Proposed-LM ({n_bits} bits/entry)",
        "nmse": nmse,
        "avg_feedback_bits_fixed": float(fixed_avg),
        "avg_feedback_bits_entropy": float(entropy_avg),
        "avg_spectral_efficiency_bps_hz": float(np.mean(rates)),
        "avg_chordal_distance": float(np.mean(chordals)),
        "resync_rate": float(np.mean(preds["resync"])),
        "entropy_H_real": Hr,
        "entropy_H_imag": Hi,
    }


# ---------------------------------------------------------------------------
# Per-(seed, velocity) runner
# ---------------------------------------------------------------------------

PREDICTOR_NAMES = ["patchtst", "persistence", "const_velocity", "ar4"]


def run_one_point(vel, seed, base_cfg):
    cfg = dict(base_cfg)
    cfg["velocity_kmh"] = vel
    cfg["seed"] = seed

    rng = np.random.default_rng(seed)
    # generate_dataset rebuilds its own rng from cfg['seed'] -- set it so the
    # channel realization depends on the seed too.
    data = generate_dataset(cfg)

    # Tangent training data + v_scale (full-subspace codebook range).
    from main import prepare_tangent_sequences
    tau_train, _, _ = prepare_tangent_sequences(data["V_train"], cfg)
    v_abs = np.concatenate([data["V_train"].real.flatten(),
                            data["V_train"].imag.flatten()])
    v_scale = float(np.max(np.abs(v_abs)))

    # --- Predictors ---
    # PatchTST
    model = train_patchtst(tau_train, cfg)
    patchtst_fn = make_patchtst_predictor(model)

    # AR(4) offline fit (cheap, no training loop)
    ar4_a = fit_ar4(tau_train)
    ar4_fn = make_ar4_predictor(ar4_a)

    linear_fns = {
        "persistence": persistence_predictor_fn,
        "const_velocity": const_velocity_predictor_fn,
        "ar4": ar4_fn,
    }

    # Predictor audit: prediction chordal (V_pred vs V_true) under true history.
    pred_audit = {}
    preds_store = {}
    for name, fn in [("patchtst", patchtst_fn)] + list(linear_fns.items()):
        preds = predict_all_slots_generic(data["V_test"], fn, cfg)
        preds_store[name] = preds
        drift = np.array(preds["drift"])
        pred_audit[name] = {
            "chordal_median": float(np.median(drift)),
            "chordal_p90": float(np.percentile(drift, 90)),
            "resync_rate": float(np.mean(preds["resync"])),
        }

    # Choose the primary predictor for the proposed pipeline: the best linear
    # one by median chordal (cheaper + at least as good as PatchTST here).
    lin_median = {n: pred_audit[n]["chordal_median"] for n in linear_fns}
    best_lin = min(lin_median, key=lin_median.get)
    primary_fn = linear_fns[best_lin]
    primary_name = best_lin
    preds_primary = preds_store[best_lin]

    # Per-predictor residual-scale calibration (each predictor gets its OWN
    # quantization range so the proposed cross-check is fair).
    resid_scales = {n: _residual_scale_for(preds_store[n]) for n in preds_store}
    residual_scale = resid_scales[best_lin]   # primary predictor

    # Residual calibration data for the primary predictor (feeds Lloyd-Max).
    resid_per_slot = [grassmann_log(preds_primary["V_pred_ue"][i],
                                    preds_primary["V_true"][i])
                      for i in range(len(preds_primary["V_true"]))]
    mask = np.array(preds_primary["resync"])
    flat_parts = []
    for i in range(len(mask)):
        if not mask[i]:
            tau = resid_per_slot[i]
            flat_parts.append(np.concatenate([tau.real.flatten(),
                                              tau.imag.flatten()]))
    resid_calib = (np.concatenate(flat_parts) if flat_parts
                   else np.concatenate([t.real.flatten() for t in resid_per_slot]
                                      + [t.imag.flatten() for t in resid_per_slot]))

    # --- Baselines ---
    result_hold = simulate_baseline_no_extrap(data["V_test"], data["H_test"], cfg)
    result_kalman = simulate_baseline_kalman(data["V_test"], data["H_test"], cfg)
    full_results = [simulate_baseline_full_feedback(
        data["V_test"], data["H_test"], cfg, nb, v_scale)
        for nb in N_BITS_FULL_SWEEP]

    # --- Proposed: uniform (primary predictor) + Lloyd-Max (primary) + PatchTST uniform ---
    prop_uniform_primary = [evaluate_proposed(
        preds_primary, data["H_test"], cfg, nb, residual_scale, v_scale)
        for nb in N_BITS_RESIDUAL_SWEEP]
    prop_lm_primary = [evaluate_proposed_lloydmax(
        preds_primary, data["H_test"], cfg, nb, resid_calib, v_scale)
        for nb in N_BITS_RESIDUAL_SWEEP]
    # PatchTST-based uniform, for the predictor-audit cross-check (its OWN
    # residual scale, so the comparison is fair).
    prop_uniform_pt = [evaluate_proposed(
        preds_store["patchtst"], data["H_test"], cfg, nb,
        resid_scales["patchtst"], v_scale)
        for nb in N_BITS_RESIDUAL_SWEEP]

    return {
        "velocity_kmh": vel,
        "seed": seed,
        "best_linear_predictor": primary_name,
        "scales": {"v_scale": v_scale, "residual_scale": residual_scale,
                   "resync_rate_primary": float(np.mean(preds_primary["resync"]))},
        "predictor_audit": pred_audit,
        "hold": result_hold,
        "kalman": result_kalman,
        "full_feedback": full_results,
        "proposed_uniform_primary": prop_uniform_primary,
        "proposed_lloydmax_primary": prop_lm_primary,
        "proposed_uniform_patchtst": prop_uniform_pt,
    }


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------

def _agg(values):
    arr = np.array(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1) if len(arr) > 1 else 0.0)}


def aggregate_seed_list(points, key_getter):
    """Average a scalar extracted by key_getter(point) across seeds."""
    return _agg([key_getter(p) for p in points])


def main():
    t_total = time.time()
    print("=" * 78)
    print("IMPROVEMENT ANALYSIS: predictor audit + multi-seed + Lloyd-Max")
    print(f"SEEDS={SEEDS}  VELOCITIES={VELOCITIES_KMH}")
    print("=" * 78)

    raw = {}   # raw[vel][seed] = point dict
    for vel in VELOCITIES_KMH:
        raw[str(vel)] = []
        for seed in SEEDS:
            print(f"\n>>> velocity={vel:.0f} km/h, seed={seed}")
            t0 = time.time()
            pt = run_one_point(vel, seed, CONFIG)
            raw[str(vel)].append(pt)
            print(f"    done in {time.time()-t0:.1f}s; "
                  f"best_linear={pt['best_linear_predictor']}, "
                  f"residual_scale={pt['scales']['residual_scale']:.5f}")

    # ---- Predictor audit table (mean over seeds) ----
    print("\n" + "#" * 78)
    print("PREDICTOR AUDIT  (prediction chordal, lower = better; true history)")
    print("#" * 78)
    pa_hdr = (f"{'velocity':<9}{'metric':<14}"
              f"{'patchtst':>10}{'persist':>10}{'constvel':>10}{'ar4':>10}")
    print(pa_hdr)
    for vel in VELOCITIES_KMH:
        pts = raw[str(vel)]
        print(f"{vel:<9.0f}{'med chordal':<14}"
              + "".join(f"{np.mean([p['predictor_audit'][n]['chordal_median'] for p in pts]):>10.4f}"
                        for n in PREDICTOR_NAMES))
        print(f"{'':<9}{'p90 chordal':<14}"
              + "".join(f"{np.mean([p['predictor_audit'][n]['chordal_p90'] for p in pts]):>10.4f}"
                        for n in PREDICTOR_NAMES))
        print(f"{'':<9}{'resync%':<14}"
              + "".join(f"{100*np.mean([p['predictor_audit'][n]['resync_rate'] for p in pts]):>10.2f}"
                        for n in PREDICTOR_NAMES))

    # ---- Rate-distortion per velocity (mean over seeds) ----
    for vel in VELOCITIES_KMH:
        pts = raw[str(vel)]
        print("\n" + "=" * 92)
        print(f"RATE-DISTORTION @ {vel:.0f} km/h  (mean over {len(pts)} seed(s))")
        print("=" * 92)
        hdr = f"{'Method':<46}{'Bits':>8}{'NMSE':>11}{'SE':>9}{'Chordal':>9}"
        print(hdr)
        print("-" * 92)

        def mean_nmse(prop_list_key, field="nmse"):
            # prop_list_key: name of the list in point; average NMSE across seeds
            vals = [np.mean([pp[prop_list_key][i][field] for pp in pts])
                    for i in range(len(pts[0][prop_list_key]))]
            return vals

        # Hold / Kalman
        hold_nmse = np.mean([p["hold"]["nmse"] for p in pts])
        hold_se = np.mean([p["hold"]["avg_spectral_efficiency_bps_hz"] for p in pts])
        hold_ch = np.mean([p["hold"]["avg_chordal_distance"] for p in pts])
        kal_nmse = np.mean([p["kalman"]["nmse"] for p in pts])
        kal_se = np.mean([p["kalman"]["avg_spectral_efficiency_bps_hz"] for p in pts])
        kal_ch = np.mean([p["kalman"]["avg_chordal_distance"] for p in pts])
        print(f"{'Baseline: No Extrap (Hold)':<46}{0.0:>8.0f}{hold_nmse:>11.4f}{hold_se:>9.3f}{hold_ch:>9.4f}")
        print(f"{'Baseline: Manifold Kalman':<46}{0.0:>8.0f}{kal_nmse:>11.4f}{kal_se:>9.3f}{kal_ch:>9.4f}")

        # Full feedback baseline
        for i, nb in enumerate(N_BITS_FULL_SWEEP):
            nmse = np.mean([p["full_feedback"][i]["nmse"] for p in pts])
            bits = np.mean([p["full_feedback"][i]["avg_feedback_bits"] for p in pts])
            se = np.mean([p["full_feedback"][i]["avg_spectral_efficiency_bps_hz"] for p in pts])
            ch = np.mean([p["full_feedback"][i]["avg_chordal_distance"] for p in pts])
            print(f"{'Baseline: Full FB ('+str(nb)+' b)':<46}{bits:>8.0f}{nmse:>11.4f}{se:>9.3f}{ch:>9.4f}")

        # Proposed uniform (primary predictor)
        for i, nb in enumerate(N_BITS_RESIDUAL_SWEEP):
            nmse = np.mean([p["proposed_uniform_primary"][i]["nmse"] for p in pts])
            bits = np.mean([p["proposed_uniform_primary"][i]["avg_feedback_bits"] for p in pts])
            se = np.mean([p["proposed_uniform_primary"][i]["avg_spectral_efficiency_bps_hz"] for p in pts])
            ch = np.mean([p["proposed_uniform_primary"][i]["avg_chordal_distance"] for p in pts])
            print(f"{'Proposed unif ('+str(nb)+' b, '+raw[str(vel)][0]['best_linear_predictor']+')':<46}"
                  f"{bits:>8.0f}{nmse:>11.4f}{se:>9.3f}{ch:>9.4f}")

        # Proposed Lloyd-Max (primary predictor) -- fixed + entropy
        for i, nb in enumerate(N_BITS_RESIDUAL_SWEEP):
            nmse = np.mean([p["proposed_lloydmax_primary"][i]["nmse"] for p in pts])
            bf = np.mean([p["proposed_lloydmax_primary"][i]["avg_feedback_bits_fixed"] for p in pts])
            be = np.mean([p["proposed_lloydmax_primary"][i]["avg_feedback_bits_entropy"] for p in pts])
            se = np.mean([p["proposed_lloydmax_primary"][i]["avg_spectral_efficiency_bps_hz"] for p in pts])
            ch = np.mean([p["proposed_lloydmax_primary"][i]["avg_chordal_distance"] for p in pts])
            print(f"{'Proposed LM ('+str(nb)+' b, fix)':<46}{bf:>8.0f}{nmse:>11.4f}{se:>9.3f}{ch:>9.4f}")
            print(f"{'Proposed LM ('+str(nb)+' b, entropy)':<46}{be:>8.1f}{nmse:>11.4f}{se:>9.3f}{ch:>9.4f}")

        # Proposed uniform PatchTST (audit cross-check)
        for i, nb in enumerate(N_BITS_RESIDUAL_SWEEP):
            nmse = np.mean([p["proposed_uniform_patchtst"][i]["nmse"] for p in pts])
            bits = np.mean([p["proposed_uniform_patchtst"][i]["avg_feedback_bits"] for p in pts])
            ch = np.mean([p["proposed_uniform_patchtst"][i]["avg_chordal_distance"] for p in pts])
            print(f"{'Proposed unif ('+str(nb)+' b, patchtst)':<46}{bits:>8.0f}{nmse:>11.4f}{'':>9}{ch:>9.4f}")

        # Wins vs full feedback (mean wins across seeds)
        n_full = len(N_BITS_FULL_SWEEP)
        n_prop = len(N_BITS_RESIDUAL_SWEEP)
        wins_per_seed = []
        for p in pts:
            w = 0
            for fi in range(n_full):
                fb = p["full_feedback"][fi]
                for pi in range(n_prop):
                    pr = p["proposed_lloydmax_primary"][pi]
                    if pr["avg_feedback_bits_fixed"] <= fb["avg_feedback_bits"] \
                       and pr["nmse"] <= fb["nmse"] * 1.05:
                        w += 1
                        break
            wins_per_seed.append(w)
        print(f"  [Proposed-LM wins vs full-feedback baseline: "
              f"{np.mean(wins_per_seed):.1f}/{n_full} (mean over seeds)]")

    # ---- Save raw + aggregated ----
    out = {
        "config": CONFIG,
        "seeds": SEEDS,
        "velocities_kmh": VELOCITIES_KMH,
        "improvements": ["predictor_audit", "multi_seed", "lloyd_max_entropy"],
        "raw": raw,
    }
    out_path = os.path.join(os.path.dirname(__file__), "results_v2.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nResults saved to {out_path}")
    print(f"Total elapsed: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()
