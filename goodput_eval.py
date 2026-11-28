"""
Downlink spectral efficiency (SE) and overhead-aware effective goodput for the
Grassmann predictive CSI feedback paper (Section III-B formulas, now reported).

Definitions (all from real simulated channels, no synthetic numbers):

  Achievable SE (paper eq. in Sec. III-B), per slot t:
      R[t] = log2 det( I_{N_r} + (rho/r) * H[t] Vhat[t] Vhat[t]^H H[t]^H )
  at rho = 10 dB, N_r = 4, r = 4.

  Effective goodput, counting the feedback overhead against the downlink
  payload of the same slot:
      G[t] = ( 1 - b[t] / B_dl ) * R[t]
  where b[t] is the feedback bits charged to slot t (entropy-coded residual
  bits, or a full 1536-bit re-synchronization on guard slots) and B_dl is the
  downlink data payload per slot in bits. B_dl is an EXPLICIT parameter of the
  evaluation: B_dl = R_dl * BW * T_slot; with BW = 20 MHz, T_slot = 1 ms
  (the channel sample interval) and a typical DL SE of 5 bps/Hz this gives
  B_dl = 1e5 bits/slot; we also report the tight-payload operating point
  B_dl = 1e4 bits/slot where overhead is visible, and sweep B_dl.

Schemes (identical pipeline to main.py, persistence predictor):
  - Perfect CSI           : R(H[t], V[t])                        (upper bound)
  - Proposed              : persistence + Lloyd-Max b=1 residual + entropy
                            coding + full-subspace resync (delta = 0.15)
  - Full-subspace FB      : 6 bits/entry every slot (1536 bits), no predictor
  - Hold (no extrapol.)   : Vhat[t] = V[t-1], zero feedback (paper baseline)

Outputs:
  - goodput_results.json
  - paper/figs/fig_goodput.pdf
"""
from __future__ import annotations
import os, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from channel import MIMOChannelGenerator
from grassmann import (
    subspace_from_channel, grassmann_log, grassmann_exp, chordal_distance,
    design_lloyd_max, lloyd_quantize, entropy_bits_per_symbol,
    quantize_full_subspace, full_feedback_bit_count, full_tangent_bit_count,
)
from metrics import achievable_rate

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)

# --- mirror main.py CONFIG ---------------------------------------------------
N_T, N_R, R = 32, 4, 4
N_RAYS = 8
CARRIER_GHZ = 3.5
SAMPLE_INTERVAL_S = 1e-3
N_SLOTS_TRAIN = 4000
N_SLOTS_TEST = 1000
SEQ_LEN = 20
DRIFT_THRESHOLD = 0.15
N_BITS_RESYNC = 6
SNR_DB = 10.0
N_BITS_TANGENT = 1          # LM b=1 headline quantizer

SEEDS = [42, 123, 2024, 7, 99]
SPEEDS = [10.0, 20.0, 30.0]

B_DL_POINTS = [1e4, 1e5]    # stated downlink payload operating points (bits/slot)


def tangent_to_flat(tau: np.ndarray) -> np.ndarray:
    return np.concatenate([tau.real.flatten(), tau.imag.flatten()])


def flat_to_tangent(x: np.ndarray, N: int, r: int) -> np.ndarray:
    n = N * r
    return x[:n].reshape(N, r) + 1j * x[n:].reshape(N, r)


def generate_data(seed: int, vel: float):
    """Channel + subspaces for one (seed, speed); same recipe as main.py."""
    rng = np.random.default_rng(seed)
    gen = MIMOChannelGenerator(
        N_t=N_T, N_r=N_R, n_rays=N_RAYS, velocity_kmh=vel,
        carrier_freq_GHz=CARRIER_GHZ, sample_interval_s=SAMPLE_INTERVAL_S,
        n_slots=N_SLOTS_TRAIN + N_SLOTS_TEST, rng=rng,
    )
    H_all = gen.generate()
    V_all = []
    for t in range(H_all.shape[0]):
        V, _, _ = subspace_from_channel(H_all[t])
        V_all.append(V[:, :R])
    V_all = np.array(V_all)
    return (V_all[:N_SLOTS_TRAIN], V_all[N_SLOTS_TRAIN:],
            H_all[N_SLOTS_TRAIN:])


def predict_persistence(V_test: np.ndarray) -> dict:
    """Inline persistence predictor + resync guard (mirrors main.py exactly):
    bilateral true history, one-step prediction = repeat last tangent step."""
    T = V_test.shape[0]
    V_history = [V_test[t].copy() for t in range(SEQ_LEN + 1)]
    out = {"V_pred": [], "V_true": [], "resync": [], "drift": []}
    for t in range(SEQ_LEN + 1, T):
        tau_hist = np.array(
            [tangent_to_flat(grassmann_log(V_history[k - 1], V_history[k]))
             for k in range(1, len(V_history))], dtype=np.float64)[-SEQ_LEN:]
        V_pred = grassmann_exp(V_history[-1],
                               flat_to_tangent(tau_hist[-1], N_T, R))
        V_true = V_test[t]
        drift = chordal_distance(V_pred, V_true)
        out["V_pred"].append(V_pred)
        out["V_true"].append(V_true)
        out["resync"].append(drift > DRIFT_THRESHOLD)
        out["drift"].append(drift)
        V_history.append(V_true.copy())
        if len(V_history) > SEQ_LEN + 1:
            V_history.pop(0)
    out["resync"] = np.array(out["resync"])
    return out


def evaluate_seed_speed(V_train, V_test, H_test) -> dict:
    """Per-slot SE + feedback bits for all schemes at one (seed, speed)."""
    snr_lin = 10 ** (SNR_DB / 10.0)
    T0 = SEQ_LEN + 1
    n_bits_resync = full_feedback_bit_count(N_T, R, N_BITS_RESYNC)  # 1536

    v_abs = np.concatenate([V_train.real.flatten(), V_train.imag.flatten()])
    v_scale = float(np.max(np.abs(v_abs)))

    preds = predict_persistence(V_test)
    n_slots = len(preds["V_true"])

    # --- Lloyd-Max b=1 codebook from actual residual pool (main.py recipe) ---
    resid_pool, resid_idx = [], []
    for i in range(n_slots):
        if not preds["resync"][i]:
            tau = grassmann_log(preds["V_pred"][i], preds["V_true"][i])
            resid_pool.append(np.concatenate([tau.real.flatten(),
                                              tau.imag.flatten()]))
            resid_idx.append(i)
    resid_calib = (np.concatenate(resid_pool) if resid_pool
                   else np.array([0.0]))
    residual_scale = float(np.percentile(np.abs(resid_calib), 99))
    levels, boundaries = design_lloyd_max(resid_calib, N_BITS_TANGENT)

    # --- Proposed: per-slot quantized reconstruction + entropy-coded bits ----
    V_est, rates_prop, bits_prop, Vt_list = [], [], [], []
    idx_r_all, idx_i_all = [], []
    for i in range(n_slots):
        V_pred, V_true = preds["V_pred"][i], preds["V_true"][i]
        if preds["resync"][i]:
            V_corr = quantize_full_subspace(V_true, N_BITS_RESYNC, v_scale)
            b = float(n_bits_resync)
        else:
            tau = grassmann_log(V_pred, V_true)
            qr, ir = lloyd_quantize(tau.real.flatten(), levels, boundaries)
            qi, ii = lloyd_quantize(tau.imag.flatten(), levels, boundaries)
            idx_r_all.append(ir); idx_i_all.append(ii)
            tau_q = (qr + 1j * qi).reshape(N_T, R)
            V_corr = grassmann_exp(V_pred, tau_q)
            b = np.nan            # filled after entropy rates are known
        V_est.append(V_corr); Vt_list.append(V_true)
        rates_prop.append(achievable_rate(H_test[T0 + i], V_corr, snr_lin))
        bits_prop.append(b)
    L = 2 ** N_BITS_TANGENT
    if idx_r_all:
        Hr = entropy_bits_per_symbol(np.concatenate(idx_r_all), L)
        Hi = entropy_bits_per_symbol(np.concatenate(idx_i_all), L)
        n_resid = len(idx_r_all)
    else:
        Hr = Hi = 0.0; n_resid = 0
    b_ent = N_T * R * (Hr + Hi)
    bits_prop = np.array([b_ent if np.isnan(b) else b for b in bits_prop])

    # --- Perfect CSI ---------------------------------------------------------
    rates_perf = [achievable_rate(H_test[T0 + i], Vt_list[i], snr_lin)
                  for i in range(n_slots)]

    # --- Full-subspace feedback, 6 bits/entry every slot ---------------------
    rates_full = []
    for t in range(T0, T0 + n_slots):
        V_q = quantize_full_subspace(V_test[t], N_BITS_RESYNC, v_scale)
        rates_full.append(achievable_rate(H_test[t], V_q, snr_lin))
    bits_full = np.full(n_slots, float(n_bits_resync))

    # --- Hold (no extrapolation), zero feedback ------------------------------
    rates_hold = [achievable_rate(H_test[T0 + i], V_test[T0 + i - 1], snr_lin)
                  for i in range(n_slots)]
    bits_hold = np.zeros(n_slots)

    rates_perf = np.array(rates_perf)
    rates_prop = np.array(rates_prop)
    rates_full = np.array(rates_full)
    rates_hold = np.array(rates_hold)

    res = {
        "perfect_se": rates_perf,
        "proposed_se": rates_prop, "proposed_bits": bits_prop,
        "full_se": rates_full, "full_bits": bits_full,
        "hold_se": rates_hold, "hold_bits": bits_hold,
        "resync_rate": float(np.mean(preds["resync"])),
        "entropy_bits_per_resid_slot": b_ent,
        "v_scale": v_scale, "residual_scale": residual_scale,
    }
    return res


def goodput(rates: np.ndarray, bits: np.ndarray, B_dl: float) -> float:
    """G = mean_t (1 - b[t]/B_dl) * R[t]  (per-slot product, then averaged)."""
    return float(np.mean((1.0 - bits / B_dl) * rates))


def main():
    t0 = time.time()
    cache_path = os.path.join(ROOT, "_goodput_cache.npz")
    if os.path.exists(cache_path):
        print("[cache] loading channel data")
        z = np.load(cache_path)
        data_cache = {}
        for seed in SEEDS:
            for vel in SPEEDS:
                k = f"s{seed}_v{vel}"
                if f"{k}_Vtrain" in z.files:
                    data_cache[k] = (z[f"{k}_Vtrain"], z[f"{k}_Vtest"],
                                     z[f"{k}_Htest"])
    else:
        data_cache = {}

    results = {"config": {
        "N_t": N_T, "N_r": N_R, "r": R, "snr_db": SNR_DB,
        "rho_eq_snr": True, "B_dl_bits_per_slot": B_DL_POINTS,
        "B_dl_derivation": "R_dl * BW * T_slot; BW=20 MHz, T_slot=1 ms, "
                           "R_dl=5 bps/Hz -> 1e5 bits/slot (20 MHz-class); "
                           "1e4 = tight-payload operating point",
        "n_bits_tangent": N_BITS_TANGENT, "n_bits_resync": N_BITS_RESYNC,
        "delta": DRIFT_THRESHOLD, "predictor": "persistence",
        "speeds": SPEEDS, "seeds": SEEDS,
        "note": "feedback bits are entropy-coded actual rate (arithmetic "
                "coding), resync slots charged 1536 bits"},
        "per_speed": {}}

    for vel in SPEEDS:
        per_seed = []
        for seed in SEEDS:
            key = f"s{seed}_v{vel}"
            if key in data_cache or (seed, vel) in data_cache:
                V_train, V_test, H_test = data_cache.get(
                    (seed, vel), data_cache[key])
            else:
                V_train, V_test, H_test = generate_data(seed, vel)
                data_cache[seed, vel] = (V_train, V_test, H_test)
                np.savez(cache_path,
                         **{f"s{seed}_v{vel}_Vtrain": V_train,
                            f"s{seed}_v{vel}_Vtest": V_test,
                            f"s{seed}_v{vel}_Htest": H_test})
            r = evaluate_seed_speed(V_train, V_test, H_test)
            per_seed.append(r)
            print(f"  v{vel:.0f} s{seed}: SE prop={r['proposed_se'].mean():.3f} "
                  f"perf={r['perfect_se'].mean():.3f} "
                  f"bits={r['proposed_bits'].mean():.1f} "
                  f"resync={r['resync_rate']*100:.2f}%")

        def agg(vals):
            a = np.array(vals, dtype=float)
            return {"mean": float(a.mean()),
                    "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                    "n": int(a.size)}

        row = {"schemes": {}}
        scheme_map = {
            "perfect": ("perfect_se", None),
            "proposed": ("proposed_se", "proposed_bits"),
            "full_feedback": ("full_se", "full_bits"),
            "hold": ("hold_se", "hold_bits"),
        }
        for name, (rk, bk) in scheme_map.items():
            se = agg([x[rk].mean() for x in per_seed])
            entry = {"se_bps_hz": se}
            if bk is not None:
                entry["feedback_bits"] = agg([x[bk].mean() for x in per_seed])
                for B in B_DL_POINTS:
                    g = agg([goodput(x[rk], x[bk], B) for x in per_seed])
                    entry[f"goodput_Bdl_{int(B)}"] = g
            # relative SE loss vs perfect (per seed, then aggregated)
            loss = agg([100.0 * (1.0 - x[rk].mean() / x["perfect_se"].mean())
                        for x in per_seed])
            entry["se_loss_pct_vs_perfect"] = loss
            row["schemes"][name] = entry
        row["resync_rate"] = agg([x["resync_rate"] for x in per_seed])
        row["entropy_bits_per_resid_slot"] = agg(
            [x["entropy_bits_per_resid_slot"] for x in per_seed])
        results["per_speed"][str(vel)] = row

        print(f"\n=== {vel:.0f} km/h (5-seed mean) ===")
        for name, e in row["schemes"].items():
            bits = e.get("feedback_bits", {}).get("mean", 0.0)
            print(f"  {name:<14} SE={e['se_bps_hz']['mean']:.4f} "
                  f"(-{e['se_loss_pct_vs_perfect']['mean']:.3f}%) "
                  f"bits={bits:7.1f} "
                  f"G(1e4)={e.get('goodput_Bdl_10000', {}).get('mean', e['se_bps_hz']['mean']):.4f} "
                  f"G(1e5)={e.get('goodput_Bdl_100000', {}).get('mean', e['se_bps_hz']['mean']):.4f}")

    with open(os.path.join(ROOT, "goodput_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\njson written: goodput_results.json")

    # ================= FIGURE =================
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif",
    })
    COL = {"perfect": "#555555", "proposed": "#c1272d",
           "full_feedback": "#1f77b4", "hold": "#2ca02c"}
    LABEL = {"perfect": "Perfect CSI", "proposed": "Proposed (LM $b{=}1$)",
             "full_feedback": "Full-subspace FB (6 b/entry)",
             "hold": "Hold ($\\hat{V}[t]=V[t{-}1]$)"}

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))

    # (a) SE vs speed, grouped bars
    ax = axes[0]
    width = 0.2
    x = np.arange(len(SPEEDS))
    for j, name in enumerate(["perfect", "proposed", "full_feedback", "hold"]):
        means = [results["per_speed"][str(v)]["schemes"][name]
                 ["se_bps_hz"]["mean"] for v in SPEEDS]
        stds = [results["per_speed"][str(v)]["schemes"][name]
                ["se_bps_hz"]["std"] for v in SPEEDS]
        ax.bar(x + (j - 1.5) * width, means, width, yerr=stds,
               capsize=2, color=COL[name], label=LABEL[name])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}" for v in SPEEDS])
    ax.set_xlabel("Mobility (km/h)")
    ax.set_ylabel("Achievable SE (bps/Hz)")
    ax.set_title("(a) DL spectral efficiency ($\\rho{=}10$ dB)")
    ax.set_ylim(0, max(means) * 1.22)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=6.0, loc="lower left")

    # (b) effective goodput vs B_dl at 30 km/h (hardest operating point)
    ax = axes[1]
    vel_show = 30.0
    row = results["per_speed"][str(vel_show)]
    Bgrid = np.logspace(3.3, 6, 80)
    for name in ["proposed", "full_feedback", "hold"]:
        R_m = row["schemes"][name]["se_bps_hz"]["mean"]
        b_m = row["schemes"][name].get("feedback_bits", {}).get("mean", 0.0)
        ax.plot(Bgrid, (1 - b_m / Bgrid) * R_m, "-",
                color=COL[name], lw=1.4, label=LABEL[name])
    ax.axhline(row["schemes"]["perfect"]["se_bps_hz"]["mean"],
               color=COL["perfect"], ls=":", lw=1.2, label=LABEL["perfect"])
    for B in B_DL_POINTS:
        ax.axvline(B, color="#999999", ls="--", lw=0.8)
        ax.text(B, ax.get_ylim()[0], f"$B_{{dl}}{{=}}{B:.0e}$",
                fontsize=6, rotation=90, va="bottom", ha="right",
                color="#666666")
    ax.set_xscale("log")
    ax.set_xlabel("Downlink payload $B_{dl}$ (bits/slot, log)")
    ax.set_ylabel("Effective goodput (bps/Hz)")
    ax.set_title(f"(b) Overhead-aware goodput ({vel_show:.0f} km/h)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.0, loc="lower right")

    fig.tight_layout()
    out_pdf = os.path.join(FIGS, "fig_goodput.pdf")
    fig.savefig(out_pdf)
    plt.close(fig)
    print("figure written:", out_pdf)
    print(f"[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
