"""
Residual-statistics figure for the Grassmann predictive CSI feedback paper.

Reuses the EXACT data path of main.py (3GPP-like GSCM channel generator,
persistence predictor, Lloyd-Max + entropy-coded residual feedback) but avoids
the heavy torch/model imports by inlining the (trivial) flat<->tangent helpers.
Runs over the same 5 seeds x 3 speeds used in results_multiseed.json so the
numbers are directly comparable.

Outputs:
  - paper/figs/fig_residual_stats.pdf   (3 panels: CDF, entropy vs fixed, payload)
  - residual_stats.json                 (all numbers used in the manuscript)
"""
from __future__ import annotations
import os
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from channel import MIMOChannelGenerator
from grassmann import (
    subspace_from_channel,
    grassmann_log,
    grassmann_exp,
    chordal_distance,
    design_lloyd_max,
    lloyd_quantize,
    entropy_bits_per_symbol,
    full_feedback_bit_count,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)

# --- mirror main.py CONFIG geometry -----------------------------------------
N_T, N_R, R = 32, 4, 4
N_RAYS = 8
CARRIER_GHZ = 3.5
SAMPLE_INTERVAL_S = 1e-3
N_SLOTS_TRAIN = 4000
N_SLOTS_TEST = 1000
SEQ_LEN = 20
N_BITS_RESYNC = 6
DRIFT_THRESHOLD = 0.15
VELOCITIES = [10.0, 20.0, 30.0]
SEEDS = [42, 123, 2024, 7, 99]
N_FULL = 2 * N_T * R            # real+imag scalars per tangent / subspace
BITS_UNIFORM = [1, 2, 3, 4]    # residual Lloyd-Max rates to analyse


def tangent_to_flat(tau: np.ndarray) -> np.ndarray:
    return np.concatenate([tau.real.flatten(), tau.imag.flatten()], axis=0)


def flat_to_tangent(vec: np.ndarray, n: int, r: int) -> np.ndarray:
    half = n * r
    return vec[:half].reshape(n, r) + 1j * vec[half:].reshape(n, r)


def generate_subspaces(seed: int, vel: float):
    rng = np.random.default_rng(seed)
    gen = MIMOChannelGenerator(
        N_t=N_T, N_r=N_R, n_rays=N_RAYS,
        velocity_kmh=vel, carrier_freq_GHz=CARRIER_GHZ,
        sample_interval_s=SAMPLE_INTERVAL_S,
        n_slots=N_SLOTS_TRAIN + N_SLOTS_TEST, rng=rng,
    )
    H_all = gen.generate()
    V_list = []
    for t in range(H_all.shape[0]):
        V, _, _ = subspace_from_channel(H_all[t])
        V_list.append(V[:, :R])
    V_all = np.array(V_list)
    n_tr = N_SLOTS_TRAIN
    return V_all[:n_tr], V_all[n_tr:]


def run_persistence(V_test: np.ndarray):
    """Exact re-implementation of main.predict_all_slots (persistence branch)."""
    T = V_test.shape[0]
    V_history = [V_test[t].copy() for t in range(SEQ_LEN + 1)]
    out = {"V_pred": [], "V_true": [], "resync": [], "drift": []}
    for t in range(SEQ_LEN + 1, T):
        tau_hist = np.array(
            [tangent_to_flat(grassmann_log(V_history[k - 1], V_history[k]))
             for k in range(1, len(V_history))], dtype=np.float64)[-SEQ_LEN:]
        pred_flat = tau_hist[-1]  # persistence: repeat last tangent step
        V_pred = grassmann_exp(V_history[-1], flat_to_tangent(pred_flat, N_T, R))
        V_true = V_test[t]
        drift = chordal_distance(V_pred, V_true)
        out["V_pred"].append(V_pred)
        out["V_true"].append(V_true)
        out["resync"].append(drift > DRIFT_THRESHOLD)
        out["drift"].append(drift)
        V_history.append(V_true.copy())
        if len(V_history) > SEQ_LEN + 1:
            V_history.pop(0)
    for k in out:
        out[k] = np.array(out[k])
    return out


def collect():
    resid_all = []          # |complex residual entries| (non-resync), pooled
    v_all = []              # |complex full-subspace entries|, pooled
    fulltan_all = []        # |complex full tangent (true evolution) entries|
    per_vel = {}            # velocity -> dict of stats
    for vel in VELOCITIES:
        v_resid = []
        v_entries = []
        v_fulltan = []
        seed_ent = []        # per-seed list of per-b entropy dicts
        resync_rates = []
        payload_pool = []    # per-slot payload (bits) across seeds
        for seed in SEEDS:
            V_train, V_test = generate_subspaces(seed, vel)
            preds = run_persistence(V_test)
            mask = preds["resync"]
            resync_rates.append(float(mask.mean()))
            # residual (proposed target) entries
            rcal = []
            for i in range(len(preds["V_true"])):
                if mask[i]:
                    continue
                tau = grassmann_log(preds["V_pred"][i], preds["V_true"][i])
                rcal.append(np.concatenate([tau.real.flatten(), tau.imag.flatten()]))
            rcal = np.concatenate(rcal)
            resid_all.append(np.abs(rcal))
            v_resid.append(rcal)
            # full subspace entries (FSF target)
            Vf = np.concatenate([V_test.real.flatten(), V_test.imag.flatten()])
            v_all.append(np.abs(Vf))
            v_entries.append(Vf)
            # full tangent (true consecutive evolution)
            ft = []
            for t in range(1, V_test.shape[0]):
                tau = grassmann_log(V_test[t - 1], V_test[t])
                ft.append(np.concatenate([tau.real.flatten(), tau.imag.flatten()]))
            ft = np.abs(np.concatenate(ft))
            fulltan_all.append(ft)
            v_fulltan.append(ft)
            # entropy / payload for each Lloyd-Max rate (per seed)
            ent_rows_seed = []
            for b in BITS_UNIFORM:
                levels, boundaries = design_lloyd_max(rcal, b)
                L = 2 ** b
                real_idx, imag_idx = [], []
                n_resid = 0
                bits_fixed = []
                for i in range(len(preds["V_true"])):
                    if mask[i]:
                        bits_fixed.append(full_feedback_bit_count(N_T, R, N_BITS_RESYNC))
                    else:
                        tau = grassmann_log(preds["V_pred"][i], preds["V_true"][i])
                        _, ir = lloyd_quantize(tau.real.flatten(), levels, boundaries)
                        _, ii = lloyd_quantize(tau.imag.flatten(), levels, boundaries)
                        real_idx.append(ir); imag_idx.append(ii)
                        bits_fixed.append(2 * b * N_T * R)
                        n_resid += 1
                Hr = entropy_bits_per_symbol(np.concatenate(real_idx), L)
                Hi = entropy_bits_per_symbol(np.concatenate(imag_idx), L)
                n_resync = len(bits_fixed) - n_resid
                # entropy-coded ACTUAL rate (per main.py): each complex entry has
                # one real + one imag scalar, so N_t*r scalars of each kind.
                ent_avg = (n_resid * N_T * R * (Hr + Hi)
                           + n_resync * full_feedback_bit_count(N_T, R, N_BITS_RESYNC)) \
                          / len(bits_fixed)
                fixed_nom = 2 * b * N_T * R
                # per-slot payload distribution (fixed nominal residual vs resync)
                pay = np.array([full_feedback_bit_count(N_T, R, N_BITS_RESYNC)
                                if m else fixed_nom for m in mask])
                ent_rows_seed.append({
                    "b": b, "Hr": float(Hr), "Hi": float(Hi),
                    "H_sym": float(Hr + Hi),
                    "entropy_bits": float(ent_avg),
                    "fixed_nominal_bits": float(fixed_nom),
                    "savings_vs_fixed_pct": float(100 * (1 - ent_avg / fixed_nom)),
                    "resync_rate": float(mask.mean()),
                    "payload_median": float(np.median(pay)),
                    "payload_p95": float(np.percentile(pay, 95)),
                    "payload_max": float(pay.max()),
                })
            seed_ent.append(ent_rows_seed)
            # payload pooled for this velocity (b=1 residual nominal)
            pay1 = np.array([full_feedback_bit_count(N_T, R, N_BITS_RESYNC)
                             if m else 2 * 1 * N_T * R for m in mask])
            payload_pool.append(pay1)
        # Average entropy metrics over seeds for this velocity.
        ent_avg_rows = []
        for bi in range(len(BITS_UNIFORM)):
            row = {"b": BITS_UNIFORM[bi]}
            for key in ("Hr", "Hi", "H_sym", "entropy_bits", "fixed_nominal_bits",
                        "savings_vs_fixed_pct", "resync_rate", "payload_median",
                        "payload_p95", "payload_max"):
                row[key] = float(np.mean([s[bi][key] for s in seed_ent]))
            ent_avg_rows.append(row)
        per_vel[str(vel)] = {
            "residual_scale_99": float(np.percentile(np.abs(np.concatenate(v_resid)), 99)),
            "v_scale_max": float(np.max(np.abs(np.concatenate(v_entries)))),
            "fulltan_99": float(np.percentile(np.concatenate(v_fulltan), 99)),
            "resync_rate_mean": float(np.mean(resync_rates)),
            "entropy": ent_avg_rows,
            "payload_median": float(np.median(np.concatenate(payload_pool))),
            "payload_p95": float(np.percentile(np.concatenate(payload_pool), 95)),
            "payload_max": float(np.concatenate(payload_pool).max()),
        }
    return {
        "pooled": {
            "resid_abs": np.concatenate(resid_all),
            "v_abs": np.concatenate(v_all),
            "fulltan_abs": np.concatenate(fulltan_all),
        },
        "per_velocity": per_vel,
    }


def main():
    cache = os.path.join(ROOT, "_resid_pool_cache.npz")
    if os.path.exists(cache):
        print("[cache] loading pooled arrays from", cache)
        z = np.load(cache, allow_pickle=True)
        data = json.loads(z["meta"].item())
        pooled = {
            "resid_abs": z["resid_abs"],
            "v_abs": z["v_abs"],
            "fulltan_abs": z["fulltan_abs"],
        }
        data["pooled"] = pooled
    else:
        data = collect()
        pooled = data["pooled"]
        np.savez(cache, resid_abs=pooled["resid_abs"], v_abs=pooled["v_abs"],
                 fulltan_abs=pooled["fulltan_abs"],
                 meta=json.dumps({k: v for k, v in data.items() if k != "pooled"}))
        print("[cache] saved pooled arrays to", cache)
    resid = pooled["resid_abs"]
    vfull = pooled["v_abs"]
    ft = pooled["fulltan_abs"]

    tau_max = float(np.percentile(resid, 99))
    r_max = float(np.max(vfull))
    fulltan_max = float(np.percentile(ft, 99))
    ratio = tau_max / r_max

    # ---- numbers dump ----
    stats = {
        "geometry": {"N_t": N_T, "r": R, "N_full_scalars": N_FULL,
                     "n_bits_resync": N_BITS_RESYNC,
                     "resync_bits": full_feedback_bit_count(N_T, R, N_BITS_RESYNC),
                     "FSF_8b_bits": full_feedback_bit_count(N_T, R, 8)},
        "pooled": {"tau_max_99": tau_max, "r_max": r_max,
                   "fulltan_99": fulltan_max, "ratio_tau_over_r": ratio,
                   "ratio_tau_over_fulltan": tau_max / fulltan_max},
        "per_velocity": data["per_velocity"],
    }
    with open(os.path.join(ROOT, "residual_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print("== POOLED residual statistics ==")
    print(f"  tau_max (99th pct |residual entry|) = {tau_max:.5f}")
    print(f"  r_max  (max |V entry|)             = {r_max:.4f}")
    print(f"  fulltan_99 (99th pct |true evol|)  = {fulltan_max:.4f}")
    print(f"  tau_max / r_max  = {ratio:.4f}  (~{np.log10(ratio):.1f} orders)")
    print(f"  tau_max / fulltan_99 = {tau_max / fulltan_max:.4f}")
    for vel in VELOCITIES:
        pv = data["per_velocity"][str(vel)]
        print(f"  @{vel:.0f} km/h  residual_scale_99={pv['residual_scale_99']:.5f} "
              f"v_scale_max={pv['v_scale_max']:.4f} "
              f"resync_rate={pv['resync_rate_mean']:.4f}")
        for e in pv["entropy"]:
            print(f"     b={e['b']}: H_sym={e['H_sym']:.3f} "
                  f"entropy_bits={e['entropy_bits']:.0f} "
                  f"fixed={e['fixed_nominal_bits']:.0f} "
                  f"save={e['savings_vs_fixed_pct']:.1f}% "
                  f"pay_max={e['payload_max']:.0f}")

    # ---- Figure 4 ----
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif",
    })
    COL = {"prop": "#c1272d", "fb": "#1f77b4", "gray": "#7f7f7f"}

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2))

    # Panel (a): CDF of |entry| magnitudes (residual vs full subspace)
    ax = axes[0]
    for arr, c, lbl in [(resid, COL["prop"], "Residual $\\tau$ (proposed)"),
                        (vfull, COL["fb"], "Full subspace $V$ (FSF)")]:
        s = np.sort(arr)
        cdf = np.arange(1, s.size + 1) / s.size
        ax.plot(s, cdf, lw=1.3, color=c, label=lbl)
    ax.axvline(tau_max, color=COL["prop"], ls="--", lw=1.0)
    ax.axvline(r_max, color=COL["fb"], ls="--", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("$|\\text{entry}|$ (magnitude)")
    ax.set_ylabel("Cumulative probability")
    ax.set_title("Magnitude dynamic range")
    ax.grid(True, which="both", alpha=0.25)
    ax.annotate(f"$\\tau_{{\\max}}$={tau_max:.1e}\n($99^{{\\mathrm{{th}}}}$ pct)",
                xy=(tau_max, 0.99), xytext=(0.04, 0.54),
                textcoords="axes fraction", ha="left",
                color=COL["prop"], fontsize=7,
                arrowprops=dict(arrowstyle="-", color=COL["prop"], lw=0.6))
    ax.annotate(f"$r_{{\\max}}$={r_max:.2f}\n(full scale)",
                xy=(r_max, 0.99), xytext=(0.04, 0.80),
                textcoords="axes fraction", ha="left",
                color=COL["fb"], fontsize=7,
                arrowprops=dict(arrowstyle="-", color=COL["fb"], lw=0.6))
    ax.text(0.03, 0.10, f"$\\tau_{{\\max}}/r_{{\\max}}={ratio:.1e}$\n($\\approx$"
            f"{abs(np.log10(ratio)):.1f} orders)", transform=ax.transAxes,
            fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="gray", lw=0.5))

    # Panel (b): entropy-coded vs fixed-length bits/slot
    ax = axes[1]
    bvals = np.array(BITS_UNIFORM)
    ent_b = [data["per_velocity"][str(VELOCITIES[0])]["entropy"][i]["entropy_bits"]
             for i in range(len(bvals))]
    fix_b = [data["per_velocity"][str(VELOCITIES[0])]["entropy"][i]["fixed_nominal_bits"]
             for i in range(len(bvals))]
    w = 0.36
    ax.bar(bvals - w / 2, fix_b, w, color=COL["gray"], edgecolor="black", lw=0.4,
           label="Fixed length $2bN_t r$")
    ax.bar(bvals + w / 2, ent_b, w, color=COL["prop"], edgecolor="black", lw=0.4,
           label="Entropy-coded (arith.)")
    ax.axhline(stats["geometry"]["FSF_8b_bits"], color=COL["fb"], ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(150, stats["geometry"]["FSF_8b_bits"] * 3.0)
    ax.text(4.45, stats["geometry"]["FSF_8b_bits"] * 0.75,
            f"FSF 8 b/entry = {stats['geometry']['FSF_8b_bits']:.0f} b",
            color=COL["fb"], fontsize=6.8, va="top", ha="right")
    ax.set_xticks(bvals)
    ax.set_xlabel("Residual Lloyd–Max rate $b$ (b/real-scalar)")
    ax.set_ylabel("Bits per slot (log)")
    ax.set_title("Rate: entropy vs fixed")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(fontsize=6.5, loc="upper left")

    # Panel (c): per-slot payload worst-case (resync-driven)
    ax = axes[2]
    pv = data["per_velocity"][str(VELOCITIES[0])]
    labels = ["Median", "95th pct", "Max"]
    vals = [pv["payload_median"], pv["payload_p95"], pv["payload_max"]]
    bars = ax.bar(labels, vals, color=[COL["prop"], COL["prop"], "#7a0000"],
                  edgecolor="black", lw=0.4)
    resync_bits = stats["geometry"]["resync_bits"]
    ax.axhline(resync_bits, color="#7a0000", ls="--", lw=1.0)
    ax.text(2.4, resync_bits * 0.93, f"resync fallback\n={resync_bits:.0f} b",
            color="#7a0000", fontsize=6.8, va="top", ha="right")
    ax.axhline(stats["geometry"]["FSF_8b_bits"], color=COL["fb"], ls=":", lw=1.0)
    ax.text(0.25, stats["geometry"]["FSF_8b_bits"] * 1.02,
            f"FSF 8 b/entry = {stats['geometry']['FSF_8b_bits']:.0f}",
            color=COL["fb"], fontsize=6.8, va="bottom", ha="left")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}",
                ha="center", fontsize=7)
    ax.set_ylim(0, stats["geometry"]["FSF_8b_bits"] * 1.18)
    ax.set_ylabel("Bits per slot")
    ax.set_title("Payload (worst case)\nresidual $\\leq$256 / resync 1536")
    ax.grid(True, axis="y", alpha=0.25)
    ax.text(0.03, 0.52, "guard idle\n($\\leq$0.14\\%)",
            transform=ax.transAxes, ha="left", va="center",
            fontsize=6.5, color="gray")

    fig.tight_layout()
    out_pdf = os.path.join(FIGS, "fig_residual_stats.pdf")
    fig.savefig(out_pdf)
    plt.close(fig)
    print("figure written:", out_pdf)


if __name__ == "__main__":
    main()
