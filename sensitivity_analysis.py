"""
Sensitivity analysis for the Grassmann predictive CSI feedback paper.

Sweeps the design / mobility parameters that bound the "moderate mobility"
claim in the manuscript:
    - guard / re-synchronization threshold  delta in {0.10, 0.15, 0.20}
    - history length                       S     in {10, 20, 40}
    - mobility                             speed in {10, 20, 30, 40, 50} km/h
over the same 5 seeds used elsewhere.

Reported per (delta, S, speed):
    - guard (resync) firing rate : fraction of slots with chordal drift > delta
    - closure bias               : round-trip Exp(Log(.,.)) chordal error on the
                                    *residual step* used by the feedback loop
                                    (manifold-map accuracy; independent of delta/S).
                                    The whole-step round trip is also reported as a
                                    reference and closes to machine precision.
    - inter-slot principal angle : the geodesic step size that drives the residual
                                    magnitude (the *operative* mobility driver)

The persistence predictor (paper default) uses only the last two subspaces, so
S affects only the warm-up window; we sweep it faithfully and report the result
(the method is, as a bonus, robust to the history length).

Outputs:
    - paper/figs/fig_sensitivity.pdf
    - sensitivity_results.json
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

DELTAS = [0.10, 0.15, 0.20]
S_HISTORY = [10, 20, 40]
SPEEDS = [10.0, 20.0, 30.0, 40.0, 50.0]
SEEDS = [42, 123, 2024, 7, 99]


def generate_V_test(seed: int, vel: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gen = MIMOChannelGenerator(
        N_t=N_T, N_r=N_R, n_rays=N_RAYS, velocity_kmh=vel,
        carrier_freq_GHz=CARRIER_GHZ, sample_interval_s=SAMPLE_INTERVAL_S,
        n_slots=N_SLOTS_TRAIN + N_SLOTS_TEST, rng=rng,
    )
    H_all = gen.generate()
    V_list = []
    for t in range(H_all.shape[0]):
        V, _, _ = subspace_from_channel(H_all[t])
        V_list.append(V[:, :R])
    return np.array(V_list)[N_SLOTS_TRAIN:]   # (T_test, N_t, r)


def inter_slot_metrics(V_test: np.ndarray):
    """Precompute, per prediction/transition index, the quantities the guard
    watches and the manifold-map closure error.

    Returns dict with arrays indexed by the *transition* t in [1, T-1):
      drift[t]        : chordal( Exp(V[t-1], Log(V[t-2],V[t-1])), V[t] )  (persistence)
      closure[t]      : residual-step Log/Exp closure  = chordal( V[t],
                        Exp(V_pred[t], Log(V_pred[t], V[t])) )            (paper claim)
      closure_full[t] : whole-step Log/Exp closure = chordal( V[t],
                        Exp(V[t-1], Log(V[t-1], V[t])) )                  (reference)
      maxangle[t]     : largest principal angle between V[t-1] and V[t] (rad)
    drift is defined from t=2 (needs t-2); we pad index 1 with NaN so all
    arrays share the same indexing window used by the S slice.
    """
    T = V_test.shape[0]
    drift = np.full(T, np.nan)
    closure = np.full(T, np.nan)
    closure_full = np.full(T, np.nan)
    maxangle = np.full(T, np.nan)
    for t in range(1, T):
        Vp, Vc = V_test[t - 1], V_test[t]
        # whole-step manifold-map closure on the true transition
        tau = grassmann_log(Vp, Vc)
        Vc_rt = grassmann_exp(Vp, tau)
        closure_full[t] = chordal_distance(Vc, Vc_rt)
        # largest principal angle (geodesic step size)
        Yperp = Vc - Vp @ (Vp.conj().T @ Vc)
        _, Svals, _ = np.linalg.svd(Yperp, full_matrices=False)
        Svals = np.clip(Svals, 0.0, 1.0 - 1e-10)
        maxangle[t] = float(np.arcsin(Svals.max()))
        # persistence prediction drift (needs t-2)
        if t >= 2:
            Vpp = V_test[t - 2]
            tau_l = grassmann_log(Vpp, Vp)
            Vpred = grassmann_exp(Vp, tau_l)
            drift[t] = chordal_distance(Vpred, Vc)
            # residual-step manifold-map closure (the feedback loop's round trip)
            tau_r = grassmann_log(Vpred, Vc)
            Vc_rr = grassmann_exp(Vpred, tau_r)
            closure[t] = chordal_distance(Vc, Vc_rr)
    return {"drift": drift, "closure": closure,
            "closure_full": closure_full, "maxangle": maxangle}


def main():
    t0 = time.time()
    # cache generated subspaces so re-runs are instant
    cache_path = os.path.join(ROOT, "_sens_Vtest_cache.npz")
    if os.path.exists(cache_path):
        print("[cache] loading V_test arrays")
        z = np.load(cache_path, allow_pickle=True)
        Vcache = {k: z[k] for k in z.files}
    else:
        Vcache = {}
        for seed in SEEDS:
            for vel in SPEEDS:
                key = f"s{seed}_v{vel}"
                Vcache[key] = generate_V_test(seed, vel)
        np.savez(cache_path, **Vcache)
        print("[cache] saved V_test arrays")

    # Precompute per (seed, speed) drift/closure/angle once.
    pre = {}   # (seed, vel) -> metrics
    for seed in SEEDS:
        for vel in SPEEDS:
            Vt = Vcache[f"s{seed}_v{vel}"]
            pre[(seed, vel)] = inter_slot_metrics(Vt)

    # Aggregate guard rate over (delta, S, speed, seed)
    # guard_rate[delta][S][vel] = list over seeds
    guard = {d: {s: {v: [] for v in SPEEDS} for s in S_HISTORY} for d in DELTAS}
    # also mean drift / closure / maxangle over (speed, seed) for the figure
    drift_stats = {v: [] for v in SPEEDS}      # each: dict(med, p99) over seeds
    closure_stats = {v: [] for v in SPEEDS}
    closure_full_stats = {v: [] for v in SPEEDS}
    angle_stats = {v: [] for v in SPEEDS}

    for seed in SEEDS:
        for vel in SPEEDS:
            m = pre[(seed, vel)]
            T = m["drift"].shape[0]
            # drift distribution (guard watches this) -> median / 99th pct
            dv = m["drift"][~np.isnan(m["drift"])]
            drift_stats[vel].append({
                "median": float(np.median(dv)), "p99": float(np.percentile(dv, 99))})
            cv = m["closure"][~np.isnan(m["closure"])]
            closure_stats[vel].append({
                "median": float(np.median(cv)), "p99": float(np.percentile(cv, 99))})
            cfv = m["closure_full"][~np.isnan(m["closure_full"])]
            closure_full_stats[vel].append({
                "median": float(np.median(cfv)), "p99": float(np.percentile(cfv, 99))})
            av = m["maxangle"][~np.isnan(m["maxangle"])]
            angle_stats[vel].append({
                "median": float(np.median(av)),
                "p99": float(np.percentile(av, 99)),
                "mean_deg": float(np.degrees(np.mean(av)))})
            for d in DELTAS:
                for S in S_HISTORY:
                    start = S + 1
                    dv_s = m["drift"][start:T][~np.isnan(m["drift"][start:T])]
                    if dv_s.size == 0:
                        rate = 0.0
                    else:
                        rate = float(np.mean(dv_s > d))
                    guard[d][S][vel].append(rate)

    # Build JSON
    def agg(vals):
        a = np.array(vals, dtype=float)
        return {"mean": float(a.mean()),
                "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                "n": int(a.size)}

    out = {"config": {"N_t": N_T, "r": R, "deltas": DELTAS,
                      "S_history": S_HISTORY, "speeds": SPEEDS, "seeds": SEEDS},
           "guard_rate": {},
           "drift_stats": {}, "closure_stats": {}, "closure_full_stats": {},
           "maxangle_stats": {}}
    for d in DELTAS:
        out["guard_rate"][str(d)] = {}
        for S in S_HISTORY:
            out["guard_rate"][str(d)][str(S)] = {
                str(v): agg(guard[d][S][v]) for v in SPEEDS}
    for v in SPEEDS:
        out["drift_stats"][str(v)] = {
            "median": agg([x["median"] for x in drift_stats[v]]),
            "p99": agg([x["p99"] for x in drift_stats[v]])}
        out["closure_stats"][str(v)] = {
            "median": agg([x["median"] for x in closure_stats[v]]),
            "p99": agg([x["p99"] for x in closure_stats[v]])}
        out["closure_full_stats"][str(v)] = {
            "median": agg([x["median"] for x in closure_full_stats[v]]),
            "p99": agg([x["p99"] for x in closure_full_stats[v]])}
        out["maxangle_stats"][str(v)] = {
            "median_deg": agg([np.degrees(x["median"]) for x in angle_stats[v]]),
            "p99_deg": agg([np.degrees(x["p99"]) for x in angle_stats[v]]),
            "mean_deg": agg([x["mean_deg"] for x in angle_stats[v]])}

    with open(os.path.join(ROOT, "sensitivity_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ---- console summary ----
    print("\n=== GUARD (resync) FIRING RATE  mean +/- std over seeds ===")
    header = f"{'delta':>6} {'S':>3} " + "".join(f"{v:>9.0f}" for v in SPEEDS)
    print(header)
    for d in DELTAS:
        for S in S_HISTORY:
            row = f"{d:>6.2f} {S:>3} "
            for v in SPEEDS:
                g = out["guard_rate"][str(d)][str(S)][str(v)]
                row += f"{g['mean']*100:>8.2f}%"  # placeholder width
            print(row)
    # cleaner: print one matrix per (S) for delta=0.15 with values
    print("\n--- guard rate (%) at S=20 (default-ish), delta variants ---")
    for d in DELTAS:
        print(f"delta={d}: " + ", ".join(
            f"{v:.0f}km/h={out['guard_rate'][str(d)]['20'][str(v)]['mean']*100:.2f}%"
            for v in SPEEDS))
    print("\n--- closure bias (median / 99th pct chordal) ---")
    for v in SPEEDS:
        c = out["closure_stats"][str(v)]
        print(f"  {v:.0f} km/h: median={c['median']['mean']:.2e}  p99={c['p99']['mean']:.2e}")
    print("\n--- inter-slot principal angle (deg) ---")
    for v in SPEEDS:
        a = out["maxangle_stats"][str(v)]
        print(f"  {v:.0f} km/h: median={a['median_deg']['mean']:.3f}  p99={a['p99_deg']['mean']:.3f}")
    print(f"\n[done] {time.time()-t0:.1f}s")

    # ================= FIGURE =================
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif",
    })
    COL = {"prop": "#c1272d", "fb": "#1f77b4", "grn": "#2ca02c", "pur": "#9467bd"}
    DCOL = {0.10: COL["prop"], 0.15: COL["fb"], 0.20: COL["grn"]}
    FLOOR = 3e-4   # log-axis floor for zero firing rates

    def floored(rates):
        """Map firing rates to a log axis, marking exact zeros so that a
        'never fired' point is not misread as a small positive rate."""
        r = np.asarray(rates, dtype=float)
        clipped = r <= 0.0
        return np.where(clipped, FLOOR, r), clipped

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.75))

    # (a) guard rate vs speed, one curve per delta (S=20)
    ax = axes[0, 0]
    for d in DELTAS:
        raw = [out["guard_rate"][str(d)]["20"][str(v)]["mean"] for v in SPEEDS]
        ys, clipped = floored(raw)
        ax.plot(SPEEDS, ys, "-", color=DCOL[d], lw=1.4,
                label=f"$\\delta={d:.2f}$")
        ax.plot(np.asarray(SPEEDS)[clipped], ys[clipped], "o", mfc="white",
                mec=DCOL[d], ms=4.5, mew=1.1)
        ax.plot(np.asarray(SPEEDS)[~clipped], ys[~clipped], "o",
                color=DCOL[d], ms=4.5)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.8, 1.2)
    ax.set_xlabel("Mobility (km/h)")
    ax.set_ylabel("Guard firing rate (log)")
    ax.set_title("(a) Guard firing vs mobility\n(history $S=20$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")

    # (b) guard rate vs delta, one curve per speed (S=20)
    ax = axes[0, 1]
    for i, v in enumerate(SPEEDS):
        raw = [out["guard_rate"][str(d)]["20"][str(v)]["mean"] for d in DELTAS]
        ys, clipped = floored(raw)
        c = plt.cm.viridis(i / (len(SPEEDS) - 1))
        ax.plot(DELTAS, ys, "-", color=c, lw=1.4, label=f"{v:.0f} km/h")
        ax.plot(np.asarray(DELTAS)[clipped], ys[clipped], "o", mfc="white",
                mec=c, ms=4.5, mew=1.1)
        ax.plot(np.asarray(DELTAS)[~clipped], ys[~clipped], "o", color=c, ms=4.5)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.8, 1.2)
    ax.set_xlabel("Guard threshold $\\delta$ (chordal)")
    ax.set_ylabel("Guard firing rate (log)")
    ax.set_title("(b) Guard firing vs threshold\n(history $S=20$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.5, loc="upper right")

    # (c) closure bias (residual-step round trip) + inter-slot angle vs speed
    ax = axes[1, 0]
    cl_med = [out["closure_stats"][str(v)]["median"]["mean"] for v in SPEEDS]
    cl_p99 = [out["closure_stats"][str(v)]["p99"]["mean"] for v in SPEEDS]
    clf_med = [out["closure_full_stats"][str(v)]["median"]["mean"] for v in SPEEDS]
    ax.plot(SPEEDS, cl_med, "-o", color=COL["pur"], lw=1.3, ms=3,
            label="residual-step closure (median)")
    ax.plot(SPEEDS, cl_p99, "--s", color=COL["pur"], lw=1.0, ms=3,
            label="residual-step closure (99th pct)")
    ax.plot(SPEEDS, clf_med, ":d", color="#555555", lw=1.0, ms=3,
            label="whole-step closure (median)")
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 1e-12)
    ax.set_xlabel("Mobility (km/h)")
    ax.set_ylabel("Round-trip map error (log)", color=COL["pur"])
    ax.tick_params(axis="y", labelcolor=COL["pur"])
    ax.set_title("(c) Riemannian-map closure (all steps)")
    ax.grid(True, which="both", alpha=0.25)
    ax2 = ax.twinx()
    ang = [out["maxangle_stats"][str(v)]["median_deg"]["mean"] for v in SPEEDS]
    ax2.plot(SPEEDS, ang, "-^", color=COL["prop"], lw=1.3, ms=3,
             label="inter-slot angle (median)")
    ax2.set_ylabel("Inter-slot angle (deg)", color=COL["prop"])
    ax2.tick_params(axis="y", labelcolor=COL["prop"])
    ax2.set_ylim(0, max(ang) * 1.4)
    l1, la1 = ax.get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, la1 + la2, fontsize=6.0, loc="upper left")

    # (d) history-length S robustness: guard rate vs S at delta=0.15
    ax = axes[1, 1]
    for i, v in enumerate(SPEEDS):
        raw = [out["guard_rate"]["0.15"][str(S)][str(v)]["mean"] for S in S_HISTORY]
        ys, clipped = floored(raw)
        c = plt.cm.viridis(i / (len(SPEEDS) - 1))
        ax.plot(S_HISTORY, ys, "-", color=c, lw=1.4, label=f"{v:.0f} km/h")
        ax.plot(np.asarray(S_HISTORY, dtype=float)[clipped], ys[clipped], "o",
                mfc="white", mec=c, ms=4.5, mew=1.1)
        ax.plot(np.asarray(S_HISTORY, dtype=float)[~clipped], ys[~clipped], "o",
                color=c, ms=4.5)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.8, 1.2)
    ax.set_xlabel("History length $S$")
    ax.set_ylabel("Guard firing rate (log)")
    ax.set_title("(d) Robustness to history $S$\n($\\delta=0.15$)"
                 "\n(open markers: never fired)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.5, loc="upper right")

    fig.tight_layout()
    out_pdf = os.path.join(FIGS, "fig_sensitivity.pdf")
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.replace(".pdf", ".png"), dpi=150)  # inspection copy
    plt.close(fig)
    print("figure written:", out_pdf)


if __name__ == "__main__":
    main()
