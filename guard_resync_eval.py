"""Reviewer round 2 -- two new experiments on real data.

(1) Adaptive drift-guard threshold:  fixed delta -> causal rule that tracks the
    local drift scale,  delta_t = quantile_{1-r*}( drift[t-W:t-1] ),  so that a
    single design gives a speed-invariant firing rate.

(2) Re-synchronization design:  (a) shows that simply *coarsening* the
    full-subspace report fails (its rate-accuracy curve has a cliff: below
    6 b/entry it is worse than not re-synchronizing at all); (b) shows that the
    drift tangent is 94--95% rank-1, so a *structured* rank-limited report
    dominates: rank-1 at ~438 bit beats the 1536-bit report, rank-2 at ~876 bit
    is an order of magnitude more accurate.

Writes guard_resync_results.json and paper/figs/fig_guard_resync.pdf(+png).
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from grassmann import (chordal_distance, grassmann_log, grassmann_exp,
                       quantize_full_subspace, full_feedback_bit_count)
from metrics import compute_nmse_series
from sensitivity_analysis import generate_V_test, SEEDS, SPEEDS, N_T, R

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)
CACHE = os.path.join(ROOT, "_guard_resync_Vcache.npz")

DELTA_FIX = 0.15
W = 200
DMIN, DMAX = 0.005, 0.5
TARGETS = [(0.01, "ad1"), (0.05, "ad5")]
B_LIST = [1, 2, 3, 4, 5, 6, 8]          # unstructured full-subspace report
RANK_LIST = [(1, 4), (1, 6), (1, 8), (2, 4), (2, 6), (2, 8)]
B_ANGLE = 6

COL = {"fix": "#1f77b4", "a1": "#c1272d", "a5": "#2ca02c",
       "full": "#9467bd", "rk": "#c1272d", "none": "#777777"}

# --------------------------------------------------------------------------
if os.path.exists(CACHE):
    z = np.load(CACHE)
    VC = {(int(k.split("_")[0][1:]), float(k.split("_")[1][1:])): z[k] for k in z.files}
    print("[cache] V_test loaded")
else:
    VC = {(s, v): generate_V_test(s, v) for s in SEEDS for v in SPEEDS}
    np.savez(CACHE, **{f"s{s}_v{v}": V for (s, v), V in VC.items()})
    print("[cache] built")


def drift_series(V):
    T = V.shape[0]
    drift = np.full(T, np.nan)
    pred = [None] * T
    for t in range(2, T):
        pred[t] = grassmann_exp(V[t - 1], grassmann_log(V[t - 2], V[t - 1]))
        drift[t] = chordal_distance(pred[t], V[t])
    return drift, pred


def adapt(d, r_target, W_):
    fires = np.zeros(d.shape, bool)
    dts = np.full(d.shape, np.nan)
    for i in range(d.shape[0]):
        past = d[max(0, i - W_):i]
        past = past[~np.isnan(past)]
        if past.size < 10 or np.isnan(d[i]):
            continue
        dt = float(np.clip(np.quantile(past, 1.0 - r_target), DMIN, DMAX))
        dts[i] = dt
        fires[i] = d[i] > dt
    return fires, dts


def uq(x, b, lo, hi):
    step = (hi - lo) / (2 ** b)
    return np.clip(np.round((x - lo) / step) * step + lo, lo, hi)


def rank_report(tau, Vpred, k, bu):
    U, S, Vh = np.linalg.svd(tau, full_matrices=False)
    Uq = uq(U[:, :k].real, bu, -1, 1) + 1j * uq(U[:, :k].imag, bu, -1, 1)
    Vq = uq(Vh[:k, :].conj().T.real, bu, -1, 1) \
        + 1j * uq(Vh[:k, :].conj().T.imag, bu, -1, 1)
    Sq = uq(np.clip(S[:k], 0, np.pi / 2), B_ANGLE, 0, np.pi / 2)
    tau_q = Uq @ np.diag(Sq) @ Vq.conj().T
    return grassmann_exp(Vpred, tau_q), k * B_ANGLE + 2 * bu * (N_T + R) * k


# --------------------------------------------------------------------------
agg = {v: {} for v in SPEEDS}
keys = ["fix15", "ad1", "ad5", "dt1", "dt5", "p50", "p99", "dmax",
        "nmse_none", "resync_rate", "sv1"] + [f"nmse_b{b}" for b in B_LIST]
for v in SPEEDS:
    for k in keys:
        agg[v][k] = []
rank_acc = {v: {f"k{k}_b{bu}": [] for k, bu in RANK_LIST} for v in SPEEDS}

for vel in SPEEDS:
    for seed in SEEDS:
        V = VC[(seed, vel)]
        drift, pred = drift_series(V)
        d = drift[~np.isnan(drift)]
        a = agg[vel]
        a["p50"].append(float(np.median(d)))
        a["p99"].append(float(np.percentile(d, 99)))
        a["dmax"].append(float(d.max()))
        a["fix15"].append(float(np.mean(d > DELTA_FIX)))
        a["resync_rate"].append(float(np.mean(d > DELTA_FIX)))
        for r_t, key in TARGETS:
            f, dt = adapt(drift, r_t, W)
            a[key].append(float(f.mean()))
            a[f"dt{key[-1]}"].append(float(np.nanmedian(dt)))

        vs = float(np.max(np.abs(np.concatenate([V.real.ravel(), V.imag.ravel()]))))
        for b in B_LIST:
            Vq = [quantize_full_subspace(V[t], b, vs) for t in range(V.shape[0])]
            a[f"nmse_b{b}"].append(compute_nmse_series(Vq, list(V)))

        fired = np.where(~np.isnan(drift) & (drift > DELTA_FIX))[0]
        if fired.size == 0:
            continue
        a["nmse_none"].append(compute_nmse_series(
            [pred[t] for t in fired], [V[t] for t in fired]))
        sv = []
        for t in fired:
            tau = grassmann_log(pred[t], V[t])
            s2 = np.linalg.svd(tau, compute_uv=False) ** 2
            sv.append(s2 / s2.sum())
            for k, bu in RANK_LIST:
                Vh_, _ = rank_report(tau, pred[t], k, bu)
                rank_acc[vel][f"k{k}_b{bu}"].append(
                    compute_nmse_series([Vh_], [V[t]]))
        a["sv1"].append(float(np.mean([s[0] for s in sv])))

stat = {str(v): {k: {"mean": float(np.nanmean(agg[v][k])),
                     "std": float(np.nanstd(agg[v][k], ddof=1))} for k in keys}
        for v in SPEEDS}
for v in SPEEDS:
    for key, vals in rank_acc[v].items():
        stat[str(v)][key] = {"mean": float(np.mean(vals)) if vals else float("nan")}
    for k, bu in RANK_LIST:
        stat[str(v)][f"bits_k{k}_b{bu}"] = k * B_ANGLE + 2 * bu * (N_T + R) * k

# feedback budget -----------------------------------------------------------
bres = {}
rms = json.load(open(os.path.join(ROOT, "results_multiseed.json")))["aggregate"]
for v in ["10.0", "20.0", "30.0"]:
    bres[v] = float(rms[v]["proposed_lloydmax"][0]["avg_feedback_bits"]["mean"])
mob = json.load(open(os.path.join(ROOT, "mobility_ext_results.json")))["aggregate"]
for v in ["40.0", "50.0"]:
    r = float(mob[v]["resync_rate"]["mean"])
    bits = float(mob[v]["bits"]["mean"])
    bres[v] = (bits - r * full_feedback_bit_count(N_T, R, 6)) / (1.0 - r)
budget = {}
for v in SPEEDS:
    sv = str(v)
    r = stat[sv]["resync_rate"]["mean"]
    budget[sv] = {"residual_only_bits": bres[sv], "resync_rate": r,
                  "payload": {}}
    for b in B_LIST:
        pay = full_feedback_bit_count(N_T, R, b)
        budget[sv]["payload"][f"full_b{b}"] = {
            "bits": pay, "avg_bits_per_slot": (1 - r) * bres[sv] + r * pay,
            "nmse": stat[sv][f"nmse_b{b}"]["mean"]}
    for k, bu in RANK_LIST:
        pay = stat[sv][f"bits_k{k}_b{bu}"]
        budget[sv]["payload"][f"rank{k}_b{bu}"] = {
            "bits": pay, "avg_bits_per_slot": (1 - r) * bres[sv] + r * pay,
            "nmse": stat[sv][f"k{k}_b{bu}"]["mean"]}

# --------------------------------------------------------------------------
print(f"\n{'km/h':>5} {'driftP99':>9} {'fix.15':>7} {'ad1%':>7} {'ad5%':>7} "
      f"{'dt(5%)':>8} {'top-SV':>7}")
for v in SPEEDS:
    s = stat[str(v)]
    print(f"{v:5.0f} {s['p99']['mean']:9.4f} {s['fix15']['mean']*100:6.2f}% "
          f"{s['ad1']['mean']*100:6.2f}% {s['ad5']['mean']*100:6.2f}% "
          f"{s['dt5']['mean']:8.4f} {s['sv1']['mean']*100:6.1f}%")

print("\nre-sync report @50 km/h  (drifted prediction = %.2e)"
      % stat["50.0"]["nmse_none"]["mean"])
for b in B_LIST:
    e = budget["50.0"]["payload"][f"full_b{b}"]
    print(f"  full {b} b/entry : {e['bits']:5d} bit  NMSE={e['nmse']:.2e}  "
          f"avg={e['avg_bits_per_slot']:6.1f}")
for k, bu in RANK_LIST:
    e = budget["50.0"]["payload"][f"rank{k}_b{bu}"]
    print(f"  rank-{k} {bu} b/dir : {e['bits']:5d} bit  NMSE={e['nmse']:.2e}  "
          f"avg={e['avg_bits_per_slot']:6.1f}")

json.dump({"config": {"N_t": N_T, "r": R, "delta_fix": DELTA_FIX, "W": W,
                      "targets": [t[0] for t in TARGETS], "b_list": B_LIST,
                      "rank_list": RANK_LIST},
           "per_speed": stat, "budget": budget},
          open(os.path.join(ROOT, "guard_resync_results.json"), "w"), indent=2)

# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.92))

ax = axes[0]
FLOOR = 1e-2
yfix = [stat[str(v)]["fix15"]["mean"] * 100 for v in SPEEDS]
yfix_p = [max(y, FLOOR) for y in yfix]
ax.plot(SPEEDS, yfix_p, "-o", color=COL["fix"], lw=1.4, ms=4,
        label=r"fixed $\delta=0.15$")
zi = [i for i, y in enumerate(yfix) if y == 0.0]
ax.plot([SPEEDS[i] for i in zi], [yfix_p[i] for i in zi], "o", mfc="white",
        mec=COL["fix"], ms=4, mew=1.2)
ax.plot(SPEEDS, [stat[str(v)]["ad1"]["mean"] * 100 for v in SPEEDS], "--s",
        color=COL["a1"], lw=1.3, ms=4, label=r"adaptive, target $1\%$")
ax.plot(SPEEDS, [stat[str(v)]["ad5"]["mean"] * 100 for v in SPEEDS], ":^",
        color=COL["a5"], lw=1.3, ms=4, label=r"adaptive, target $5\%$")
ax.set_yscale("log")
ax.set_ylim(3e-3, 1.5e2)
ax.set_xlabel("Mobility (km/h)", fontsize=7)
ax.set_ylabel("Guard firing rate (\\%)", fontsize=7)
ax.set_title("(a) Firing rate vs mobility", fontsize=7.5)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=6, loc="upper left")
ax.tick_params(labelsize=6.5)

ax = axes[1]
ax.plot(SPEEDS, [stat[str(v)]["dt5"]["mean"] for v in SPEEDS], ":^",
        color=COL["a5"], lw=1.3, ms=4, label=r"adaptive ($5\%$)")
ax.plot(SPEEDS, [stat[str(v)]["dt1"]["mean"] for v in SPEEDS], "--s",
        color=COL["a1"], lw=1.3, ms=4, label=r"adaptive ($1\%$)")
ax.axhline(DELTA_FIX, color=COL["fix"], lw=1.2, label=r"fixed $0.15$")
ax.set_yscale("log")
ax.set_xlabel("Mobility (km/h)", fontsize=7)
ax.set_ylabel(r"Threshold $\delta_t$ (median)", fontsize=7)
ax.set_title(r"(b) Auto-scaled threshold", fontsize=7.5)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=6, loc="upper left")
ax.tick_params(labelsize=6.5)

ax = axes[2]
xf = [budget["50.0"]["payload"][f"full_b{b}"]["bits"] for b in B_LIST]
yf = [budget["50.0"]["payload"][f"full_b{b}"]["nmse"] for b in B_LIST]
ax.plot(xf, yf, "-o", color=COL["full"], lw=1.4, ms=4,
        label="unstructured full-subspace report")
xr = [budget["50.0"]["payload"][f"rank{k}_b{bu}"]["bits"] for k, bu in RANK_LIST
      if k == 1]
yr = [budget["50.0"]["payload"][f"rank{k}_b{bu}"]["nmse"] for k, bu in RANK_LIST
      if k == 1]
xr2 = [budget["50.0"]["payload"][f"rank{k}_b{bu}"]["bits"] for k, bu in RANK_LIST
       if k == 2]
yr2 = [budget["50.0"]["payload"][f"rank{k}_b{bu}"]["nmse"] for k, bu in RANK_LIST
       if k == 2]
ax.plot(xr, yr, "-s", color=COL["rk"], lw=1.4, ms=4, label="rank-1 report")
ax.plot(xr2, yr2, "-^", color="#e08214", lw=1.4, ms=4, label="rank-2 report")
nn = stat["50.0"]["nmse_none"]["mean"]
ax.axhline(nn, color=COL["none"], lw=1.1, ls="--", label="no re-sync")
ax.set_xscale("log")
ax.set_yscale("log")
from matplotlib.ticker import NullFormatter
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([256, 512, 1024, 2048])
ax.set_xticklabels(["256", "512", "1024", "2048"])
ax.set_xlim(230, 2400)
ax.set_xlabel("Re-sync payload (bits)", fontsize=7)
ax.set_ylabel("Delivered NMSE", fontsize=7)
ax.set_title("(c) Re-sync rate--accuracy", fontsize=7.5)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=5.8, loc="lower left")
ax.tick_params(labelsize=6.5)

fig.tight_layout(pad=0.4)
fig.savefig(os.path.join(FIGS, "fig_guard_resync.pdf"))
fig.savefig(os.path.join(FIGS, "fig_guard_resync.png"), dpi=200)
plt.close(fig)
print("\nfigure:", os.path.join(FIGS, "fig_guard_resync.pdf"))
