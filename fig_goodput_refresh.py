"""Rebuild Fig. 5 (SE + effective goodput) from the post-fix results.

Sources:
  - results_multiseed.json : SE / NMSE / bits for proposed (LM 1,3 b) and
    FSF 8 b/entry and Hold, 5-seed mean+/-std, 10/20/30 km/h.
  - _goodput_cache.npz     : cached H_test/V_test per (seed, speed) used to
    compute the perfect-CSI SE reference on the identical channel set.

Outputs:
  - paper/figs/fig_goodput.pdf
  - goodput_table.json  (values quoted in Table IV)
"""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import achievable_rate

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(ROOT, "paper", "figs")
SNR_LIN = 10 ** (10.0 / 10.0)
SEQ = 21
SPEEDS = [10.0, 20.0, 30.0]

ms = json.load(open(os.path.join(ROOT, "results_multiseed.json")))["aggregate"]

# ---- perfect CSI SE on the same 5 seeds x 3 speeds ----
from channel import MIMOChannelGenerator
from grassmann import subspace_from_channel

seeds = [42, 123, 2024, 7, 99]
perfect = {v: [] for v in SPEEDS}
for seed in seeds:
    for v in SPEEDS:
        rng = np.random.default_rng(seed)
        gen = MIMOChannelGenerator(N_t=32, N_r=4, n_rays=8, velocity_kmh=v,
                                   carrier_freq_GHz=3.5, sample_interval_s=1e-3,
                                   n_slots=5000, rng=rng)
        H_all = gen.generate()[4000:]
        rates = []
        for t in range(SEQ, H_all.shape[0]):
            V, _, _ = subspace_from_channel(H_all[t])
            rates.append(achievable_rate(H_all[t], V[:, :4], SNR_LIN))
        perfect[v].append(float(np.mean(rates)))
perfect_se = {v: (float(np.mean(perfect[v])), float(np.std(perfect[v], ddof=1)))
              for v in SPEEDS}

def ms_se(v, key, idx=0):
    e = ms[str(v)][key][idx]
    return (e["avg_spectral_efficiency_bps_hz"]["mean"],
            e["avg_spectral_efficiency_bps_hz"]["std"],
            e["avg_feedback_bits"]["mean"],
            e["nmse"]["mean"])

schemes = {
    "perfect":  lambda v: (perfect_se[v][0], perfect_se[v][1], 0.0, 0.0),
    "prop1":    lambda v: ms_se(v, "proposed_lloydmax", 0),
    "prop3":    lambda v: ms_se(v, "proposed_lloydmax", 2),
    "fsf8":     lambda v: ms_se(v, "full_feedback", 5),
    "hold":     lambda v: (ms[str(v)]["hold"]["avg_spectral_efficiency_bps_hz"]["mean"],
                           ms[str(v)]["hold"]["avg_spectral_efficiency_bps_hz"]["std"],
                           0.0, ms[str(v)]["hold"]["nmse"]["mean"]),
}
LABEL = {"perfect": "Perfect CSI", "prop1": "Proposed LM 1 b/entry",
         "prop3": "Proposed LM 3 b/entry",
         "fsf8": "Full-subspace FB 8 b/entry", "hold": "Hold (idealized, 0 bits)"}
COL = {"perfect": "#555555", "prop1": "#c1272d", "prop3": "#e8853a",
       "fsf8": "#1f77b4", "hold": "#2ca02c"}

def G(se, bits, B):
    return (1.0 - bits / B) * se

B_POINTS = [1e4, 1e5]
table = {"per_speed": {}, "config": {"snr_db": 10.0, "B_dl": B_POINTS}}
for v in SPEEDS:
    row = {}
    for k, f in schemes.items():
        se, se_sd, bits, nmse = f(v)
        row[k] = {"se": se, "se_std": se_sd, "bits": bits, "nmse": nmse,
                  "G": {str(int(B)): G(se, bits, B) for B in B_POINTS}}
    table["per_speed"][str(v)] = row
json.dump(table, open(os.path.join(ROOT, "goodput_table.json"), "w"), indent=2)

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                     "legend.fontsize": 6.6, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7),
                         gridspec_kw={"wspace": 0.32})

# (a) SE vs speed
ax = axes[0]
x = np.arange(len(SPEEDS)); w = 0.16
for j, k in enumerate(["perfect", "prop1", "prop3", "fsf8", "hold"]):
    m = [table["per_speed"][str(v)][k]["se"] for v in SPEEDS]
    s = [table["per_speed"][str(v)][k]["se_std"] for v in SPEEDS]
    ax.bar(x + (j - 2) * w, m, w, yerr=s, capsize=2, color=COL[k], label=LABEL[k])
ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}" for v in SPEEDS])
ax.set_ylim(20, 27.5)
ax.set_xlabel("Mobility (km/h)"); ax.set_ylabel("Achievable SE (bps/Hz)")
ax.set_title("(a) Downlink SE ($\\rho{=}10$ dB): all schemes coincide")
ax.grid(True, axis="y", alpha=0.25)
ax.legend(fontsize=5.6, loc="lower left", ncol=2)

# (b) goodput vs B_dl at 30 km/h
ax = axes[1]
row = table["per_speed"]["30.0"]
Bg = np.logspace(3.3, 6, 90)
for k in ["prop1", "prop3", "fsf8", "hold"]:
    ax.plot(Bg, G(row[k]["se"], row[k]["bits"], Bg), "-", color=COL[k],
            lw=1.4, label=LABEL[k])
ax.axhline(row["perfect"]["se"], color=COL["perfect"], ls=":", lw=1.2,
           label=LABEL["perfect"])
for B in B_POINTS:
    ax.axvline(B, color="#999999", ls="--", lw=0.8)
    ax.text(B, 19.4, "$B_{dl}{=}10^{" + f"{int(np.log10(B))}" + "}$", fontsize=6,
            rotation=90, va="bottom", ha="right", color="#666666")
ax.set_ylim(15, 26.2)
ax.set_xscale("log")
ax.set_xlabel("Downlink payload $B_{\\mathrm{dl}}$ (bits/slot, log)")
ax.set_ylabel("Effective goodput (bps/Hz)")
ax.set_title("(b) Overhead-aware goodput (30 km/h)")
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=5.6, loc="lower right")

fig.tight_layout()
out = os.path.join(FIGS, "fig_goodput.pdf")
fig.savefig(out); plt.close(fig)
print("figure:", out)
for v in SPEEDS:
    r = table["per_speed"][str(v)]
    print(f"--- {v:.0f} km/h ---")
    for k in schemes:
        print(f"  {k:8s} SE={r[k]['se']:.4f}±{r[k]['se_std']:.4f} "
              f"bits={r[k]['bits']:.1f} nmse={r[k]['nmse']:.2e} "
              f"G(1e4)={r[k]['G']['10000']:.3f} G(1e5)={r[k]['G']['100000']:.3f}")
