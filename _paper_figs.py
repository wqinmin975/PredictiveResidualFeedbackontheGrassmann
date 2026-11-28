"""Generate publication figures for the Grassmann predictive CSI feedback paper.

Reads results_multiseed.json (5-seed x 3-velocity) and results_v2.json
(predictor audit), writes vector PDFs into paper/figs/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.family": "serif",
})

ms = json.load(open(os.path.join(ROOT, "results_multiseed.json"), encoding="utf-8"))
v2 = json.load(open(os.path.join(ROOT, "results_v2.json"), encoding="utf-8"))
VELS = [10.0, 20.0, 30.0]
COLORS = {"prop": "#c1272d", "fb": "#1f77b4", "hold": "#7f7f7f", "kal": "#2ca02c"}


def _m(entry):
    return entry["mean"], entry["std"]


# --------------------------------------------------------------- Fig 1: R-D
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2), sharey=False)for ax, vel in zip(axes, VELS):
    a = ms["aggregate"][str(vel)]
    # Full-feedback baseline curve (bits, NMSE mean, std)
    fb_bits = [e["avg_feedback_bits"]["mean"] for e in a["full_feedback"]]
    fb_nmse = np.array([e["nmse"]["mean"] for e in a["full_feedback"]])
    fb_std = np.array([e["nmse"]["std"] for e in a["full_feedback"]])
    ax.errorbar(fb_bits, fb_nmse, yerr=fb_std, marker="s", ms=4, lw=1.2,
                color=COLORS["fb"], label="Full-subspace feedback", capsize=2)
    # Proposed LM+entropy points
    lm_bits = np.array([e["avg_feedback_bits"]["mean"] for e in a["proposed_lloydmax"]])
    lm_std_b = np.array([e["avg_feedback_bits"]["std"] for e in a["proposed_lloydmax"]])
    lm_nmse = np.array([e["nmse"]["mean"] for e in a["proposed_lloydmax"]])
    lm_std_n = np.array([e["nmse"]["std"] for e in a["proposed_lloydmax"]])
    ax.errorbar(lm_bits, lm_nmse, xerr=lm_std_b, yerr=lm_std_n, marker="o",
                ms=5, lw=1.2, color=COLORS["prop"],
                label="Proposed LM + entropy", capsize=2)
    # Uniform residual points (fixed nominal bits)
    u_bits = [e["avg_feedback_bits"]["mean"] for e in a["proposed_uniform"]]
    u_nmse = np.array([e["nmse"]["mean"] for e in a["proposed_uniform"]])
    ax.plot(u_bits, u_nmse, marker="^", ms=4, lw=0.9, ls="--", mfc="none",
            color=COLORS["prop"], alpha=0.75, label="Proposed uniform")
    ax.set_yscale("log")
    ax.set_xlabel("Feedback bits per slot")
    ax.set_title(f"{vel:.0f} km/h")
    ax.grid(True, which="both", alpha=0.25)
axes[0].set_ylabel("Subspace NMSE")
axes[2].legend(loc="lower left", framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_rate_distortion.pdf"))
plt.close(fig)

# --------------------------------------------------------------- Fig 2: mobility
fig, ax = plt.subplots(figsize=(3.45, 2.15))
series = {
    "Hold (no feedback)": ([a["hold"]["nmse"] for a in
                            (ms["aggregate"][str(v)] for v in VELS)], COLORS["hold"], "v"),
    "Manifold Kalman (no feedback)": ([a["kalman"]["nmse"] for a in
                                       (ms["aggregate"][str(v)] for v in VELS)],
                                      COLORS["kal"], "D"),
    "Proposed LM, 1 b/entry": ([a["proposed_lloydmax"][0]["nmse"] for a in
                                (ms["aggregate"][str(v)] for v in VELS)],
                               COLORS["prop"], "o"),
    "Full feedback, 8 b/entry": ([a["full_feedback"][-1]["nmse"] for a in
                                  (ms["aggregate"][str(v)] for v in VELS)],
                                 COLORS["fb"], "s"),
}
for name, (entries, color, marker) in series.items():
    m = np.array([e["mean"] for e in entries])
    s = np.array([e["std"] for e in entries])
    ax.errorbar(VELS, m, yerr=s, marker=marker, ms=4.5, lw=1.3, color=color,
                label=name, capsize=2.5)
ax.set_yscale("log")
ax.set_xlabel("UE speed (km/h)")
ax.set_ylabel("Subspace NMSE")
ax.set_xticks(VELS)
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=6.6, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_mobility.pdf"))
plt.close(fig)

# --------------------------------------------------------------- Fig 3: audit
preds = ["persistence", "ar4", "const_velocity", "patchtst"]
labels = ["Persistence", "AR(4)", "Const-velocity", "PatchTST"]
means, stds = [], []
for vel in VELS:
    audits = [it["predictor_audit"] for it in v2["raw"][str(vel)]]
    for store in (means, stds):
        store.append([])
    for p in preds:
        vals = [a[p]["chordal_median"] for a in audits]
        means[-1].append(np.mean(vals))
        stds[-1].append(np.std(vals, ddof=1))
means = np.array(means)   # (n_vel, n_pred)
stds = np.array(stds)

fig, ax = plt.subplots(figsize=(3.45, 2.55))
x = np.arange(len(preds))
w = 0.26
for i, (vel, c) in enumerate(zip(VELS, ["#9ecae1", "#4292c6", "#08519c"])):
    ax.bar(x + (i - 1) * w, means[i], w, yerr=stds[i], capsize=2,
           label=f"{vel:.0f} km/h", color=c, edgecolor="black", lw=0.4)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7.5)
ax.set_ylabel("One-step prediction error\n(median chordal distance)")
ax.set_yscale("log")
ax.grid(True, axis="y", which="both", alpha=0.25)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_predictor_audit.pdf"))
plt.close(fig)

# --------------------------------------------------------------- numbers dump
print("== Numbers for the manuscript ==")
for vel in VELS:
    a = ms["aggregate"][str(vel)]
    lm1 = a["proposed_lloydmax"][0]
    fb8 = a["full_feedback"][-1]
    print(f"@{vel:.0f} km/h: LM1b NMSE {_m(lm1['nmse'])} bits {_m(lm1['avg_feedback_bits'])} | "
          f"FB8b NMSE {_m(fb8['nmse'])} | wins/seed {a['wins_per_seed']} | "
          f"resync {_m(a['resync_rate'])} | resid_ratio n/a")
print("audit means (chordal_median):")
for i, vel in enumerate(VELS):
    print(f"  {vel:.0f}:", {l: f"{means[i][j]:.4f}" for j, l in enumerate(labels)})
print("figs written:", os.listdir(FIGS))
