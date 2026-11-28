"""
Two-user ZF sum-rate experiment -- the "Hold shield".

Motivation (paper Sec. V-I honest negative result): in the single-user,
rho=10 dB, N_t=32 regime the achievable rate is saturated (second order in the
principal angles), so zero-feedback Hold tracks well and wins on overhead-aware
goodput at the tight payload. A reviewer can therefore ask "why feedback at
all?". The answer is multi-user: ZF precoding is FIRST-ORDER sensitive to CSI
error on BOTH users' subspaces. A drifted Hold subspace (V[t-1]) fails to
maintain the inter-user null, leaking interference that no single-user
beamforming can recover. This script quantifies that.

Setup (identical geometry / predictor to the single-user pipeline):
  - K = 2 users, independent 3GPP-like GSCM channels.
  - Perfect CSI      : V_k[t] known exactly at the BS.
  - Proposed         : bilateral persistence + Lloyd-Max b=1 residual + entropy
                       coding + full-subspace resync (per user), the SAME link
                       reported throughout the paper.
  - Hold (no FB)     : V_k[t] = V_k[t-1] at the BS, zero feedback.
  - FSF 6 b/entry    : full subspace quantized at 6 b/entry every slot (per user).
  - ZF precoder W_k = orthonormalize( (I - span(V_int)) V_k_hat ),
                       V_int = other users' CSI subspaces.
  - Sum-rate treats residual inter-user interference as Gaussian noise:
        R_k = log2 det( I + (rho/r) (H_k W_k)^H
                        (I + (rho/r) sum_{j!=k} H_k W_j W_j^H H_k^H)^{-1}
                        (H_k W_k) ).
  - A control: the single-user SE for each scheme (achievable_rate) is also
    reported, to show Hold ~= Proposed ~= Perfect there -- the MU gap is genuine.

Outputs: multiuser_zf_results.json, paper/figs/fig_multiuser_zf.pdf
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from goodput_eval import (
    generate_data, predict_persistence, design_lloyd_max, lloyd_quantize,
    grassmann_log, grassmann_exp, quantize_full_subspace,
    full_feedback_bit_count, entropy_bits_per_symbol,
)
from metrics import achievable_rate

ROOT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)

# --- mirror single-user CONFIG --------------------------------------------
N_T, N_R, R = 32, 4, 4
N_RAYS = 8
CARRIER_GHZ = 3.5
SAMPLE_INTERVAL_S = 1e-3
N_SLOTS_TRAIN = 4000
N_SLOTS_TEST = 1000
SEQ_LEN = 20
DRIFT_THRESHOLD = 0.15
N_BITS_RESYNC = 6
N_BITS_TANGENT = 1
SEEDS = [42, 123, 2024, 7, 99]
SPEEDS = [10.0, 20.0, 30.0]
SNR_DB = [10.0, 20.0]
K = 2  # two users
SCHEMES = ["perfect", "proposed", "fsf", "hold"]


# ---------------------------------------------------------------------------
# ZF precoder + sum-rate (interference treated as Gaussian noise)
# ---------------------------------------------------------------------------
def zf_precoders(V_hat_list):
    """Block-diagonal ZF: W_k in null(other users' CSI) projected from V_k_hat."""
    kk = len(V_hat_list)
    W = []
    for k in range(kk):
        V_int = np.hstack([V_hat_list[j] for j in range(kk) if j != k])
        Q_int, _ = np.linalg.qr(V_int)
        P_compl = np.eye(N_T) - Q_int @ Q_int.conj().T
        Vk_proj = P_compl @ V_hat_list[k]
        Qk, _ = np.linalg.qr(Vk_proj)
        W.append(Qk[:, :R])
    return W


def zf_sum_rate(H_list, W_list, snr_lin):
    kk = len(H_list)
    total = 0.0
    for k in range(kk):
        Heff_k = H_list[k] @ W_list[k]              # (N_r, r)
        Qk = np.eye(N_R, dtype=np.complex128)
        for j in range(kk):
            if j == k:
                continue
            Qk = Qk + (snr_lin / R) * (
                H_list[k] @ W_list[j] @ W_list[j].conj().T @ H_list[k].conj().T)
        M = (snr_lin / R) * Heff_k.conj().T @ np.linalg.solve(Qk, Heff_k)
        Rk = np.log2(np.linalg.det(np.eye(R, dtype=np.complex128) + M))
        total += float(np.real(Rk))
    return total


def interference_inr(H_list, W_list, snr_lin):
    """Per-user interference-to-noise ratio leaked by the other users."""
    kk = len(H_list)
    inr = np.zeros(kk)
    for k in range(kk):
        p = 0.0
        for j in range(kk):
            if j == k:
                continue
            p += np.linalg.norm(H_list[k] @ W_list[j], ord="fro") ** 2
        inr[k] = (snr_lin / R) * p
    return inr


# ---------------------------------------------------------------------------
# Per-user proposed reconstruction (identical to goodput_eval pipeline)
# ---------------------------------------------------------------------------
def proposed_user_recon(V_train, V_test, preds):
    v_abs = np.concatenate([V_train.real.flatten(), V_train.imag.flatten()])
    v_scale = float(np.max(np.abs(v_abs)))
    resid_pool = []
    for i in range(len(preds["V_true"])):
        if not preds["resync"][i]:
            tau = grassmann_log(preds["V_pred"][i], preds["V_true"][i])
            resid_pool.append(np.concatenate([tau.real.flatten(),
                                             tau.imag.flatten()]))
    resid_calib = (np.concatenate(resid_pool) if resid_pool
                   else np.array([0.0]))
    residual_scale = float(np.percentile(np.abs(resid_calib), 99))
    levels, boundaries = design_lloyd_max(resid_calib, N_BITS_TANGENT)
    Vhat, idx_r_all, idx_i_all = [], [], []
    for i in range(len(preds["V_true"])):
        V_pred, V_true = preds["V_pred"][i], preds["V_true"][i]
        if preds["resync"][i]:
            Vhat.append(quantize_full_subspace(V_true, N_BITS_RESYNC, v_scale))
        else:
            tau = grassmann_log(V_pred, V_true)
            qr, ir = lloyd_quantize(tau.real.flatten(), levels, boundaries)
            qi, ii = lloyd_quantize(tau.imag.flatten(), levels, boundaries)
            idx_r_all.append(ir)
            idx_i_all.append(ii)
            tau_q = (qr + 1j * qi).reshape(N_T, R)
            Vhat.append(grassmann_exp(V_pred, tau_q))
    L = 2 ** N_BITS_TANGENT
    if idx_r_all:
        Hr = entropy_bits_per_symbol(np.concatenate(idx_r_all), L)
        Hi = entropy_bits_per_symbol(np.concatenate(idx_i_all), L)
        b_ent = N_T * R * (Hr + Hi)
    else:
        b_ent = 0.0
    return Vhat, v_scale, residual_scale, b_ent


def generate_2user(seed, vel, cache):
    """Two independent users (distinct seeds -> independent ray realizations)."""
    def _load(tag):
        base = f"s{seed}_v{vel}_{tag}"
        if base + "_Vtrain" in cache:
            return (cache[base + "_Vtrain"], cache[base + "_Vtest"],
                    cache[base + "_Htest"])
        return None
    d1 = _load("u1")
    d2 = _load("u2")
    if d1 is None:
        d1 = generate_data(seed, vel)
    if d2 is None:
        d2 = generate_data(seed + 7777, vel)
    return d1, d2


def evaluate_pair(V1tr, V1te, H1te, V2tr, V2te, H2te, snr_lin):
    """Per-slot ZF sum-rate + SU control for all schemes at one (seed, vel, snr).

    Predictions / proposed reconstruction are SNR-independent and passed in.
    """
    p1 = predict_persistence(V1te)
    p2 = predict_persistence(V2te)
    Vhat1, vs1, rs1, be1 = proposed_user_recon(V1tr, V1te, p1)
    Vhat2, vs2, rs2, be2 = proposed_user_recon(V2tr, V2te, p2)
    off = SEQ_LEN + 1
    n_slots = len(p1["V_true"])

    sr = {s: [] for s in SCHEMES}
    su = {s: [] for s in SCHEMES}
    inr_h, inr_p = [], []
    for k in range(n_slots):
        it = off + k
        H_list = [H1te[it], H2te[it]]
        V1t, V2t = V1te[it], V2te[it]
        V1h, V2h = V1te[it - 1], V2te[it - 1]
        V1f = quantize_full_subspace(V1t, 6, vs1)
        V2f = quantize_full_subspace(V2t, 6, vs2)

        csi = {
            "perfect": [V1t, V2t],
            "proposed": [Vhat1[k], Vhat2[k]],
            "hold": [V1h, V2h],
            "fsf": [V1f, V2f],
        }
        for s in SCHEMES:
            W = zf_precoders(csi[s])
            sr[s].append(zf_sum_rate(H_list, W, snr_lin))
            su[s].append(0.5 * (achievable_rate(H1te[it], csi[s][0], snr_lin)
                                + achievable_rate(H2te[it], csi[s][1], snr_lin)))
        W_h = zf_precoders(csi["hold"])
        W_p = zf_precoders(csi["proposed"])
        inr_h.append(float(np.mean(interference_inr(H_list, W_h, snr_lin))))
        inr_p.append(float(np.mean(interference_inr(H_list, W_p, snr_lin))))

    out = {}
    for s in SCHEMES:
        out[s] = {"zf_sumrate": float(np.mean(sr[s])),
                  "su_se": float(np.mean(su[s]))}
    out["inr_hold"] = float(np.mean(inr_h))
    out["inr_proposed"] = float(np.mean(inr_p))
    out["entropy_bits"] = (be1 + be2) / 2.0
    return out


def main():
    t0 = time.time()
    cache_path = os.path.join(ROOT, "_multiuser_cache.npz")
    cache = {}
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        for k in z.files:
            cache[k] = z[k]

    results = {"config": {
        "N_t": N_T, "N_r": N_R, "r": R, "K": K, "snr_db": SNR_DB,
        "speeds": SPEEDS, "seeds": SEEDS, "predictor": "persistence",
        "n_bits_tangent": N_BITS_TANGENT, "n_bits_resync": N_BITS_RESYNC,
        "delta": DRIFT_THRESHOLD,
        "note": "two independent GSCM users; ZF precoding; residual IUI as noise",
    }, "per_snr": {}}

    def agg(vals):
        a = np.array(vals, dtype=float)
        return {"mean": float(a.mean()),
                "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
                "n": int(a.size)}

    # Collect per-seed ZF-SR / SU-SE / INR keyed by (snr, vel).
    raw = {str(s): {str(v): [] for v in SPEEDS} for s in SNR_DB}
    for vel in SPEEDS:
        for seed in SEEDS:
            d1, d2 = generate_2user(seed, vel, cache)
            (V1tr, V1te, H1te), (V2tr, V2te, H2te) = d1, d2
            for suf, d in [("u1", d1), ("u2", d2)]:
                base = f"s{seed}_v{vel}_{suf}"
                if base + "_Vtrain" not in cache:
                    cache[base + "_Vtrain"] = d[0]
                    cache[base + "_Vtest"] = d[1]
                    cache[base + "_Htest"] = d[2]
            for snr_db in SNR_DB:
                snr_lin = 10 ** (snr_db / 10.0)
                e = evaluate_pair(V1tr, V1te, H1te, V2tr, V2te, H2te, snr_lin)
                raw[str(snr_db)][str(vel)].append(e)
                print(f"  v{vel:.0f} s{seed} snr{snr_db:.0f}: "
                      f"SR prop={e['proposed']['zf_sumrate']:.3f} "
                      f"hold={e['hold']['zf_sumrate']:.3f} "
                      f"fsf={e['fsf']['zf_sumrate']:.3f} "
                      f"inr_h={e['inr_hold']:.2e} inr_p={e['inr_proposed']:.2e}")

    for snr_db in SNR_DB:
        per_speed = {}
        for vel in SPEEDS:
            seeds = raw[str(snr_db)][str(vel)]
            perfect = [x["perfect"]["zf_sumrate"] for x in seeds]
            row = {"schemes": {}}
            for s in SCHEMES:
                loss_seed = [100.0 * (p - x[s]["zf_sumrate"]) / p
                             for p, x in zip(perfect, seeds)]
                row["schemes"][s] = {
                    "zf_sumrate": agg([x[s]["zf_sumrate"] for x in seeds]),
                    "su_se_control": agg([x[s]["su_se"] for x in seeds]),
                    "loss_pct": agg(loss_seed),
                }
            row["inr_hold"] = agg([x["inr_hold"] for x in seeds])
            row["inr_proposed"] = agg([x["inr_proposed"] for x in seeds])
            row["entropy_bits"] = agg([x["entropy_bits"] for x in seeds])
            per_speed[str(vel)] = row
            print(f"\n=== SNR {snr_db:.0f} dB, {vel:.0f} km/h (5-seed) ===")
            for s in SCHEMES:
                e = row["schemes"][s]
                print(f"  {s:<9} ZF-SR={e['zf_sumrate']['mean']:.3f} "
                      f"loss={e['loss_pct']['mean']:.3f}% "
                      f"SU-SE={e['su_se_control']['mean']:.4f}")
            print(f"  INR hold={row['inr_hold']['mean']:.3e} "
                  f"prop={row['inr_proposed']['mean']:.3e}")
        results["per_snr"][str(snr_db)] = {"per_speed": per_speed}

    if cache:
        np.savez(cache_path, **cache)
    with open(os.path.join(ROOT, "multiuser_zf_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\njson written: multiuser_zf_results.json")
    make_figure(results)
    print(f"[done] {time.time() - t0:.1f}s")


def make_figure(results):
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "serif",
    })
    COL = {"perfect": "#555555", "proposed": "#c1272d",
           "fsf": "#1f77b4", "hold": "#2ca02c"}
    LABEL = {"perfect": "Perfect CSI", "proposed": "Proposed (LM $b{=}1$)",
             "fsf": "FSF (6 b/entry)",
             "hold": r"Hold ($\hat{V}[t]{=}V[t{-}1]$)"}
    x = np.arange(len(SPEEDS))
    ps = results["per_snr"]["20.0"]["per_speed"]

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.05),
                             gridspec_kw={"hspace": 0.45})

    # (a) sum-rate loss vs perfect at rho = 20 dB
    ax = axes[0]
    for s, mk in [("proposed", "o"), ("hold", "s"), ("fsf", "^")]:
        m = [ps[str(v)]["schemes"][s]["loss_pct"]["mean"] for v in SPEEDS]
        sd = [ps[str(v)]["schemes"][s]["loss_pct"]["std"] for v in SPEEDS]
        ax.errorbar(x, m, yerr=sd, marker=mk, ms=3.2, lw=1.0, capsize=2,
                    color=COL[s], label=LABEL[s])
    ax.axhline(0.0, color=COL["perfect"], ls=":", lw=1.0, label=LABEL["perfect"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}" for v in SPEEDS])
    ax.set_ylabel("Sum-rate loss\nvs perfect (%)", fontsize=7)
    ax.set_title(r"(a) ZF sum-rate, $\rho{=}20$ dB", fontsize=7.5, pad=2)
    ax.set_ylim(-0.4, 3.9)
    ax.tick_params(labelsize=6.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=5.9, loc="upper left")

    # (b) leaked inter-user interference (INR), log scale
    ax = axes[1]
    for s, mk in [("hold", "s"), ("proposed", "o")]:
        inr = [ps[str(v)][f"inr_{s}"]["mean"] for v in SPEEDS]
        ax.plot(x, inr, marker=mk, ms=3.2, lw=1.0, color=COL[s], label=LABEL[s])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}" for v in SPEEDS], fontsize=6.5)
    ax.set_xlabel("Mobility (km/h)", fontsize=7)
    ax.set_ylabel("Leaked IUI (INR)", fontsize=7)
    ax.set_title(r"(b) Inter-user interference, $\rho{=}20$ dB", fontsize=7.5, pad=2)
    ax.tick_params(labelsize=6.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=5.9, loc="lower right")

    fig.tight_layout()
    out_pdf = os.path.join(FIGS, "fig_multiuser_zf.pdf")
    fig.savefig(out_pdf)
    plt.close(fig)
    print("figure written:", out_pdf)


if __name__ == "__main__":
    if "--fig-only" in sys.argv:
        with open(os.path.join(ROOT, "multiuser_zf_results.json")) as f:
            make_figure(json.load(f))
    else:
        main()
