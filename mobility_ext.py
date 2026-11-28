"""Extended-mobility closure experiment (reviewer item B7).

Completes the sensitivity study by reporting, at 40 and 50 km/h, the quantities
that the guard firing rate alone does not pin down: the proposed scheme's NMSE,
its average feedback bits/slot, and the resync (guard) rate. Same pipeline and
5 seeds as the headline results.
"""
import json
import os
import numpy as np
import main as M

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "mobility_ext_results.json")
SPEEDS = [40.0, 50.0]

def agg(vals):
    a = np.array(vals, dtype=float)
    return {"mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if a.size > 1 else 0.0, "n": int(a.size)}

def main():
    per_seed = {str(v): [] for v in SPEEDS}
    for seed in M.MULTI_SEEDS:
        cfg = dict(M.CONFIG)
        cfg["seed"] = seed
        M.set_seed(seed)
        for vel in SPEEDS:
            r = M.run_velocity(vel, cfg)
            lm1 = r["proposed_lloydmax"][0]
            per_seed[str(vel)].append({
                "seed": seed,
                "nmse": float(lm1["nmse"]),
                "bits": float(lm1["avg_feedback_bits"]),
                "bits_fixed": float(lm1["avg_feedback_bits_fixed"]),
                "chordal": float(lm1["avg_chordal_distance"]),
                "resync_rate": float(r["scales"]["resync_rate"]),
                "se": float(lm1["avg_spectral_efficiency_bps_hz"]),
                "hold_nmse": float(r["hold"]["nmse"]),
                "kalman_nmse": float(r["kalman"]["nmse"]),
                "fsf6_nmse": float(r["full_feedback"][4]["nmse"]),
                "fsf8_nmse": float(r["full_feedback"][-1]["nmse"]),
                "wins": int(r["n_proposed_wins"]),
            })
            print(f"  seed {seed} {vel:.0f} km/h: NMSE={lm1['nmse']:.3e} "
                  f"bits={lm1['avg_feedback_bits']:.1f} "
                  f"resync={r['scales']['resync_rate']*100:.2f}%")
    out = {"speeds": SPEEDS, "seeds": M.MULTI_SEEDS, "raw_per_seed": per_seed,
           "aggregate": {}}
    for vel in SPEEDS:
        rows = per_seed[str(vel)]
        out["aggregate"][str(vel)] = {
            k: agg([r[k] for r in rows])
            for k in ["nmse", "bits", "bits_fixed", "chordal", "resync_rate",
                      "se", "hold_nmse", "kalman_nmse", "fsf6_nmse", "fsf8_nmse",
                      "wins"]}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== EXTENDED MOBILITY (5-seed mean +/- std) ===")
    for vel in SPEEDS:
        a = out["aggregate"][str(vel)]
        print(f"{vel:.0f} km/h: NMSE {a['nmse']['mean']:.2e}+/-{a['nmse']['std']:.1e} | "
              f"bits {a['bits']['mean']:.1f}+/-{a['bits']['std']:.1f} | "
              f"resync {a['resync_rate']['mean']*100:.2f}% | "
              f"SE {a['se']['mean']:.4f} | chordal {a['chordal']['mean']:.4f}")
    print("saved:", OUT)

if __name__ == "__main__":
    main()
