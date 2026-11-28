# Predictive Residual Feedback on the Grassmann Manifold

Reproduction package for the manuscript *Predictive Residual Feedback on the Grassmann Manifold for Low-Rate FDD Massive MIMO CSI under Moderate User Mobility*.

The channel subspace is treated as a point on the complex Grassmann manifold. The UE and the BS keep the same subspace history and the same one-step predictor; the UE feeds back only a quantized Riemannian residual between the predicted and the measured subspace, and the BS corrects its prediction with an exponential map. When the prediction drifts beyond a guard threshold, the UE falls back to a full-subspace report.

## Reported results

All numbers below are taken directly from the committed JSON files; no recomputation is needed to inspect them.

| Quantity | Value | Source |
|---|---|---|
| Subspace NMSE | `6.6e-6` -- `2.3e-4` | `results_multiseed.json` |
| Feedback per slot | `203` -- `219` bits (design-time) | `results_multiseed.json` |
| Rate--distortion frontier wins | `90/90` (6 operating points x 5 seeds) | `results_multiseed.json` |
| Adaptive drift-guard overhead | `1.3` -- `2.0` % of slots | `guard_resync_results.json` |
| Fixed-threshold overhead | `0.00` -- `5.85` % of slots | `guard_resync_results.json` |
| Two-user ZF, residual NMSE at 20 dB | `0.012` / `0.126` / `0.511` % at 10 / 20 / 30 km/h | `multiuser_zf_results.json` |
| Two-user ZF, no-feedback hold baseline | `0.604` / `1.743` / `2.904` % at 10 / 20 / 30 km/h | `multiuser_zf_results.json` |

The default predictor is **tangent-space persistence**: in the five-seed predictor audit it beat both an AR(4) filter and a PatchTST Transformer at every tested velocity and needs no training. `model.py` keeps the Manifold-PatchTST implementation as a reference forecaster, but it is not required to reproduce the headline results.

## Repository layout

```
channel.py              time-varying MIMO channel generator (GSCM-style, ULA, Doppler)
grassmann.py            complex Grassmann Log/Exp maps, chordal distance, quantization
model.py                Manifold-PatchTST reference predictor and flat/tangent converters
baselines.py            hold, manifold Kalman and Euclidean-LSTM baselines
metrics.py              NMSE, chordal distance, achievable rate, feedback bits
main.py                 experiment driver; --multiseed runs the 5-seed sweep
improve_analysis.py     predictor audit (persistence vs AR(4) vs PatchTST)
mobility_ext.py         extended mobility sweep
goodput_eval.py         achievable-goodput evaluation
guard_resync_eval.py    drift guard and rank-limited re-synchronization
multiuser_zf_eval.py    two-user zero-forcing sensitivity study
residual_stats.py       residual structure statistics
sensitivity_analysis.py rate/bit sensitivity analysis
_paper_figs.py          regenerate Fig. 1, Fig. 3 and Fig. 4
fig_goodput_refresh.py  regenerate the goodput table and figure
test_*.py               Log/Exp and feedback-closure checks
paper/main.tex          manuscript source (elsarticle, Physical Communication)
paper/main.pdf          compiled manuscript
paper/figs/             camera-ready figures
paper/cover_letter.*    companion submission letter
*.json                  all committed numerical results
```

Large simulation caches (`*.npz`) are intentionally excluded; they reach several hundred MB. The committed JSON files and compiled figures preserve every reported number, and the scripts regenerate caches on a full run.

## Installation

```bash
python -m pip install -r requirements.txt
```

Tested with Python 3.10+ (numpy 2.x, matplotlib 3.x, PyTorch 2.x). CPU is sufficient for the committed sweeps.

## Quick start

```bash
python test_grassmann.py          # manifold map checks
python test_manopt.py             # Manopt-form consistency checks
python main.py                    # single run -> results.json
python main.py --multiseed        # 5-seed sweep -> results_multiseed.json
python improve_analysis.py        # predictor audit -> results_v2.json
```

Figure and table regeneration:

```bash
python _paper_figs.py
python goodput_eval.py
python guard_resync_eval.py
python multiuser_zf_eval.py
python residual_stats.py
python sensitivity_analysis.py
python mobility_ext.py
python fig_goodput_refresh.py
```

If a statistic must be recomputed from scratch, delete its cached `.npz` file first; the scripts otherwise reuse it.

Manuscript compilation (requires a TeX distribution with `elsarticle.cls`):

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```

## Scope and limitations

The reported rates are ideal FDD upper bounds: the UE is assumed to know its subspace exactly and feedback is assumed to have zero delay. The headline conclusions hold for 10--40 km/h; 50 km/h is reported as a boundary case where the drift guard, not the manifold mapping, is the limiting factor. The rank-limited reports are idealized upper bounds, and the multi-user study covers two users only. These constraints are stated explicitly in the manuscript and should be kept in mind when interpreting the numbers.
