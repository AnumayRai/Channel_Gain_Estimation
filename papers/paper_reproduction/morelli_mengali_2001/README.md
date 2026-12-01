# Reproduction: Morelli & Mengali (2001)

M. Morelli and U. Mengali, "A comparison of pilot-aided channel estimation methods for OFDM systems,"
*IEEE Trans. Signal Processing*, 49(12), 3065–3073, 2001. https://doi.org/10.1109/78.969514
(PDF: `papers/Morelli_Mengali_2001_pilot_aided_channel_estimation_OFDM.pdf`)

**Status: done and verified (1 Dec 2026).** Figures 2, 7 and 8 reproduced.

## Why this paper

It compares the pilot-aided estimators that Part 1 of our project uses: least squares with interpolation (the paper's RRE
and LE), the maximum-likelihood estimator (MLE) and the MMSE estimator (MMSEE, i.e. LMMSE with the true covariance), with
comb pilots on one OFDM symbol. Matching its figures checks our understanding of these estimators and our exact
error formula.

## Setup (paper Sec. V-A, taken exactly)

| Item | Figs. 7–8 | Fig. 2 |
|---|---|---|
| DFT size N, used subcarriers | 2048, 2N_α + 1 = 1801 | 512, 433 (N_α = 216) |
| Channel | L = 40 taps, Rayleigh, power profile E\|A_k\|² = exp(−k/10) (eq. 44) | L = 20 |
| Pilots | N_p = 151 at i_m = −900 + 12m (eq. 46); N_p = 76 at −900 + 24m (eq. 47) | 28 at −216 + 16m (eq. 42) |
| SNR | 1/σ², with the useful signal energy normalised to 1 (Sec. V-A vii) | 10 dB |
| Estimators | MLE (eqs. 13–14), MMSEE (eqs. 19–20), RRE linear interpolation (eq. 48), LE sinc interpolation (eqs. 49–50) | MLE, MMSEE |

## Method

All four estimators are linear in the pilot data, Ĥ = W Z, so for each we compute (i) the exact error per subcarrier,
diag[(WB − G) C_h (WB − G)ᴴ + σ² W Wᴴ] (the same formula as the project's `linear_estimator_mse`, which agrees to 1e-13),
(ii) the paper's own closed forms (eqs. 30, 31, 35, 36), and (iii) a Monte Carlo simulation (2000 channels per SNR for
Figs. 7–8, 20 000 for Fig. 2; fixed seeds). The paper's values were read from the figures (page rendered at 300 dpi):
about ±5 % reading error, ±10 % where markers overlap.

## Results

| Check | Result |
|---|---|
| Paper's closed forms (30), (31), (35), (36) vs our generic formula | equal to 1e-13 |
| Monte Carlo vs exact | within 0.7 % (Figs. 7–8), 1.8 % (Fig. 2, per subcarrier) |
| **Fig. 7** (N_p = 151): ours vs paper, largest difference | MLE 0.15 dB, MMSEE 0.14 dB, RRE 0.46 dB, LE 0.24 dB |
| **Fig. 8** (N_p = 76): ours vs paper, largest difference | MLE 0.27 dB, MMSEE 0.29 dB, RRE 0.52 dB, LE 0.25 dB |
| Paper's text: "the loss of LE from MLE and MMSEE is approximately 6 dB in Fig. 7 and 3 dB in Fig. 8" | ours: 5.9 dB and 3.0 dB (at BMSE = 10⁻²) |
| Paper's text: RRE "exhibits a floor that worsens as the number of pilots decreases" | reproduced: floor ≈ 0.0019 (151 pilots) and 0.017 (76 pilots) at 30 dB |
| **Fig. 2**: per-subcarrier error | shape reproduced (edge peaks at n ≈ ±206, flat middle); MLE peak 0.126 vs paper 0.124, middle 0.0645 vs 0.064; MMSEE peak 0.082 vs 0.081 |

**Small differences.** The RRE floor in Fig. 8 is 10–12 % below the paper at high SNR (0.0174 vs ≈ 0.0195 at 30 dB),
slightly more than the reading error. The floor is pure interpolation error, which depends on details of the channel
model; a longer channel (L ≈ 44) would match it, but we did not tune anything to force agreement. All other curves agree
within the reading error.

**Finding about the paper.** Fig. 2 matches only if the power profile is used as written in Sec. IV (σ²_k = e^(−k/10),
not normalised, total power 9.09); with the normalised profile of Sec. V the MMSEE curve is clearly lower (middle 0.058).
So Fig. 2 and Figs. 7–8 use different normalisations; both are shown in `fig2_reproduced.png` (solid and dashed).

## What it means for the project

- The relative behaviour that Part 1 reports is the published one: MMSE-type estimation beats interpolation, and the
  LS/interpolation error floor grows as pilots become sparser (here: RRE floor ×9 when the pilots are halved).
- The paper's Fig. 2 shows the same **band-edge peaks** of the error that Part 1 finds in its guard-band variant: with a
  finite used band (guard bands), even the MMSE estimator is worse at the edges.
- Our exact error formula for linear estimators is confirmed on an independent, published system.

## Files and how to run

| File | Content |
|---|---|
| `reproduce_morelli.py` | the whole reproduction (about 45 s) |
| `fig7_reproduced.png`, `fig8_reproduced.png`, `fig2_reproduced.png` | our figures (exact lines, Monte Carlo markers, paper values as ×) |
| `*_side_by_side.png`, `*_paper_crop.png` | the paper's figure next to ours |
| `morelli_results.json` | setup, seeds, all curves, the digitised paper values and the comparisons |

    python reproduce_morelli.py

Needs NumPy, Matplotlib, Pillow, `pdftoppm` (Poppler, to crop the paper's figures) and the shared core
`code/Part2_Spatial_Correlation_MIMO/main_work`.
