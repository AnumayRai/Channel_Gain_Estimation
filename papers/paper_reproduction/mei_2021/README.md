# Reproduction: Mei et al. (2021)

K. Mei, J. Liu, X. Liu, J. Xiong, X. Zhang, J. Wei, "LMMSE channel estimation for OFDM systems with channel
correlation function selection," *IET Communications*, 15(17), 2159–2175, 2021. https://doi.org/10.1049/cmu2.12250
(open access; PDF: `papers/Mei_2021_LMMSE_correlation_function_selection.pdf`)

**Status: done (1 Dec 2026).** Fig. 4 and Fig. 9 (the main result) reproduced; Fig. 13 partly reproduced, with the
reason documented below.

## Why this paper

LMMSE needs the channel correlation function (CCF), which a receiver does not know. Mei et al. let the receiver
**select** the best CCF from a set of candidates using the received pilots. This is the frequency-domain version of our
project's question (learn or choose the covariance instead of assuming it), and it supports two points of Part 3:
the "robust LMMSE" baseline (uniform power-delay profile) and the cost of a mismatched covariance.

## Setup (paper Sec. 6, Tables 1–2)

512-point FFT, 408 used subcarriers, CP 128 samples, sample time 0.1 µs; one block-pilot OFDM symbol (every used
subcarrier is a pilot); channels: ITU-R Office B, Pedestrian A, Pedestrian B (Table 2), one chosen at random per
realization; 100 channel realizations × 100 noise draws per SNR; noise variance known. The selection rule is the
paper's simplified parameter comparison (eq. 23: interpolate one half of the subcarriers from the other half with each
candidate CCF, keep the candidate with the smallest error), then LMMSE with the chosen CCF.

## Method

Every fixed estimator (LS, LMMSE with any assumed CCF) is linear, so its exact MSE is computed with the project's
`linear_estimator_mse` and overlaid on the Monte Carlo points; they agree within 0.1–2.5 %. The selection method chooses
its filter from the data, so it is Monte Carlo only. Paper values were read from the figures (300 dpi): about ±5 %.

## Results

| Figure | What it shows | Result |
|---|---|---|
| **Fig. 4** | "fuzzy bound" (resolution of the selection) vs sequence length, eq. (20) | ✅ reproduced: B(165) = 0.0999 vs the paper's labelled 0.099; all 8 digitised points on our curve |
| **Fig. 9** | MSE vs SNR: LS, robust LMMSE, selection with an incomplete / complete candidate set, LMMSE with the exact CCF | ✅ reproduced: LS, robust and exact-CCF LMMSE within 0.05–0.2 dB; complete set within 0.1 dB; incomplete set within 0.15 dB from 2 dB SNR up (+0.9 dB at 0 dB) |
| **Fig. 13** | timing error present: robust LMMSE with τ_max = CP, CP/4, CP/16, and selection among them | 🟡 partly: the CP curve within 0.12 dB and the selection method within 0.4 dB up to 18 dB; the CP/4 and CP/16 curves differ (up to 4.3 and 1.5 dB) |

**Two details that had to be worked out.**

1. **Robust CCF (eq. 8).** The paper calls it "the FFT of a uniform PDP", i.e. a *discrete* uniform profile with one tap
   per sample. That form matches Fig. 9 within 0.12 dB; a continuous uniform profile would be 1.5–2.1 dB worse
   (recorded in `mei_results.json`). Nothing was fitted: the form follows the paper's wording.
2. **SNR.** The paper's LS curve starts at 0.807 at 0 dB = 408/512, so the SNR is defined over all 512 FFT bins while 408
   carry data. With that definition LS matches within 0.05 dB at every SNR.

**Why Fig. 13 is only partly reproduced.** The paper states the timing-error range [−10, 0] samples for scenario II but
not for the scenario of Fig. 13. We scanned the range {0..k} for k = 0…10 (exact MSEs, in `mei_results.json`): the
CP and CP/4 curves match only for k ≤ 8, the CP/16 curve only for k = 9. No single range reproduces all three, so the
published curves depend on a detail the paper does not give (the CP/16 model covers only 8 samples while the channels
reach 37, so that curve sits on a mismatch floor that is very sensitive to it). We keep the stated range [−10, 0] and
report the difference instead of fitting it.

**Finding about the paper.** Below eq. (17) the chi-square variable has κ = 2K degrees of freedom, but the published
Fig. 4 is reproduced only with κ = K (κ = 2K gives 0.0716 instead of 0.099 at K = 165). Both curves are drawn.

## What it means for the project

- Choosing the covariance from the data works: with the right candidates the selection method is within 0.1 dB of
  LMMSE with the exact CCF (Fig. 9), which supports the idea behind Part 3 (learn the covariance instead of assuming it).
- The robust LMMSE (uniform profile over the CP) is clearly worse than an exact CCF (here ≈ 13 dB at 20 dB SNR); Part 3
  uses the same robust design as its "nothing learned" baseline.
- A wrong or too-narrow assumed delay range causes an error floor (Fig. 13, τ_max = CP/16), the same effect as the
  covariance mismatch studied in Part 3.

## Files and how to run

| File | Content |
|---|---|
| `reproduce_mei.py` | the whole reproduction (about 2.5 min) |
| `fig4_reproduced.png`, `fig9_reproduced.png`, `fig13_reproduced.png` | our figures (exact lines, Monte Carlo markers, paper values as ×) |
| `*_side_by_side.png`, `*_paper_crop.png` | the paper's figure next to ours |
| `mei_results.json` | setup, seeds, all curves, digitised paper values, comparisons, the timing-error scan |

    python reproduce_mei.py

Needs NumPy, SciPy, Matplotlib, Pillow, `pdftoppm` (Poppler) and the shared core
`code/Part2_Spatial_Correlation_MIMO/main_work`.
