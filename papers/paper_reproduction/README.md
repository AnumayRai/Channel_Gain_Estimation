# Paper reproductions

Published figures re-created with the project's shared code (`code/Part2_Spatial_Correlation_MIMO/main_work`). If our curves match the
papers', that is independent evidence that the project code is correct. This is validation work, separate from the three
members' parts. The papers themselves are the PDFs in the folder above (`papers/`).

| Folder | Paper | Status | Graphs |
|---|---|---|---|
| `savaux_fig12/` | Savaux & Louët (2017), "LMMSE channel estimation in OFDM context: a review", Fig. 12 | **Done, verified**: our code matches the paper's equations (27) and (29) exactly; the published curve is explained by a stretched SNR axis (α = 1.087, all 14 points within 4.1 %) | `fig12_reproduced.png`, `fig12_side_by_side.png` |
| `werner_fig3/` | Werner & Jansson (2009), "Estimating MIMO channel covariances from training data under the Kronecker model", Figs. 2–3 | **Done, verified**: all six estimators and the Cramér–Rao bound reproduced within reading error; the paper's estimator 6 lies on the bound | `fig3_reproduced.png`, `fig2_reproduced.png`, `*_side_by_side.png` |
| `morelli_mengali_2001/` | Morelli & Mengali (2001), "A comparison of pilot-aided channel estimation methods for OFDM systems", Figs. 2, 7, 8 | **Done, verified**: all four estimators (MLE, MMSEE, linear and sinc interpolation) within 0.15–0.5 dB of the published curves; the paper's own formulas equal ours to 1e-13; its stated 6 dB / 3 dB losses reproduced | `fig7_reproduced.png`, `fig8_reproduced.png`, `fig2_reproduced.png`, `*_side_by_side.png` |
| `mei_2021/` | Mei et al. (2021), "LMMSE channel estimation for OFDM systems with channel correlation function selection", Figs. 4, 9, 13 | **Done**: Fig. 4 and Fig. 9 (main result: LS, robust and exact-CCF LMMSE, CCF selection) within 0.05–0.2 dB; Fig. 13 partly (two of four curves; the others depend on a timing-error detail the paper does not give, documented) | `fig9_reproduced.png`, `fig4_reproduced.png`, `fig13_reproduced.png`, `*_side_by_side.png` |

What was done, the theory, and every check: `LOG.md`.

## What to install

- Python 3 (tested with 3.14.6 on Windows 11)
- `pip install -r requirements.txt` (NumPy, SciPy, Matplotlib, Pillow)
- `pdftoppm` (Poppler) for the Morelli & Mengali and Mei scripts, which crop the paper's figures from the PDF
- the shared core `code/Part2_Spatial_Correlation_MIMO/main_work` must be present (the scripts import it)

## How to run

    cd savaux_fig12 && python reproduce_fig12.py        # about 30 s
    cd werner_fig3 && python reproduce_werner.py        # about 7 min
    cd morelli_mengali_2001 && python reproduce_morelli.py   # about 45 s
    cd mei_2021 && python reproduce_mei.py                   # about 2.5 min

or `commands\run_paper_reproductions.bat` from the project root.
