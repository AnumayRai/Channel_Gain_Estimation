# Part 2: Spatial correlation and the MIMO channel model (MIMO-OFDM)

Part of the group project "MIMO-OFDM channel gain estimation with learned frequency–spatial covariance"
(IIIT Hyderabad). This folder also holds the **shared core** of code that all three members use: everything is in
`main_work/` (shared core + Member 2's MIMO experiments, tests, results, work log). The paper reproductions that
validate this code are in `papers/paper_reproduction/`.

## What was done

Everything the proposal (Sec. 9) assigns to Member 2, plus proposal Experiments 5 and 6:

| Task | Result |
|---|---|
| **MIMO channel generator** (2×2, also 4×4, 8×8): each tap G_l = √p_l R_r^½ W_l R_t^½, exponential spatial correlation (ρ = 0.7) | average power 0.999; frequency response = DFT of the taps (tests) |
| **Kronecker ordering** of the joint covariance: R_h = R_f ⊗ (R_tᵀ ⊗ R_r) for our stacking | proved, and tested with complex ρ (error 0.008 vs 0.25–0.8 for the wrong orderings) |
| **Orthogonal pilots** for several transmit antennas (comb, time-orthogonal) and the observation model y = A h + n | |
| Estimators: LS + interpolation, frequency-only LMMSE, **joint LMMSE** (frequency + space), plug-in LMMSE (learned covariance), fast Kronecker-structured LMMSE | the oracle (true covariance) is a benchmark, not a practical receiver |
| Exact error formula for any linear estimator; NMSE as the ratio of means (the per-realization average is 27 % too high) | every simulation matches its formula within 1–2 % |
| **M1: NMSE vs SNR** (2×2, L = 4, D = 4) | LMMSE 6–11 dB better than LS; spatial correlation adds 0.97 dB at 0 dB SNR, 0.01 dB at 30 dB |
| **M2: spatial gain vs ρ** (10 dB) | 0, 0.04, 0.15, 0.43, 1.34 dB for ρ = 0, 0.3, 0.5, 0.7, 0.9 |
| Spatial gain vs pilot spacing D; repeat with L = 8 | the gain grows with sparser pilots (0.29 → 0.81 dB, D = 2 → 16) and with more taps |
| **Exp. 6: complexity**, full vs Kronecker-structured LMMSE (1×1 … 8×8) | identical estimates; about 11× faster at 4×4 and 25× at 8×8, 13.7× less memory at 8×8 |
| **Exp. 5: non-separable channel** (each path from its own direction) | the Kronecker model loses up to 2.25 dB and can be worse than ignoring space |
| Spatial factors from training data, with the noise bias removed (handed to Member 3) | within 0.03–0.33 dB of the oracle with 50 training channels |
| Shared conventions and proofs of every mathematical claim | `docs/Shared_Code_Conventions.pdf`, `docs/Derivations_and_Proofs.pdf` |

Details of every step (what, theory, why, checks): `main_work/LOG.md`. The code is validated against published papers
in `papers/paper_reproduction/` (Savaux & Louët 2017, Werner & Jansson 2009).

## Graphs

In `main_work/results/` (each with a `.json` file of configuration, seeds and numbers):

| File | What it shows |
|---|---|
| `exp_mimo_nmse_vs_snr.png` | M1: NMSE vs SNR for LS + interpolation, frequency-only LMMSE and joint oracle LMMSE, with exact formulas; spatial gain |
| `exp_mimo_nmse_vs_snr_L8.png` | the same with L = 8 taps |
| `exp_spatial_gain_vs_rho.png` | M2: gain of joint over frequency-only LMMSE vs spatial correlation ρ |
| `exp_spatial_gain_vs_D.png` | NMSE and spatial gain vs pilot spacing D |
| `exp_mimo_complexity.png` | runtime and memory of full vs Kronecker-structured LMMSE, 1×1 … 8×8 |
| `exp_nonseparable.png` | non-separable channel: true covariance vs two Kronecker approximations vs frequency-only |

## What to install

- Python 3 (tested with 3.14.6 on Windows 11)
- the packages in `requirements.txt`:

      pip install -r requirements.txt

  (NumPy, Matplotlib, pytest)

## How to run

    cd main_work
    python -m pytest -q                                   # 83 tests
    python experiments/exp_mimo_nmse_vs_snr.py            # M1 (add 8 for L = 8); other experiments likewise

Or from the project root: `commands\run_tests.bat`, `commands\run_main_experiments.bat`. The file list of the shared core is in `main_work/README.md`.

## Conventions

Group conventions v1.4 (`docs/Shared_Code_Conventions.pdf`). `main_work/config.py` holds the agreed values; Member 3
imports this code directly, and `commands/check_shared_copies.py` checks that no copy exists elsewhere and that
Member 1's values are the same.
