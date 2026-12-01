# Part 1: Frequency correlation and pilot design (SISO-OFDM)

Part of the group project "MIMO-OFDM channel gain estimation with learned frequency–spatial covariance"
(IIIT Hyderabad). This folder is self-contained: it runs on its own and does not import the other members' code.

## What was done

Everything the proposal (Sec. 9) assigns to Member 1:

| Task | Result |
|---|---|
| OFDM channel model: L = 4 (and 8) taps with an exponential power-delay profile → frequency response on K = 64 subcarriers by FFT; frequency covariance R_f | checked against the explicit DFT and against R_f (tests) |
| Comb pilots (every D-th subcarrier), noise, LS estimate at the pilots | |
| **LS + linear interpolation** (hold the last pilot value at the band edge) | baseline |
| **Oracle frequency LMMSE** (true R_f; a benchmark, not a practical receiver) | 6.4–11.2 dB better than LS (0–30 dB SNR) |
| **Learned-R_f LMMSE**: tap powers learned from noisy pilots only (noise bias removed) | with B = 200 training channels, within 0.013 dB of the oracle |
| Exact error formula for every linear estimator, and a closed form for the oracle LMMSE | simulations within 1.1 % of the formulas |
| **Experiment 1**: NMSE vs SNR; BER after equalisation (QPSK) as a secondary check | at 10 dB, LS has 1.7× and LMMSE 1.2× the BER of perfect channel knowledge |
| **Experiment 2**: NMSE vs pilot spacing D = 2 … 16, pilot overhead, largest D for a target declared in advance (NMSE ≤ −20 dB at 20 dB) | LMMSE needs 4 pilots (L = 4) / 8 (L = 8); LS needs 16 / 32: four times fewer pilots with LMMSE |
| **Band-edge analysis** (error per subcarrier) | LS degrades beyond the last pilot (−0.6 dB at k = 63 for D = 16); the LMMSE error is flat in this model (all 64 subcarriers used); a labelled guard-band variant shows edge effects for LMMSE too |
| Learning pitfalls | a "naive" learner (sample covariance of interpolated LS estimates) has an error floor; the per-realization NMSE average is 55–64 % above the theory in SISO, so the ratio of means is used |
| Cross-check with the shared code (Member 2) | same data through both: differences ≤ 6e-15 |

Theory, proofs and all tables: `REPORT.md`.

## Graphs (in `results/`)

| File | What it shows |
|---|---|
| `exp1_nmse_vs_snr.png` | (a) NMSE vs SNR: LS + interpolation, oracle LMMSE, learned LMMSE, with the exact formulas; (b) gap of the learned estimators to the oracle; (c) BER after zero-forcing equalisation |
| `exp1b_learning_and_pitfalls.png` | (a) NMSE vs training size B at 10 dB for four learners; (b) the naive learner's error floor; (c) the two NMSE definitions compared |
| `exp2_pilot_spacing.png` | NMSE vs number of pilots / spacing D, for L = 4 and 8 at 10 and 20 dB; target line; shaded = fewer pilots than taps (not identifiable) |
| `band_edge.png` | NMSE per subcarrier for D = 4 and D = 16; combs that do not divide 64; guard-band variant |

Each plot has a `.json` file next to it with the configuration, seeds and all numbers; `results/tables.md` has the tables.

## What to install

- Python 3 (tested with 3.14.6 on Windows 11)
- the packages in `requirements.txt`:

      pip install -r requirements.txt

  (NumPy, SciPy, Matplotlib; pytest only for the tests)

## How to run (from this folder)

    python -m pytest -q              # 26 tests (the proposal's Sec. 8.4 implementation checks and more)
    python run_experiments.py        # all experiments, about 10 s; rewrites results/
    python crosscheck_member2.py     # optional: agreement with the shared code in ../Part2_Spatial_Correlation_MIMO/main_work

## Files

| File | Content |
|---|---|
| `siso_ofdm.py` | the toolkit: channel, pilots, estimators, exact error formulas, R_f learners, NMSE, BER |
| `run_experiments.py` | all experiments (`exp1`, `exp1b`, `exp2`, `band`); writes `results/` |
| `tests/test_siso_ofdm.py` | 26 tests |
| `crosscheck_member2.py` | comparison with the shared code |
| `REPORT.md` | theory (with proofs), results, verification, limitations |
| `requirements.txt` | packages to install |

## Conventions

Group conventions v1.4 (`docs/Shared_Code_Conventions.pdf`): K = 64 (all used), L = 4 (8), comb D = 4, pilot (1+j)/√2,
SNR = 1/σ², NMSE = total error / total channel energy, seeds: test s, training 1000+s, test noise 2000+s,
training noise 3000+s (BER data 4000+s), 10 seeds × 200 test channels. The parameter values here are checked against the
shared `config.py` by `commands/check_shared_copies.py`. Assumptions (σ² and L known to the learner, B = 200) are listed
with their literature support in the conventions, Sec. 6.1.
