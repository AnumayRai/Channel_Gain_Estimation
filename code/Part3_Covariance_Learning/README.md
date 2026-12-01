# Part 3: Covariance learning and evaluation

Part of the group project "MIMO-OFDM channel gain estimation with learned frequency–spatial covariance"
(IIIT Hyderabad). This folder holds Member 3's own code; it uses the shared core in `../Part2_Spatial_Correlation_MIMO/main_work`
(channel model, pilots, estimators, metrics), so keep the two folders side by side.

## What was done

Everything the proposal (Sec. 5 and 9) assigns to Member 3:

| Task | Result |
|---|---|
| **Structured learner** (`learning.py`): learns the L tap powers (frequency) and one complex correlation coefficient per antenna side (space) by the method of moments, from noisy pilots or from true channels; result R = R_f ⊗ (R_tᵀ ⊗ R_r), used in LMMSE | with B = 50 training channels, within 0.03 dB of the oracle at every SNR |
| **Sample-covariance learner** (no Kronecker structure), from noisy pilots (noise removed, made positive semi-definite) or from true channels | needs far more data: 0.34 dB short of the oracle at B = 200 (0 dB, ρ = 0.7) |
| Train/test separation, common experiment framework (`experiments/runner.py`), timing, result format | training channels never used for testing |
| **Experiment 1 with learned covariance**: NMSE vs SNR (2×2, B = 50) | structured learner −8.84 dB vs oracle −8.87 dB at 0 dB SNR; a fixed robust prior learns nothing and is worse than LS at 10 dB |
| **Experiment 3: training size** B = 5 … 200, three conditions; covariance and factor errors | structured within 0.1 dB of the oracle from B = 20 (ρ = 0.7); B = 100 at ρ = 0.9, 0 dB |
| **Experiment 4: covariance mismatch** (size and phase of ρ, delay spread, number of taps) and relearning | a wrong spatial prior can be worse than none (up to 4.1 dB below frequency-only LMMSE at 10 dB); relearning with 50 blocks recovers to within 0.25 dB of the oracle |
| Checks: simulations vs exact formulas (`verify.py`); cross-check with Member 1's code and Member 2's reference numbers (`crosscheck.py`) | all pass |

Method, all tables and limitations: `REPORT.md` (current text). `report/Member3_Report.pdf` is an earlier formatted version.

## Graphs (in `results/`)

| File | What it shows |
|---|---|
| `exp_learned_nmse_vs_snr.png` | (a) NMSE vs SNR: LS, fixed prior, frequency-only LMMSE, oracle, structured and sample covariance learned from pilots; (b) loss of each learner relative to the oracle |
| `exp_training_size.png` | top: NMSE vs training size B for each learner, three conditions (0 dB / 10 dB, ρ = 0.7 / 0.9); bottom: covariance error vs B |
| `exp_mismatch.png` | NMSE when the test channel differs from the training condition (ρ size, ρ phase, delay spread, taps), at 0 and 10 dB: fixed vs relearned vs oracle vs frequency-only vs LS |

Each plot has a `.json` file next to it with the configuration, seeds, training source and size, and all numbers;
`results/run_log.txt` is the log of the last full run.

## What to install

- Python 3 (tested with 3.14.6 on Windows 11)
- the packages in `requirements.txt`:

      pip install -r requirements.txt

  (NumPy, SciPy, Matplotlib, pytest)
- optional, only to regenerate the Word report with `report/make_report.py`: `python-docx`
- the folder `../Part2_Spatial_Correlation_MIMO/main_work` (shared core) must be present; `crosscheck.py` also needs
  `../Part1_Frequency_Correlation_SISO`

## How to run (from this folder)

    python -m pytest -q        # 14 tests of the learners (the shared core's tests are in Member 2's folder)
    python run_all.py          # tests, the three experiments, verify, cross-check (about 10 min); rewrites results/

## Files

| File | Content |
|---|---|
| `learning.py` | the learners; `factors()` splits a covariance into R_f, R_t, R_r |
| `experiments/runner.py` | data splits, learner calls, result format, plot style |
| `experiments/exp_learned_nmse_vs_snr.py`, `exp_training_size.py`, `exp_mismatch.py` | Experiments 1 (learned), 3, 4 |
| `tests/test_learning.py` | 14 tests (complex ρ) |
| `verify.py`, `crosscheck.py`, `run_all.py` | checks and one-command run |
| `REPORT.md`, `LOG.md`, `MEMBER3_STUDY_NOTES.md` | report, work log, presentation notes |
| `requirements.txt` | packages to install |

## Conventions

Group conventions v1.4 (`docs/Shared_Code_Conventions.pdf`). Assumptions of this code (noise variance known, unit
channel power, number of taps known or only L ≤ 16, ρ fitted by moments, training SNR = test SNR, B = 50 by default)
are listed with their literature support in Sec. 6.1. Every learned result states its training source
(`true_channels` / `ls_estimates`) and training size B.

**Not done** (optional in the proposal): Exp. 4 update strategy; learners on the non-separable channel; estimating σ².
