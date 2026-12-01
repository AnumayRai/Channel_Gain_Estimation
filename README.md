# Bayesian Estimation for Pilot-Based Channel Estimation in OFDM Systems

**Learning the frequency–spatial covariance for MIMO-OFDM** (repository: Channel_Gain_Estimation)

Group course project, IIIT Hyderabad.

**Project question.** Can a receiver learn the frequency–spatial covariance of a MIMO-OFDM channel from training data
and use it in LMMSE to estimate channel gains accurately with fewer pilots?

**Report:** [`docs/Project_Report.pdf`](docs/Project_Report.pdf) (IEEE format; LaTeX source in `docs/report_source/`).

## Background in one paragraph

In OFDM the receiver must know the channel gain on every subcarrier and learns it from a few known **pilots**. The gains
are correlated across subcarriers (they come from a few multipath taps) and across antennas (closely spaced antennas see
similar paths). **LMMSE** exploits this correlation and suppresses noise far better than **least squares (LS)** with
interpolation, but it needs the channel covariance, which a real receiver does not know. This project studies when and
how well that covariance can be learned, and what it buys.

## Team and what each member did

| Member | Roll No. / e-mail | Part | Folder | Work |
|---|---|---|---|---|
| **Diddigi Srivatsa** | 2025122009, diddigi.srivatsa@research.iiit.ac.in | Part 1: frequency correlation and pilot design (SISO-OFDM) | `code/Part1_Frequency_Correlation_SISO/` | SISO-OFDM simulator (tap model, comb pilots, LS + interpolation, oracle and learned frequency LMMSE, exact error formulas); NMSE vs SNR with a BER check; pilot-spacing study with a pre-declared target; band-edge analysis including a guard-band variant; independent cross-check of the shared code |
| **Anumay Rai** | 2025122013, anumay.rai@research.iiit.ac.in | Part 2: spatial correlation and the MIMO channel model (MIMO-OFDM) | `code/Part2_Spatial_Correlation_MIMO/` | MIMO channel generator with spatial correlation; Kronecker ordering of the covariance (proof and test); orthogonal pilots and observation model; the **shared core library** used by all parts, the conventions and the derivations; MIMO experiments (NMSE vs SNR, spatial gain vs correlation, pilot spacing, number of taps); non-separable channel; fast Kronecker-structured LMMSE and its complexity; spatial-factor learning with noise-bias correction; integration and verification of all parts; **reproduction of four published papers** (`papers/paper_reproduction/`) |
| **Karedla Venkata Satya Prakash** | 2025122006, prakash.karedla@research.iiit.ac.in | Part 3: covariance learning and evaluation | `code/Part3_Covariance_Learning/` | Structured and sample-covariance learners (from true channels and from noisy pilots); train/test framework and result format; learned-covariance NMSE vs SNR; training-size study with covariance and factor errors; covariance mismatch and relearning; verification against exact formulas and cross-check with Parts 1 and 2 |

All three members agreed on the parameters, conventions and assumptions (`docs/Shared_Code_Conventions.pdf`), and each
part was cross-checked against at least one other part.

## What the code shows

- **Part 1:** LMMSE is 6–11 dB better than LS with interpolation; for a fixed accuracy target it needs about four times
  fewer pilots. Learned from noisy pilots, the frequency covariance gives almost the oracle performance.
- **Part 2:** exploiting spatial correlation adds up to about 1–2 dB, most at low SNR, strong correlation and sparse pilots.
  The Kronecker structure makes LMMSE much cheaper with an identical result, but a non-separable channel can make the
  Kronecker model worse than ignoring space.
- **Part 3:** a structured covariance learned from about 50 noisy training blocks comes close to the oracle, while an
  unstructured sample covariance needs far more data; a mismatched covariance can be worse than none, and relearning fixes it.
- **Paper reproductions (Anumay Rai):** published figures of Savaux & Louët (2017), Werner & Jansson (2009), Morelli &
  Mengali (2001) and Mei et al. (2021) are re-created with the shared code; see `papers/paper_reproduction/README.md`.

## Repository structure

```
Channel_Gain_Estimation/
├── code/
│   ├── Part1_Frequency_Correlation_SISO/      Part 1 (Diddigi Srivatsa)
│   ├── Part2_Spatial_Correlation_MIMO/        Part 2 (Anumay Rai)
│   │   └── main_work/                         includes the shared core used by all parts:
│   │                                          config, channel, pilots, estimators, metrics
│   └── Part3_Covariance_Learning/             Part 3 (Karedla Venkata Satya Prakash)
├── papers/                                    reference papers
│   └── paper_reproduction/                    published figures re-created with the shared code (Anumay Rai)
├── docs/
│   ├── Project_Report.pdf                     the report (IEEE format)
│   ├── report_source/                         its LaTeX source, bibliography and figures
│   ├── Shared_Code_Conventions.pdf            agreed parameters, conventions, assumptions and sources
│   ├── Derivations_and_Proofs.pdf             proofs of the mathematical claims used by the code
│   └── Project_Proposal.pdf                   the original plan
└── commands/                                  scripts to run all tests and experiments
```

Every part has its own `README.md` (what was done, graphs, what to install, how to run), a `requirements.txt`, tests,
and a `results/` folder with each plot (.png) and its data (.json: configuration, seeds, metrics).

## How to run

Requirements: Python 3 with NumPy, SciPy, Matplotlib and pytest (each folder's `requirements.txt` lists exactly what it
needs; the paper reproductions also need Pillow and Poppler's `pdftoppm`).

```
pip install numpy scipy matplotlib pytest
commands\run_tests.bat                  all tests of all three parts, then the convention check
commands\run_main_experiments.bat       every experiment of all three parts
commands\run_paper_reproductions.bat    the four paper reproductions
```

Or run one part from its own folder, as described in its README. All random draws use fixed seeds, so every result can
be reproduced exactly.

## Conventions

One shared core (`code/Part2_Spatial_Correlation_MIMO/main_work/`), one set of parameters and seeds, NMSE as the ratio
of means (total error / total channel energy), every learned result labelled with its training source and size, linear
solves instead of matrix inverses, and the oracle LMMSE described as a benchmark, not a practical receiver.
`commands/check_shared_copies.py` checks that the shared core exists only once and that every part uses the same values.

## Scope and limitations

Simulation only, with a quasi-static frequency-selective Rayleigh channel; all 64 subcarriers used; the noise variance is
assumed known to the learners; the Kronecker covariance model is an assumption, and the project also tests where it breaks.

## Main references

V. Savaux and Y. Louët, *IET Signal Processing* 2017 · K. Werner and M. Jansson, *Signal Processing* 2009 ·
M. Morelli and U. Mengali, *IEEE Trans. Signal Processing* 2001 · K. Mei et al., *IET Communications* 2021 ·
S. L. Loyka, *IEEE Communications Letters* 2001. Full list in the report and in `docs/Shared_Code_Conventions.pdf`.
