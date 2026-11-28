# Channel Gain Estimation in MIMO-OFDM with Learned Frequency–Spatial Covariance

Group course project, IIIT Hyderabad.

## Introduction

In OFDM systems the receiver must know the **channel gain** on every subcarrier before it can detect the data.
It learns these gains from **pilots**, known symbols placed on a few subcarriers. Pilots cost bandwidth, so
fewer pilots are better, but fewer pilots also means noisier channel estimates.

The channel gains are not independent:

- **Across frequency:** all subcarrier gains come from the same few multipath taps, so neighbouring subcarriers
  are correlated.
- **Across antennas (MIMO):** closely spaced antennas see similar propagation, so gains on different antenna
  pairs are correlated too.

The **LMMSE** estimator exploits this correlation. It combines the noisy pilot observations with the channel's
covariance matrix and suppresses noise far better than **least squares (LS)** plus interpolation. Its weakness
is that it needs that covariance, which a real receiver does not know in advance.

> **Project question.** Can a receiver learn the frequency–spatial covariance of a MIMO-OFDM channel from
> training data and use it in LMMSE to estimate channel gains accurately with fewer pilots?

## Approach

The project is divided into three connected parts:

1. **Frequency correlation (SISO-OFDM).** LS with interpolation vs frequency-domain LMMSE; effect of pilot
   spacing and band edges.
2. **Spatial correlation (MIMO-OFDM).** MIMO channel model with transmit/receive correlation, orthogonal pilots
   for multiple transmit antennas, Kronecker-structured covariance, and the gain from exploiting spatial
   correlation.
3. **Covariance learning.** Estimating the covariance from training data instead of assuming it, with
   train/test separation, training-set size and covariance mismatch.

## Team

| Name | Area |
|---|---|
| Diddigi Srivatsa | Frequency correlation and pilot design (SISO-OFDM) |
| Anumay Rai | Spatial correlation and the MIMO channel model (MIMO-OFDM) |
| Karedla Venkata Satyaprakash | Covariance learning and the evaluation framework |

## System model

| Item | Value |
|---|---|
| OFDM | K = 64 subcarriers, 20 MHz sampling (T_s = 50 ns), cyclic prefix 16 samples (IEEE 802.11a numerology) |
| Multipath | L = 4 taps (also 8), exponential power-delay profile with 50 ns decay (approximating HIPERLAN/2 model A) |
| Antennas | SISO (1×1) and MIMO (2×2 main case, larger arrays for scaling studies) |
| Spatial correlation | exponential model with coefficient ρ, Kronecker structure |
| Pilots | comb, one pilot every D subcarriers (D = 4 by default); time-orthogonal across transmit antennas; unit-modulus QPSK |
| SNR | 0 to 30 dB, SNR = 1/σ² per receive antenna per subcarrier |
| Error metric | NMSE = Σ‖ĥ − h‖² / Σ‖h‖² over the test set (ratio of means), mean ± std over seeds |

Each channel tap is G_l = √p_l · R_r^{1/2} W_l R_t^{1/2}, and the frequency response is
H[k] = Σ_l G_l e^{−j2πkl/K}. With all gains stacked (subcarrier outermost, then column-major per subcarrier),
the channel covariance is

```
R_h = R_f ⊗ (R_tᵀ ⊗ R_r)        in code: np.kron(R_f, np.kron(R_t.T, R_r))
```

SISO is the special case N_t = N_r = 1, where R_h = R_f. Pilot observations are y = A h + n. The estimators
compared are:

- **LS + linear interpolation:** needs no statistics.
- **Frequency-only LMMSE:** uses R_f.
- **Joint LMMSE:** uses the full R_h. With the true covariance this is the *oracle*, a benchmark and not a
  practical receiver.
- **Plug-in LMMSE:** uses a covariance learned from training data.

All parameters, conventions and function interfaces are fixed in `docs/Shared_Code_Conventions.pdf`. The
mathematics behind the code is proved in `docs/Derivations_and_Proofs.pdf`.

## Repository structure

```
Channel_Gain_Estimation/
├── code/
│   ├── main_work/              shared codebase
│   │   ├── config.py           agreed parameters
│   │   ├── channel.py          channel model and covariances
│   │   ├── pilots.py           pilot patterns and noisy observations
│   │   ├── estimators.py       LS + interpolation, LMMSE variants, covariance helpers
│   │   ├── metrics.py          NMSE and theoretical error
│   │   ├── tests/              unit tests (pytest)
│   │   ├── experiments/        one script per experiment
│   │   ├── results/            plots (.png) and data (.json) for each experiment
│   │   └── LOG.md              work log: what was done, the theory, why, and the checks
│   └── paper_reproduction/     validation against published results
├── docs/
│   ├── Shared_Code_Conventions.pdf   agreed parameters, conventions, interfaces, sources
│   └── Derivations_and_Proofs.pdf    proofs of the mathematical claims used by the code
└── papers/                     reference papers and tutorial notebooks
```

## How to run

Requirements: Python 3.10+, NumPy, SciPy, Matplotlib, pytest.

```
cd code/main_work
python -m pytest -q                          # run all unit tests
python experiments/<experiment_name>.py      # run one experiment; output goes to results/
```

Each experiment writes a plot and a JSON file (configuration, seeds, metrics) to `code/main_work/results/`.
All random draws use fixed seeds, so every result can be reproduced exactly.

## Working conventions

1. Take every parameter from `config.py`; do not hard-code values.
2. Channels have shape `(B, K, Nr, Nt)`. Stack them with `stack_h` and build covariances with `joint_cov`.
3. Use `np.random.default_rng(seed)` only. Test channels: seeds 0–9; training channels: 1000+; test noise: 2000+;
   training noise: 3000+. Never train on test channels.
4. Report NMSE with `metrics.nmse` (ratio of means), as mean ± std over 10 seeds.
5. Use `np.linalg.solve`, never explicit matrix inverses.
6. Add a unit test for every new function, and keep the test suite passing.
7. Save a plot and a JSON file in `results/` for every experiment.
8. Record what was done and why in `LOG.md`.
9. Describe the oracle LMMSE as a benchmark, not a practical receiver, and make no novelty claims.

## Scope and limitations

- Simulation only, with a quasi-static frequency-selective Rayleigh channel. No time variation, pilot
  contamination or hardware impairments.
- The Kronecker covariance model is an assumption, and the project also tests where it breaks.
- No novelty is claimed. Learning Kronecker-structured covariances from training data is prior work
  (Werner & Jansson 2009). The contribution is a careful, reproducible evaluation in the MIMO-OFDM pilot setting.

## References

1. V. Savaux and Y. Louët, "LMMSE channel estimation in OFDM context: a review," *IET Signal Processing*, 11(2), 123–134, 2017. https://doi.org/10.1049/iet-spr.2016.0185
2. K. Werner and M. Jansson, "Estimating MIMO channel covariances from training data under the Kronecker model," *Signal Processing*, 89(1), 1–13, 2009. https://doi.org/10.1016/j.sigpro.2008.06.014
3. S. L. Loyka, "Channel capacity of MIMO architecture using the exponential correlation matrix," *IEEE Communications Letters*, 5(9), 369–371, 2001. https://doi.org/10.1109/4234.951380
4. M. Morelli and U. Mengali, "A comparison of pilot-aided channel estimation methods for OFDM systems," *IEEE Trans. Signal Processing*, 49(12), 3065–3073, 2001. https://doi.org/10.1109/78.969514
5. V. Erceg et al., "TGn channel models," IEEE 802.11 document 11-03/0940r4, 2004.
6. J. Medbo and P. Schramm, "Channel Models for HIPERLAN/2 in Different Indoor Scenarios," ETSI/BRAN 3ERI085B, 1998.
7. S. M. Kay, *Fundamentals of Statistical Signal Processing, Vol. 1: Estimation Theory*, Prentice Hall, 1993.
8. IEEE Std 802.11a-1999.

A full reference list with verification notes is in `docs/Shared_Code_Conventions.pdf`.
