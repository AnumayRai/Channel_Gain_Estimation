# Member 3: Covariance Learning and Evaluation

## 1. Answer to the project question

In this simulation, yes: a **structured** covariance learned from noisy pilots comes close to the oracle LMMSE with
few training blocks. An **unstructured** sample covariance needs far more data. This holds when the channel follows
the assumed model (Kronecker, exponential spatial correlation), the noise variance and unit channel power are
known, and the number of taps (or an upper bound) is known.

The oracle LMMSE uses the true covariance. It is a benchmark, not a practical receiver. No novelty is claimed.

## 2. Method

| Learner | Frequency part | Spatial part |
|---|---|---|
| Structured | L tap powers: subtract σ²I from the pilot covariance, non-negative least squares | one complex ρ per side: bias-corrected spatial factors, then mean of the first superdiagonal |
| Sample | full stacked covariance, no Kronecker structure; from pilots: fit taps per block, correct the noise, project to PSD | (included) |

Final covariance of the structured learner: R = R_f ⊗ (R_tᵀ ⊗ R_r), used in the ordinary LMMSE.

Each is trained from true channels (`true_channels`, idealised) or noisy pilots (`ls_estimates`, practical).
Training uses seeds 1000+s (channels) and 3000+s (noise); testing uses s and 2000+s. The learners have no tuned
settings, so no validation set is used. Setting: 2×2, K = 64, L = 4, D = 4, 10 seeds × 200 test channels,
NMSE = total error / total channel energy.

## 3. Experiment 1 with learned covariance (B = 50, ρ = 0.7)

NMSE in dB (lower is better).

| Estimator | 0 dB | 10 dB | 20 dB | 30 dB |
|---|---|---|---|---|
| LS + interpolation | -1.53 | -11.40 | -20.21 | -24.90 |
| Fixed prior, nothing learned (flat 16 taps, no spatial; the standard robust LMMSE, Mei et al. 2021) | -3.03 | -10.45 | -20.09 | -30.05 |
| Frequency-only LMMSE (true R_f) | -7.90 | -16.37 | -26.10 | -36.07 |
| Sample covariance, pilots | -7.67 | -16.07 | -26.05 | -36.07 |
| Sample covariance, true channels | -8.59 | -16.54 | -26.08 | -36.07 |
| **Structured, pilots** | **-8.84** | **-16.79** | **-26.18** | **-36.08** |
| Structured, true channels | -8.86 | -16.79 | -26.18 | -36.08 |
| Joint oracle | -8.87 | -16.80 | -26.18 | -36.08 |

- The structured pilot learner is within 0.03 dB of the oracle at every SNR.
- The fixed prior that learns nothing is worse than LS at 10 dB.
- The spatial gain itself is small at high SNR, so the learners differ mainly at low SNR.

Plot and data: `results/exp_learned_nmse_vs_snr.png`, `.json`.

## 4. Experiment 3: training-set size

NMSE in dB, learned from pilots.

| Condition | Learner | B=5 | 10 | 20 | 50 | 100 | 200 | Oracle | Freq. only |
|---|---|---|---|---|---|---|---|---|---|
| 0 dB, ρ=0.7 | structured | -8.58 | -8.66 | -8.78 | -8.82 | -8.85 | -8.86 | -8.87 | -7.90 |
| 0 dB, ρ=0.7 | sample | -3.52 | -5.26 | -6.49 | -7.74 | -8.22 | -8.53 | -8.87 | -7.90 |
| 10 dB, ρ=0.7 | structured | -16.58 | -16.68 | -16.76 | -16.78 | -16.79 | -16.79 | -16.80 | -16.37 |
| 10 dB, ρ=0.7 | sample | -5.13 | -9.41 | -13.33 | -16.07 | -16.56 | -16.71 | -16.80 | -16.37 |
| 0 dB, ρ=0.9 | structured | -9.48 | -9.66 | -9.85 | -9.98 | -10.09 | -10.12 | -10.14 | -7.91 |
| 0 dB, ρ=0.9 | sample | -4.84 | -6.66 | -7.86 | -9.00 | -9.43 | -9.72 | -10.14 | -7.91 |

- Structured: within 0.1 dB of the oracle from B = 20 (ρ = 0.7); at ρ = 0.9, 0 dB it needs B = 100.
- Sample covariance: still 0.34 dB short at B = 200 (0 dB, ρ = 0.7). At 0 dB, B = 50 it is worse than ignoring
  spatial correlation altogether.
- If only L ≤ 16 is assumed instead of L = 4, the structured learner loses at most 0.48 dB (B = 5) and at most
  0.05 dB at B = 200 across the three conditions.
- Median learning time at B = 200 was a few milliseconds for every learner (machine dependent).

Plot and data (including covariance error): `results/exp_training_size.png`, `.json`.

## 5. Experiment 4: covariance mismatch

"Fixed" is learned once at ρ = 0.7, τ = 50 ns, L = 4 and reused. "Relearned" uses 50 blocks from the new
condition. NMSE in dB at 10 dB SNR.

| Test condition | Fixed | Relearned | Oracle | Freq. only |
|---|---|---|---|---|
| nominal | -16.79 | -16.79 | -16.80 | -16.37 |
| \|ρ\| = 0 | -14.57 | -16.34 | -16.34 | -16.34 |
| \|ρ\| = 0.95 | -17.28 | -18.34 | -18.36 | -16.38 |
| phase of ρ = 90° | -14.52 | -16.75 | -16.77 | -16.33 |
| phase of ρ = 180° | -12.16 | -16.70 | -16.71 | -16.28 |
| τ = 400 ns | -15.43 | -16.40 | -16.41 | -16.15 |
| L = 8 | -14.13 | -15.61 | -15.65 | -15.05 |

- A wrong spatial prior can be **worse than using none**: the fixed estimator falls below frequency-only LMMSE.
- The **phase** of ρ matters as much as its size: up to 4.6 dB lost at 10 dB, 5.2 dB at 0 dB.
- Relearning with 50 blocks recovers to within 0.25 dB of the oracle in every case tested, at 0 and 10 dB.
- Safe region for the fixed covariance at 10 dB: it still beats frequency-only at ρ = 0.7 to 0.95 (zero phase).
  At |ρ| = 0.5 and below, phase 45° or more, τ of 25 ns or of 100 ns and more, or L of 8 or more, it does not.

Plot and data: `results/exp_mismatch.png`, `.json`.

## 6. Limitations

- Simulation only; the test channels follow the same model family the structured learner assumes.
- Not tested here: the learners on the non-separable channel (Member 2's Experiment 5), pilot spacing other than
  D = 4, array sizes other than 2×2, unknown noise variance, unknown channel power.
- Training and test SNR are always equal.
- Mismatch scenarios assume the receiver knows when to relearn; detecting a change is not studied.
- The proposal's optional "update strategy" for Experiment 4 (adapting a fixed covariance instead of relearning it) is not done.
- The ± std across seeds mixes training-set and test-set variation (each seed changes both); the spread from the
  training draw alone is not separated.
- The noise variance is known to the learners. Our model has no null subcarriers to estimate it from (all 64 used);
  see conventions v1.4, Sec. 6.1.
- For 2×2 the exponential model has one coefficient per side, so it adds little restriction beyond Kronecker.

## 7. Files and how to run

| File | Content |
|---|---|
| `learning.py` | the learners |
| `tests/test_learning.py` | 14 tests (complex ρ) |
| `experiments/runner.py` | splits, learners, result format, plot style |
| `experiments/exp_learned_nmse_vs_snr.py` | Section 3 |
| `experiments/exp_training_size.py` | Section 4 |
| `experiments/exp_mismatch.py` | Section 5 |

From `code/main_work/`:

```
python -m pytest -q
python experiments/exp_learned_nmse_vs_snr.py
python experiments/exp_training_size.py
python experiments/exp_mismatch.py
```

All 89 tests pass (75 existing, 14 new). The three experiments take under a minute in total.

Member 1's package (`member1_siso/`) has stand-in learners that use the same tap-power method; it was available
when this code was written. `member3/crosscheck.py` compares the two and reproduces Member 1's saved results.
Factor errors (R_f, R_t, R_r) are in `results/exp_training_size.json`.
