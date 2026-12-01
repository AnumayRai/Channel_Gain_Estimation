# Work log: Member 2 (MIMO channel & spatial correlation), main project

Each entry records **what** we did, the **theory** behind it, **why** it is necessary,
the **checks/results**, and any **decisions**. All conventions follow
`docs/Shared_Code_Conventions.pdf` (v1.0), referred to below as "the PDF".

How to run the tests: open a terminal in `main_work/` and run `python -m pytest -q`.

---

## Entry 0: Project setup (28 Nov 2026)

**What we did**
- Created two separate folders: `main_work/` (the graded project) and `paper_reproduction/`
  (extra validation against published figures; it has its own log).
- `config.py`: the shared values, copied exactly from the PDF's Section 1 and Appendix A.
- `pytest.ini`: lets `pytest` find our modules when run from `main_work/`.
- Installed pytest 9.2.0; initialised a git repository (no commits yet).
- Environment: Python 3.14.6, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2.

**Why it is necessary**
- One `config.py` means all three members use identical numbers. A parameter typed differently
  in two files is a silent bug.
- Keeping the reproduction work separate keeps the graded work clean and easy to present.

---

## Entry 1: Channel generator, `channel.py` (CLAUDE.md Task 1) (28 Nov 2026)

**What we did**

| Function | What it returns |
|---|---|
| `exp_corr(n, rho)` | n×n exponential correlation matrix (spatial correlation at Tx or Rx) |
| `pdp(cfg)` | tap powers p_l of the power-delay profile |
| `freq_cov(cfg)` | K×K frequency covariance R_f |
| `joint_cov(R_f, R_t, R_r)` | full covariance of the stacked channel vector h |
| `generate_channel(cfg, seed)` | random MIMO-OFDM channels H, shape (B, K, Nr, Nt) |
| `stack_h(H)` | stacked vector h, shape (B, K·Nt·Nr) |

Tests: `tests/test_channel.py`, 19 tests.

**Theory**

1. *Multipath channel → frequency response.* The channel between Tx t and Rx r is L delayed
   paths (taps). On subcarrier k the gain is the DFT of the taps:
   H[k] = Σ_l G[l] · exp(−j2πkl/K) (Savaux & Louët 2017, eq. 2). Because all K gains come from
   only L taps, neighbouring subcarriers are correlated. This is the frequency correlation
   that LMMSE exploits.

2. *Power-delay profile.* Tap l has average power p_l ∝ exp(−l·Ts/τ), with Ts = 50 ns and
   τ = 50 ns, normalised so Σ p_l = 1. This makes E|H[k]|² = 1, so SNR = 1/σ². It approximates
   HIPERLAN/2 model A; the truncated 4-tap profile has an actual rms delay spread of 39.3 ns
   (PDF, Section 2.3).

3. *Frequency covariance.* R_f[k, k'] = E{H[k] H[k']*} = Σ_l p_l exp(−j2π(k−k')l/K),
   i.e. R_f = F diag(p) F^H. It has rank L, and its non-zero eigenvalues are K·p_l.

4. *Spatial correlation.* Antennas close together see similar channels. We use the exponential
   model R[i, j] = ρ^(j−i) for i ≤ j and conj(R[j, i]) below the diagonal (Loyka 2001, eq. 10).
   ρ = 0 means independent antennas and |ρ| → 1 means fully correlated antennas.

5. *Kronecker MIMO channel.* Each tap is G[l] = √p_l · R_r^{1/2} W[l] R_t^{1/2}, with W[l] i.i.d.
   CN(0, 1). Using vec(AXB) = (Bᵀ ⊗ A) vec(X) (Matrix Cookbook, eq. 520), the covariance of
   vec(G[l]) is p_l (R_tᵀ ⊗ R_r). Stacking subcarriers outermost gives

   **R_h = R_f ⊗ (R_tᵀ ⊗ R_r)**, i.e. `np.kron(R_f, np.kron(R_t.T, R_r))`.

**Why it is necessary**
- Every later step (pilots, LS, LMMSE, covariance learning, all experiments) uses these channels.
  The **oracle LMMSE** also needs R_h for exactly this vector ordering. If R_h does not match
  how h is stacked, LMMSE still runs but gives wrong, plausible-looking results.
- `freq_cov` and `pdp` are shared with Member 1 (SISO), so both use the same model.

**Checks and results** (all 19 tests pass)

| Test | What it proves | Result |
|---|---|---|
| FFT = explicit DFT sum | the frequency response matches the formula above | passed (exact) |
| `exp_corr` for ρ ∈ {0, 0.3, 0.7, 0.9, complex} | Hermitian, positive semi-definite, ones on the diagonal | passed |
| `exp_corr` entries | matches Loyka eq. (10), including the conjugate below the diagonal | passed |
| `pdp` | sums to 1, decays by exp(−Ts/τ) per tap; rms 39.3 ns (L=4) and 47.4 ns (L=8) | passed |
| `freq_cov` | Hermitian, diag = 1, rank exactly L = 4; eigenvalues 41.2, 15.2, 5.6, 2.1 = 64·p_l | passed |
| Average power | mean \|H\|² = 0.9988 (4000 channels), target 1 | passed |
| `stack_h` index | h[k·Nt·Nr + t·Nr + r] = H[k, r, t] | passed |
| **Kronecker ordering** (K=8, L=3, 2×2, complex ρ_r = 0.7e^{j0.6}, ρ_t = 0.6e^{−j0.9}, 40,000 channels) | sample covariance matches R_f ⊗ (R_tᵀ ⊗ R_r) | correct ordering: **0.0077**; R_t ⊗ R_r: 0.805; R_r ⊗ R_tᵀ: 0.249 |
| Seeds | same seed gives the same channel, different seed gives a different one | passed |

**Problems and decisions**
- **Complex ρ in tests.** With a real ρ, R_t = R_tᵀ, so a missing transpose cannot be detected.
  The ordering test therefore uses complex ρ (CLAUDE.md, Task 1).
- **Extra optional arguments.** `generate_channel(cfg, seed)` works exactly as agreed. We added
  two optional keywords: `B=` (number of channels, default `cfg["n_test"]` = 200) and
  `return_taps=True` (used only by the FFT test). Existing calls are unaffected.
- **Matrix square root** via `eigh`, which gives the Hermitian root R^{1/2} that the derivation
  assumes. Tiny negative eigenvalues from rounding are clipped to 0.

**Next:** paper reproductions (`paper_reproduction/`), then Task 2 (pilots, observation model,
LS + interpolation, LMMSE).

---

## Entry 2: LMMSE estimator, `estimators.py` (first part of Task 2) (28 Nov 2026)

**What we did**
- `estimate_lmmse(y, A, R, sigma2)` → ĥ, with the exact interface from the PDF (Section 7).
  It accepts one observation (shape (M,)) or a batch (shape (B, M)).
- Written now (before the rest of Task 2) because reproduction R1 needs it. That way R1 checks
  the *same* function the project will use.
- Tests: `tests/test_estimators.py` (3 tests). All 22 project tests pass.

**Theory**
- Observation model: y = A h + n, with h ~ CN(0, R) and n ~ CN(0, σ²I).
- The linear estimator with the smallest mean squared error is
  **ĥ = R Aᴴ (A R Aᴴ + σ² I)⁻¹ y** (Savaux & Louët, eqs. 6–7; eq. 24 for MIMO). For Gaussian h
  and n it is also the best estimator of any kind (the MMSE).
- R is the covariance the receiver **assumes**. The true R gives the *oracle* LMMSE (a benchmark),
  a learned R̂ gives the *plug-in* LMMSE (the practical receiver), and a wrong R gives a
  *mismatched* LMMSE.
- Implementation: we compute C = A R Aᴴ + σ² I and call `np.linalg.solve(C, y)`. We never form
  C⁻¹; solving is faster and more accurate (CLAUDE.md rule).

**Why it is necessary**
- LMMSE is the central estimator of the project. Every LMMSE variant (frequency-only, joint
  oracle, plug-in) is this one function with a different R.

**Checks and results** (3 tests pass)

| Test | What it proves |
|---|---|
| Equals the push-through form (I + R Aᴴ A/σ²)⁻¹ R Aᴴ y/σ², computed independently | the formula is implemented correctly |
| A single vector gives the same result as the same vector inside a batch | batching does not mix realizations |
| A = I and σ² → 0 return y itself | with perfect, noiseless observations nothing is changed |

It was also checked end-to-end in reproduction R1 (`paper_reproduction/LOG.md`): its Monte Carlo
MSE matches the theoretical MSE within 0.4%.

**Next:** reproduction R2 (Werner & Jansson), then the rest of Task 2: pilots, `observe`,
LS + interpolation, metrics.

---

## Entry 3: Derivations and proofs document; new math-check tests (28 Nov 2026)

**What we did**
- Created `docs/Derivations_and_Proofs.pdf` (source `docs/derivations.md`): every mathematical
  claim used by the code, the conventions PDF and both logs, each with **claim, proof, where used,
  check**. 27 items: channel model (A1–A12), pilots (B1–B3), estimators (C1–C11), experiment
  sanity facts (D1–D4). It is updated whenever new maths enters the code.
- Added 17 tests (4 new test functions) so every "Check" line points to a real test:
  `test_freq_cov_eigenvalues_are_K_times_pdp` (A4), `test_exp_corr_determinant` (A5),
  `test_spatial_outer_product_expectations` (C8), `test_pilot_vandermonde_rank` (B3, 12 cases).
  **39/39 tests pass.**

**Theory** is in the PDF. The most useful results for the next tasks:
- B3: comb pilots recover L taps iff #pilots ≥ L, i.e. D < K/(L−1); D ≤ K/L when D divides K.
- C3: in E‖e‖² terms, oracle LMMSE ≤ frequency-only LMMSE ≤ LS + interpolation. These become Task 2 tests.
- D1: the spatial gain is *exactly* 0 dB at ρ = 0, an exact check for Experiment M2.
- D3: frequency-only MIMO LMMSE = Member 1's SISO LMMSE applied per antenna pair, a cross-check between members.

**Why it is necessary**
- So that every number and claim in the report has a written justification, and so mistakes show up
  before they reach results.

**Checks and results: an important finding (C2.1)**
- In the M1 setting (2×2, K = 64, L = 4, D = 4, 20,000 channels), the theoretical oracle NMSE formula
  matches Σ‖e‖²/Σ‖h‖² (ratio of means) within 0.6%. Our **agreed** NMSE, mean of ‖e‖²/‖h‖²
  (per-realization), is **~27% higher (≈ 1 dB)** at 0, 10 and 30 dB.
- Reason: ‖h‖² depends on only ~16 independent Gaussians, so it fluctuates strongly; small-‖h‖²
  realizations get large weight (Jensen's inequality).
- So the CLAUDE.md Task 2 test "simulated matches theory within 5%" fails with the agreed metric,
  for a reason that is not a bug.

**Decision needed (group).** (a) report the ratio of means (matches theory and the optimality proofs;
recommended), or (b) keep the mean of ratios for plots and use the ratio of means only for the theory
check. Until decided, `metrics.py` will compute both.

**Also checked:** the pilot-spacing statement in the conventions PDF (exact limit K/(L−1), K/L for
divisors) is correct; it is now proved (B3).

---

## Entry 4: Re-check of the NMSE discrepancy (28 Nov 2026)

**What we did:** `experiments/diag_nmse_definitions.py` (results in `results/diag_nmse_definitions.json`).
We repeated the comparison with 10 seeds × 10,000 channels, checked the error at matrix level, varied
the setting to test the explanation, and checked whether conclusions change.

**Results**
- The gap is real: the agreed NMSE (mean of ratios) is **+25.3% / +26.7% / +26.9% / +26.9%** above the formula
  at 0/10/20/30 dB, with a seed-to-seed spread of only ±0.5%.
- The ratio of means matches the formula: +0.07% ± 0.09% over 30 fresh seeds.
- The code is not the cause: the full sample error covariance matches the theoretical C_e to 3–4%,
  which is pure sampling error.
- The cause is the normalisation. ‖h‖² has only ~3.8 effective independent terms, so it fluctuates
  strongly, and Jensen's inequality pulls the mean of ratios up. The gap grows as the number of terms
  falls: **SISO +61.7%**, ρ = 0.9 +44%, main +27%, 4×4 +11.6%, ρ = 0 +12.9%.
- Comparisons are unaffected: the spatial gain is 0.44 dB vs 0.43 dB under the two definitions.

**Where the inconsistency is:** CLAUDE.md lines 83–86 (formula and agreed definition), line 152
(Task 2 test); conventions PDF Section 1 (NMSE row) and Section 6 (theory-check row).

**Decision still needed:** option (a) or (b) (derivations PDF, C2.1). Member 1 is affected even more
(SISO gap 62%).

---

## Entry 5: NMSE switched to ratio of means; `metrics.py` (28 Nov 2026)

**Decision (user):** option (a). NMSE = Σ‖ĥ − h‖² / Σ‖h‖² over the test set (ratio of means).
Conventions PDF updated to **v1.1**.

**What we did**
- `metrics.py`:
  - `nmse(h_true, h_hat)`: the reported NMSE (ratio of means).
  - `nmse_per_realization(h_true, h_hat)`: the old v1.0 definition, for reference only.
  - `theoretical_nmse(R, A, sigma2)`: tr(C_e)/tr(R), computed with `solve`.
- `tests/test_metrics.py` (3 tests):
  - the two-channel hand example (0.136 vs 0.30)
  - perfect estimate and single-vector cases
  - **CLAUDE.md's Task 2 test "oracle LMMSE matches theory within 5%" now passes** (the old definition is
    confirmed > 15% above theory)
- Updated documents:
  - CLAUDE.md: NMSE text, interface line, Task 2 test, open decision marked as decided
  - conventions PDF v1.1: change note in Section 1, NMSE row, new Section 2.5, Section 6 rows, JSON
    `nmse_definition`, function table, `config.py` header
  - Derivations PDF v1.2: C2, C2.1 (decision recorded), D2
- **42/42 tests pass.**

**Why it is necessary:** one NMSE that is both reported and theoretically checkable; the optimality
proofs (C3, D2) now apply directly to the reported numbers.

**Action for the user:** send `docs/Shared_Code_Conventions.pdf` (v1.1) to both teammates; Section 1 and
2.5 explain the change.

---

## Entry 6: Task 2 complete: pilots, observation, LS + interpolation, spatial factors (28 Nov 2026)

**What we did**

| File | Function | What it does |
|---|---|---|
| `pilots.py` | `generate_pilots(cfg)` | comb indices P = 0, 4, …, 60; pilot symbols (1+j)/√2; A = S_P ⊗ I |
| `pilots.py` | `observe(h, A, sigma2, seed)` | y = A h + n, noise CN(0, σ²); same seed gives the same noise at every SNR |
| `estimators.py` | `ls_interp_matrix(cfg)` | the K×\|P\| linear-interpolation matrix M |
| `estimators.py` | `estimate_ls_interp(y, cfg)` | LS at pilots + linear interpolation per antenna pair (= (M ⊗ I) y) |
| `estimators.py` | `estimate_spatial_factors(H)` | R̂_t = mean HᴴH/N_r, R̂_r = mean HHᴴ/N_t, traces normalised |
| `metrics.py` | `linear_estimator_mse(W, A, R, s2)` | exact MSE of any linear estimator (derivations PDF C4) |

Tests: `tests/test_pilots_estimators.py` (19 tests). **61/61 tests pass.**

**Theory** (derivations PDF): B1 (dividing by a unit pilot keeps the noise CN(0, σ²)), B2 (A = S_P ⊗ I),
B4 (new: LS + interpolation is the linear map M ⊗ I, with band-edge hold), B5 (new: common noise),
C3/D2 (oracle ≤ frequency-only ≤ LS), C8/C9 (spatial factors: unbiased with true H, biased with noisy H),
D1 (zero gain at ρ = 0), D3 (frequency-only MIMO = SISO per antenna pair).

**Why it is necessary:** these are all the building blocks of Experiments M1 and M2. Because every
estimator is linear, we can compute its **exact** NMSE (C4), so the tests check orderings exactly,
without Monte Carlo noise.

**Checks and results**

CLAUDE.md Task 2 requirements:
- "Noiseless LS equals the true channel at pilots": `test_ls_noiseless_equals_true_channel_at_pilots`, passes.
- "Oracle LMMSE matches the theoretical formula within ~5%": `test_oracle_lmmse_matches_theory`, passes.
- "Oracle LMMSE ≤ LS at every SNR": `test_oracle_le_freq_only_le_ls_at_every_snr`, exact at all 7 SNRs.

Exact NMSE in the main setting (2×2, ρ = 0.7, L = 4, D = 4); the simulation (4000 channels) agrees
within 0.7% for all three estimators:

| SNR | LS + interp | freq-only LMMSE | joint oracle LMMSE | spatial gain |
|---|---:|---:|---:|---:|
| 0 dB | −1.49 dB | −7.85 dB | −8.81 dB | 0.96 dB |
| 5 dB | −6.46 | −11.82 | −12.54 | 0.72 |
| 10 dB | −11.35 | −16.32 | −16.75 | 0.44 |
| 15 dB | −16.04 | −21.12 | −21.33 | 0.21 |
| 20 dB | −20.17 | −26.05 | −26.14 | 0.08 |
| 25 dB | −23.21 | −31.03 | −31.06 | 0.03 |
| 30 dB | −24.88 | −36.02 | −36.03 | 0.01 |

Other checks:
- Frequency-only MIMO LMMSE equals SISO LMMSE per pair to machine precision. This is the cross-check
  with Member 1.
- Spatial factors: unbiased with true channels (3×2, complex ρ, < 2% error). With noisy channels
  (σ² = 0.5) they tend to (R + σ²I)/(1 + σ²), exactly as derived in C9.

**Observations (for the experiments; not claims yet)**
1. LS + interpolation has an error floor at high SNR (−24.9 dB at 30 dB): linear interpolation cannot
   follow the channel between pilots, and the band edge is held. LMMSE does not have this floor.
2. Frequency-only LMMSE gains 5–11 dB over LS.
3. **The spatial gain is small and shrinks with SNR**: 0.96 dB at 0 dB down to 0.01 dB at 30 dB. Reason:
   with time-orthogonal pilots every antenna pair is observed at all 16 pilots, and 16 pilots for
   4 taps already pin the channel down well. The spatial prior helps only where noise is large.
   Experiment M2 (at 10 dB) should therefore show ≈ 0.44 dB at ρ = 0.7. That is expected, not a bug.

**Problems and decisions**
- `estimate_ls_interp` uses a precomputed interpolation matrix instead of calling `np.interp` per pair.
  It gives the same result (tested), is faster, and makes LS + interpolation's exact MSE computable.
- Extra functions (`ls_interp_matrix`, `linear_estimator_mse`) were added. The agreed interfaces are unchanged.

**Next:** Task 3, Experiment M1 (NMSE vs SNR, 10 seeds × 200 channels, plot + JSON).

---

## Entry 7: Experiment M1, NMSE vs SNR (CLAUDE.md Task 3) (28 Nov 2026)

**Files:** `experiments/exp_mimo_nmse_vs_snr.py` (run from `main_work/`, about 3 s),
`results/exp_mimo_nmse_vs_snr.png`, `results/exp_mimo_nmse_vs_snr.json`.

**What we did**
- Main setting: 2×2, K = 64, L = 4, D = 4, ρ = 0.7; SNR 0:5:30 dB; 10 seeds × 200 test channels.
- Seeds per the conventions: channels `s`, noise `2000 + s`. The same noise draw is used at every SNR and
  for every estimator.
- Three estimators on identical observations: LS + linear interpolation, frequency-only LMMSE
  (R = R_f ⊗ I), joint oracle LMMSE (R = R_f ⊗ (R_tᵀ ⊗ R_r)).
- NMSE = ratio of means per seed (v1.1), then mean ± std over the 10 seeds.
- Overlaid the **exact** NMSE of each estimator (derivations PDF C4). The plot has two panels:
  (a) NMSE vs SNR, (b) spatial gain (joint vs frequency-only) per seed.
- Plot colours: categorical slots 1–3 of the reference palette, plus distinct markers so identity never
  depends on colour alone.

**Theory:** derivations PDF B4 (LS + interp is linear), C1–C4 (LMMSE and exact MSE of any linear
estimator), C3/D2 (oracle ≤ frequency-only ≤ LS).

**Why it is necessary:** this is the main MIMO result: how much frequency correlation and spatial
correlation each help.

**Results**

| SNR | LS + interp | freq-only LMMSE | joint oracle LMMSE | spatial gain |
|---|---:|---:|---:|---:|
| 0 dB | −1.53 dB | −7.90 dB | −8.87 dB | 0.97 ± 0.05 dB |
| 5 dB | −6.50 | −11.88 | −12.59 | 0.72 ± 0.04 |
| 10 dB | −11.40 | −16.37 | −16.80 | 0.43 ± 0.03 |
| 15 dB | −16.08 | −21.17 | −21.37 | 0.20 ± 0.02 |
| 20 dB | −20.21 | −26.10 | −26.18 | 0.08 ± 0.01 |
| 25 dB | −23.24 | −31.08 | −31.11 | 0.03 ± 0.01 |
| 30 dB | −24.90 | −36.07 | −36.08 | 0.01 ± 0.00 |

**Checks**
- Ordering oracle ≤ frequency-only ≤ LS holds at every SNR, as proved (C3).
- Simulation vs exact formula: within 1.0% / 1.3% / 1.5% (LS / freq / joint), all **below** the formula
  by ≈ 0.05 dB. Investigated: the shift is −0.9 standard errors (sampling noise). Its cause is visible:
  the 2000 test channels have 1.4% more energy than average (1.0144 vs 1), and with fixed noise every
  estimator's NMSE drops slightly. It is not a bug.

**Interpretation (what the plot shows)**
1. Using frequency correlation (LMMSE vs LS) gains **6.4 dB at 0 dB, rising to 11.2 dB at 30 dB**. LS +
   linear interpolation flattens at high SNR: an interpolation error floor (B4), which LMMSE avoids.
2. Adding spatial correlation (joint vs frequency-only) gains **0.97 dB at 0 dB**, falling to 0.01 dB at
   30 dB. The spatial prior matters only when noise dominates. With 16 pilots for 4 taps per antenna
   pair, the data already pin the channel down at high SNR.
3. The oracle uses the true covariance; it is the benchmark a learned covariance can at best reach.

**Next:** Task 4, Experiment M2 (spatial gain vs ρ at 10 dB).

---

## Entry 8: Experiment M2, spatial gain vs ρ (CLAUDE.md Task 4) (28 Nov 2026)

**Files:** `experiments/exp_spatial_gain_vs_rho.py` (about 3 s), `results/exp_spatial_gain_vs_rho.png`,
`results/exp_spatial_gain_vs_rho.json`. New derivation **D5** + test `test_freq_only_nmse_independent_of_rho`.
**62/62 tests pass.**

**What we did**
- SNR = 10 dB; ρ_t = ρ_r = ρ ∈ {0, 0.3, 0.5, 0.7, 0.9}; 10 seeds × 200 channels; 2×2, L = 4, D = 4.
- The same random draws W are used for every ρ, so only the correlation changes between points.
- Gain = 10 log₁₀(NMSE_freq-only / NMSE_joint) computed **per seed** (paired), then mean ± std.
- Exact NMSE (C4) overlaid on a fine ρ grid; exact gains also recorded at 0 dB and 20 dB.
- Plot design: panel (a) shows no ±std band. The seed spread (±0.15 dB) is shared by both estimators,
  and a band there made them look indistinguishable. Panel (b) shows the paired difference, which is
  precise (±0.05 dB).

**Theory:** D1 (gain exactly 0 at ρ = 0), **D5 (new): frequency-only NMSE does not depend on ρ**, since it
treats each antenna pair alone and each pair looks the same for every ρ. So all dependence on ρ comes
from the joint estimator. C3/D2: the gain is never negative.

**Results**

| ρ | freq-only NMSE | joint NMSE | gain (simulated) | gain (exact) | exact gain at 0 dB / 20 dB |
|---|---:|---:|---:|---:|---:|
| 0.0 | −16.34 dB | −16.34 dB | 0.00 ± 0.00 dB | 0.000 dB | 0.00 / 0.00 |
| 0.3 | −16.36 | −16.40 | 0.04 ± 0.01 | 0.048 | 0.13 / 0.01 |
| 0.5 | −16.37 | −16.52 | 0.15 ± 0.02 | 0.160 | 0.41 / 0.02 |
| 0.7 | −16.37 | −16.80 | 0.43 ± 0.03 | 0.436 | 0.96 / 0.08 |
| 0.9 | −16.38 | −17.72 | 1.34 ± 0.05 | 1.341 | 2.22 / 0.45 |

**Checks**
- Gain is exactly 0 at ρ = 0 (D1). CLAUDE.md's expectation "~0 dB at ρ = 0, growing with ρ" is met.
- The exact frequency-only NMSE is −16.318745 dB at all five ρ (D5, to 6 decimals). The simulated
  values drift by ≤ 0.04 dB, which is sampling noise from re-correlating the same draws.
- Simulated gain matches the exact gain within ≤ 0.01 dB at every ρ.

**Interpretation**
1. The spatial gain grows **faster than linearly** with ρ: small up to ρ = 0.5 (≤ 0.15 dB), 0.43 dB at
   0.7, 1.34 dB at 0.9, and the exact curve heads to ~2 dB at ρ = 0.95. Strongly correlated antennas
   carry redundant information that the joint prior exploits.
2. The gain depends strongly on SNR: at ρ = 0.9 it is 2.22 dB at 0 dB but 0.45 dB at 20 dB. This is
   consistent with M1: the spatial prior matters when noise dominates.
3. This is the oracle (true-covariance) gain, i.e. the upper limit that a learned covariance
   (Member 3, stretch task B3) can approach.

**Next:** stretch tasks (see `TODO.md`). Suggested first: 4×4 runtime/memory, full vs
Kronecker-structured LMMSE (needs derivation D4). It is both a CLAUDE.md stretch task and the
proposal's Experiment 6.

---

## Entry 9: Handover to Member 3, following the proposal (28 Nov 2026)

**Decision (user):** "follow the documents". From proposal Sec. 5.2–5.4, 6 and 9:
- Member 3 builds one simple learner (exponential model + method of moments) and runs the
  training-size sweep (Exp. 3).
- Werner's estimator (6) is not planned. The CRB is optional.
- Member 2 provides the tools.

**What we did** (all in `estimators.py`, interfaces only extended, none changed)

| Function | Purpose | Proof |
|---|---|---|
| `kron_approx(R, n, m)` | best A⊗B fit of any covariance, normalised tr(A) = n, Hermitian | C10, C11 |
| `project_psd(X)` | nearest PSD matrix (proposal 5.4 asks for a documented rule) | C13 (new) |
| `ls_at_pilots(y, cfg)` | LS estimates at the pilot subcarriers, (B, \|P\|, Nr, Nt) | B1, B2 |
| `estimate_spatial_factors(H, sigma2=None)` | with `sigma2`: subtract σ²I, project to PSD, normalise (practical training) | C12 (new) |

- Tests: `tests/test_learning_helpers.py` (7 tests). **69/69 pass.**
- Runnable example: `experiments/example_member3_handover.py`.
- New document: `docs/Handover_to_Member3.pdf` (3 pages): what to build, the tools, a code example,
  6 pitfalls, reference numbers.
- Conventions PDF **v1.2**: change note; new Section 6 row "bias correction"; 3 new rows in the Section 7
  function table; Member 3 checklist.
- Derivations PDF v1.5: C12, C13; C10 now points to `main_work`. Section order fixed (C11 and D4 were
  out of order).

**Theory (key point):** E[ĤĤᴴ]/N_t = R_r + σ²I for LS estimates at the **pilots** (C9). So subtracting σ²I
removes the bias (C12). The correction is valid **only at pilot subcarriers**: interpolated estimates
mix several pilots' noise, so their noise variance depends on k.

**Why it is necessary:** the proposal requires a practical (pilot-based) learner, not only oracle
training, and a documented PSD rule. Without the correction the learned correlations are shrunk by
1/(1 + σ²).

**Results** (2×2, L = 4, D = 4, B_train = 50, R_f known, 10 seeds × 200 test channels, NMSE in dB):

| Setting | oracle R | plug-in corrected | plug-in uncorrected | frequency only |
|---|---:|---:|---:|---:|
| 0 dB, ρ = 0.7 | −8.87 | −8.84 | −8.49 | −7.90 |
| 0 dB, ρ = 0.9 | −10.14 | −10.01 | −8.95 | −7.91 |
| −5 dB, ρ = 0.9 | −6.99 | −6.66 | −5.29 | −4.64 |

Spatial-factor error with 2000 channels, 3×2, complex ρ: oracle 0.011; LS uncorrected 0.332 (0 dB),
0.061 (10 dB); LS corrected 0.011–0.014 at all SNRs.

**Reading:** with 50 training channels the corrected plug-in is within 0.03–0.33 dB of the oracle. The
uncorrected one loses up to 1.4 dB at low SNR and high ρ. At 10 dB everything is within 0.01 dB,
because the spatial gain is small there (M1/M2).

**Problems and decisions**
- Bash on Windows turned `\r` and `\a` inside shell here-documents into control characters twice
  (in a plot label and in the conventions source). Both were found and fixed. From now on, text containing
  backslashes is edited with the editor tools or written via script files, not inline shell strings.

**Next:** stretch B4 (4×4 complexity, derivation D4), unless the user decides otherwise.

---

## Entry 10: Stretch tasks B5 (L = 8) and B4 (complexity, full vs Kronecker LMMSE) (28 Nov 2026)

**User decision:** do all optional items in the order B5 → B4 → B6 → B7 → A1 → A2 → A3; keep reports short.

### B5: L = 8 repeat of M1

**What we did:** `exp_mimo_nmse_vs_snr.py` now takes an optional argument L (`python experiments/exp_mimo_nmse_vs_snr.py 8`).
Outputs `results/exp_mimo_nmse_vs_snr_L8.{png,json}`. D = 4 ≤ K/L = 8 still holds (B3).

**Results (L = 8 vs L = 4, NMSE in dB):**

| SNR | LS + interp | freq-only LMMSE | joint oracle | spatial gain (L=8) | spatial gain (L=4) |
|---|---:|---:|---:|---:|---:|
| 0 dB | −1.54 | −7.54 | −8.48 | 0.93 | 0.97 |
| 10 dB | −11.29 | −15.05 | −15.65 | 0.61 | 0.43 |
| 20 dB | −19.41 | −23.64 | −24.05 | 0.41 | 0.08 |
| 30 dB | −22.86 | −33.15 | −33.31 | 0.16 | 0.01 |

Simulation within 2.1% of the exact formulas.

**Reading:**
- More taps (a larger delay spread) means less frequency correlation. LMMSE loses 1.3–2.9 dB vs L = 4,
  and the LS interpolation floor rises to −22.9 dB.
- The spatial gain stays larger at high SNR. With 16 pilots for 8 taps the data are less redundant, so
  the spatial prior still helps. This supports the idea behind B6.

### B4: complexity, full vs Kronecker-structured LMMSE (proposal Experiment 6)

**Theory:** derivations PDF **D4 (now proved)**. ARAᴴ + σ²I = (S_P R_f S_Pᵀ) ⊗ S + σ²I, whose eigenvectors
are U ⊗ V. So the LMMSE needs only a |P|×|P| and an N×N eigen-decomposition plus batched matrix products,
instead of a |P|N×|P|N solve with a KN×KN covariance.

**What we did**
- `estimators.estimate_lmmse_kron(y, cfg, R_f, S, sigma2)`.
- Test `test_kron_lmmse_equals_full_lmmse`: 2×2, 3×2 (non-square, catches index swaps) and 1×1;
  joint and frequency-only; single vector and batch. **72/72 tests pass.**
- `experiments/exp_mimo_complexity.py`: 1×1, 2×2, 4×4, 8×8; 200 channels, 10 dB. Median wall-clock time
  (including building R and A) and tracemalloc peak memory.

**Results (this machine):**

| Array | unknowns | full: time / memory | Kronecker: time / memory | speed-up | memory saving | max rel. difference |
|---|---:|---|---|---:|---:|---:|
| 1×1 | 64 | 0.6 ms / 0.4 MB | 0.7 ms / 0.6 MB | ≈1× | ≈1× | 5e-15 |
| 2×2 | 256 | 3 ms / 2.5 MB | 2 ms / 2.1 MB | ≈2× | 1.2× | 7e-15 |
| 4×4 | 1024 | 61 ms / 28 MB | 5.5 ms / 8.3 MB | ≈11× | 3.4× | 2e-14 |
| 8×8 | 4096 | 1.5 s / 453 MB | 58 ms / 33 MB | ≈26–28× | 13.7× | 5e-14 |

Accuracy is identical by construction (D4); measured NMSE equal to 0.01 dB at every size. Timings vary
by ±10–20% between runs; the JSON has the medians of one run.

**Problem found and fixed:** the first version used 3-operand `np.einsum` without `optimize=True`, which
loops over all index combinations. It was *slower* than the full LMMSE (0.5× at 8×8). We rewrote it with
batched matrix products (`@`), giving the speed-ups above. The memory saving was already there.

**Reading:** the full-covariance LMMSE scales badly with array size (memory grows like (KN)²: 453 MB at
8×8). The Kronecker form makes 8×8 cheap with exactly the same answer. This is the practical argument for
the structured model, beyond accuracy.

**Next:** B6 (spatial gain vs pilot spacing D).

---

## Entry 11: B6, spatial gain vs pilot spacing D (28 Nov 2026)

**Files:** `experiments/exp_spatial_gain_vs_D.py` (about 3 s), `results/exp_spatial_gain_vs_D.{png,json}`.

**What we did:** 2×2, L = 4, ρ = 0.7, D ∈ {2, 4, 8, 16} (the agreed Exp. 2 sweep). Simulated at 10 dB
(10 seeds × 200) with exact values (C4); exact spatial gain also at 0 and 20 dB.

**Why:** M1 showed the spatial gain is small with D = 4. The hypothesis was that the frequency
pilots already pin the channel down, so the spatial prior should matter more when pilots are sparser.

**Results (NMSE in dB at 10 dB; gain = joint over frequency-only):**

| D | pilots | LS + interp | freq-only | joint | gain sim (10 dB) | exact gain 0 / 10 / 20 dB |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 32 | −11.24 | −19.21 | −19.50 | 0.29 ± 0.03 | 0.82 / 0.29 / 0.04 |
| 4 | 16 | −11.40 | −16.37 | −16.80 | 0.43 ± 0.03 | 0.96 / 0.44 / 0.08 |
| 8 | 8 | −10.14 | −13.60 | −14.22 | 0.61 ± 0.01 | 1.06 / 0.60 / 0.15 |
| 16 | 4 | −6.02 | −11.01 | −11.82 | 0.81 ± 0.03 | 1.10 / 0.77 / 0.25 |

**Reading:**
1. The hypothesis holds. The spatial gain grows as pilots get sparser, at every SNR (at 10 dB: 0.29 → 0.81 dB,
   ×2.8). Fewer pilots per tap means each observation carries more weight, so prior knowledge, including
   spatial correlation, is worth more.
2. LMMSE loses about 2.8 dB per doubling of D. That is close to the 3 dB expected from halving the number
   of noisy pilot samples averaged per tap.
3. LS + interp is almost flat from D = 2 to 4, and very slightly better at D = 4. At a pilot LS keeps the
   full noise σ², while interpolated points average two noisy pilots (variance (w² + (1−w)²)σ² < σ²), and
   D = 4 has more interpolated points. At D = 16 the interpolation error and the band edge (k = 49–63 held)
   dominate: −6.0 dB.
4. Practical meaning: exploiting spatial correlation is a way to keep the error down when pilot overhead
   is reduced. This links Member 2's result to Member 1's pilot-spacing study (Exp. 2).

**Next:** B7 (non-separable channel, proposal Exp. 5).

---

## Entry 12: B7, non-separable channel: when does the Kronecker model fail? (proposal Exp. 5) (28 Nov 2026)

**Model (from the proposal: "coupling between path delay and spatial signature", physically interpretable):**
tap l arrives from its own direction, spatial correlation ρ_l = 0.9·e^{j l Δ} at Tx and Rx. Δ = 0 is the
separable model; larger Δ means stronger delay–direction coupling. Derivations PDF **A13** (new): covariance
R_h = Σ p_l (f_l f_lᴴ) ⊗ S_l; per-pair marginal still R_f; per-subcarrier marginal S̄ = Σ p_l S_l; separable
iff all S_l are equal.

**What we did**
- `channel.generate_channel_per_tap` (same random draws as `generate_channel`, so equal taps give identical
  H) and `channel.joint_cov_per_tap`.
- Tests `tests/test_nonseparable.py` (3): reduces to the separable model exactly; sample covariance matches the
  formula (complex, tap-dependent ρ, 40,000 draws); marginals and the separability condition. **75/75 tests pass.**
- `experiments/exp_nonseparable.py`: Δ ∈ {0, π/8, π/4, π/2, 3π/4, π}, 2×2, L = 4, D = 4. Four LMMSEs on
  the same data: true non-separable R (oracle), separable moment-matched R_f ⊗ S̄ (what a Kronecker learner
  converges to), best Frobenius Kronecker fit (`kron_approx`), frequency-only. Exact NMSE at 0 and 10 dB;
  simulation check at 0 dB (within 1.6%).

**Results (NMSE in dB):**

| Δ | approx. error moment / best | 0 dB: oracle | moment | best fit | freq | 10 dB: oracle | moment | best fit | freq |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 / 0.000 | −10.07 | −10.07 | −10.07 | −7.85 | −17.66 | −17.66 | −17.66 | −16.32 |
| π/8 | 0.192 / 0.145 | −10.07 | −9.40 | −9.08 | −7.85 | −17.66 | −16.83 | −15.74 | −16.32 |
| π/4 | 0.333 / 0.250 | −10.07 | −8.55 | −7.60 | −7.85 | −17.66 | −15.96 | −12.07 | −16.32 |
| π/2 | 0.478 / 0.350 | −10.07 | −7.82 | −5.66 | −7.85 | −17.66 | −15.99 | −8.92 | −16.32 |
| 3π/4 | 0.515 / 0.363 | −10.07 | −8.00 | −4.58 | −7.85 | −17.66 | −16.36 | −6.90 | −16.32 |
| π | 0.502 / 0.345 | −10.07 | −8.48 | −4.87 | −7.85 | −17.66 | −16.59 | −5.66 | −16.32 |

**Findings**
1. **The separable model fails gracefully but clearly.** The moment-matched Kronecker LMMSE loses up to 2.25 dB
   (0 dB SNR) and 1.7 dB (10 dB) vs the true covariance. At 10 dB, for Δ = π/4 to π/2 it is **worse than
   ignoring space entirely** (−15.96 vs −16.32 dB): a wrong spatial prior can hurt.
2. **Closest in Frobenius norm ≠ best for estimation.** The best Frobenius fit has a *smaller* covariance error
   (0.35 vs 0.48 at π/2) but is far worse (up to 12 dB loss). We checked why: it distorts the delay profile.
   Implied tap powers at π/2 are (0.872, 0.111, 0.003, 0.013) vs the true (0.644, 0.237, 0.087, 0.032), so
   LMMSE suppresses real taps. The moment-matched model keeps R_f exact (A13 ii). We first guessed the fit
   was not PSD; we checked and it is (min eigenvalue ≈ 0), so that guess was wrong.
3. **The oracle is unaffected by Δ** (identical to 12 digits). This is proved as A13 (v): with D | K the pilot
   DFT columns are orthogonal, the taps decouple, and a per-tap direction is a unitary phase rotation that does
   not change eigenvalues. With non-orthogonal pilots (D = 21) the oracle does change, which confirms the reason.
4. The frequency-only LMMSE is unaffected by Δ, as proved (A13 iv / D5).

**Meaning for the project:** the separable (Kronecker) model is exact only when all paths share one spatial
signature. When delay and direction are coupled, a learner that assumes separability should be checked against
a frequency-only fallback. This defines the "boundary of validity" asked for in proposal Exp. 5.

**Problem:** printing "Δ"/"π" failed on the Windows console (cp1252); the console output now uses ASCII labels.
The plot keeps the symbols.

**Next:** A1 (Werner CRB), then A2, then A3 (only if the papers are available).

---

## Entry 13: Wrap-up: paper extras, citations, study guide, package (28 Nov 2026)

**Paper extras** (details in `paper_reproduction/LOG.md`):
- A1, the Werner & Jansson Cramér–Rao bound (derivations C14), reproduced.
- A2, their covariance-matching estimator (C15), reaches the bound. The paper's one-step update (eq. 44)
  was essential at small N.
- A3, the Savaux discrepancy, is **blocked**: it needs two 2009 conference papers (refs. [70], [75]). No open
  copy was found; ICC'09 is behind IEEE's paywall.

**Citations:** Kay chapter titles and the full Medbo & Schramm title confirmed. The conventions PDF is now
**v1.3** (references only; values unchanged since v1.2). The derivations PDF C14 is updated.

**Study guide:** `docs/Study_Guide.pdf` (6 pages): the story in five sentences, reading order, key equations,
all result plots with "what to say", likely questions with answers and sources, and an 8-slide outline.

**Package:** `D:\New_SDET_New_Final_Member2_Package` is a **copy**; the working project is unchanged.
- `1_code/`: `main_work` + `paper_reproduction`
- `2_documents/`: 4 PDFs + sources + TODO
- `3_study_pack/`: study guide, all plots in order, both logs
- `README.md`

Verified in the copy: 75/75 tests pass; M2 and the Savaux reproduction run unchanged (the cross-folder
imports work). Not included: the reference papers, the ChatGPT export, the Sionna notebooks, CLAUDE.md, and
the obsolete checklist.

**Housekeeping:** `docs/verification_checklist.md` is marked OBSOLETE (kept for history).

**Status:** all Member 2 work is complete. Remaining: group actions (send PDFs, sign-off), the cross-check with
Member 1's code once it exists, git (user's decision), and A3 (blocked).

---

## Entry 14: Project folder reorganised (28 Nov 2026)

**User request:** papers in a papers folder, code in its own folder, run commands in a separate folder, PDFs arranged.

**New layout** (see the root `README.md`; files were moved, nothing was deleted):

| Folder | Contents |
|---|---|
| `papers/` | Savaux, Werner & Jansson, Al-Salih PDFs, TGn doc; `sionna_tutorials/` (2 notebooks) |
| `planning/` | project proposal PDF, ChatGPT planning conversation |
| `code/main_work/`, `code/paper_reproduction/` | the code (kept side by side, so the reproduction scripts still import `../main_work`) |
| `docs/` | 4 PDFs; `sources/` (Markdown); `archive/` (obsolete checklist) |
| `commands/` | `run_tests.bat`, `run_main_experiments.bat`, `run_paper_reproductions.bat`, `build_pdfs.bat` + README |

CLAUDE.md, TODO.md and the new README.md stay at the root (CLAUDE.md must, for the assistant).

**Checks after the move:**
- 75/75 tests pass, run both directly and via `commands/run_tests.bat`.
- M2 and the Savaux reproduction run unchanged; `werner_crb.py` imports the project code across folders.
- `commands/build_pdfs.bat` rebuilds all four PDFs. The study guide's image paths were updated to
  `../../code/main_work/results/`, and it still has 6 pages with all plots.
- The paths in CLAUDE.md (layout section, build command) and TODO.md were updated. Older log entries keep their
  historical paths: read `main_work/...` there as `code/main_work/...`.

**Problem:** the Al-Salih filename contains a Unicode hyphen (U+2010) that the Windows console cannot print. The
move script stopped after moving it. It was made resumable (it skips items already moved) and re-run with UTF-8
output.

**Note:** the package copy `D:\New_SDET_New_Final_Member2_Package` is separate and was not changed by this.

---

## Entry 15: Final study guide (28 Nov 2026)

**User request:** a final study guide: first the papers, then what we did, what we did differently, what is done,
and the theory behind it.

**Output:** `docs/Final_Study_Guide.pdf` (21 pages), source `docs/sources/final_study_guide.md`, added to
`commands/build_pdfs.bat`. Parts: 0 how to use; 1 the papers (Savaux, Werner & Jansson, Loyka, 802.11a/HIPERLAN/2/TGn,
Sionna, Al-Salih as adjacent work, tools, and the proposal papers we did not study in depth); 2 the theory step by step
with proof-item references; 3 what we did with all key numbers and plots; 4 what we did differently, per paper, with no
novelty claims; 5 done / not done table; 6 likely questions.

**Checks:** every number was taken from the result JSONs and LOG entries (not from memory), and the tests were re-run (75 pass).
Two source facts were checked before writing: Al-Salih's abstract (SBL with a pattern-coupled prior, pilot contamination,
Lagrange pilot design), and the TGn document, which computes a correlation matrix **per tap** from each cluster's
angle of arrival and angular spread. That supports the non-separable experiment's model. All pages were inspected; the table
column widths were fixed.

**Honest gaps listed in the guide (Part 5.2):** the cause of Savaux's SNR-axis stretch, Werner curve (8), the spatial-only
LMMSE in Exp. 5, BER, and staggered pilots are not done; Exp. 1–4 belong to Members 1 and 3.

The older `docs/Study_Guide.pdf` (Entry 13) is kept; the final guide supersedes it for study.

**Update (same day):** added Section 5.3, a table of every algorithm we worked on (what it does, what we did, result, status), and the question "What algorithms did you work on?" to Part 6. Now 22 pages.

---

## Entry 16: Handover to Member 1; new proof B6 (28 Nov 2026)

**User request:** a handover for Member 1 (SISO-OFDM, LS + interpolation, frequency LMMSE, pilot spacing; proposal Sec. 9,
Exp. 1 and 2).

**What we did**
- `docs/Handover_to_Member1.pdf` (5 pages; source `docs/sources/handover_member1.md`; added to `commands/build_pdfs.bat`):
  the proposal's asks, the ready functions (SISO = shared code with `Nt = Nr = 1`), a runnable example, reference numbers,
  two findings for Exp. 2, pitfalls, and open coordination items.
- `experiments/example_member1_handover.py` (about 5 s) prints the reference numbers and saves
  `results/member1_reference_numbers.json`: NMSE vs SNR (D = 4), NMSE vs D in {2, 4, 6, 8, 12, 16} at 10 and 20 dB, and the
  exact per-subcarrier error at the band edge. Each value is given as the exact formula and as a simulation (10 seeds x 200).

**Results (SISO, L = 4)**
- D = 4: LS + interp −1.49 / −11.35 / −20.17 / −24.88 dB and oracle LMMSE −7.85 / −16.32 / −26.05 / −36.02 dB at
  0 / 10 / 20 / 30 dB (exact); the simulation is within 0.05 dB. These are identical to the MIMO frequency-only and LS
  exact values (D3).
- NMSE vs D at 10 dB: the LMMSE goes from −19.19 (D = 2) to −10.96 dB (D = 16); LS + interp from −11.19 to −5.98 dB.

**New theory: derivations PDF B6 (proved).** With all K subcarriers used, D | K and |P| = K/D >= L, the pilot DFT columns
are orthogonal (F_P^H F_P = |P| I). The oracle LMMSE then decouples per tap, and its error is the **same on every
subcarrier**: NMSE = sum_l p_l / (1 + |P| p_l SNR), which tends to L D / (K SNR) at high SNR (3 dB per doubling of D).
This explains the ≈ 2.8–3 dB per doubling seen in Entry 11.
- *Band edge:* R_f is circulant (subcarrier 63 neighbours subcarrier 0, because every subcarrier is used), so the LMMSE has no
  band edge in our model. LS + `np.interp` does: at 20 dB, −10.8 dB at k = 63 for D = 4 and −0.6 dB for D = 16, where
  k = 49–63 lie beyond the last pilot. With guard bands (real 802.11a) LMMSE would also have edge effects; this is a model
  limitation that Member 1 should state. With D = 6 or 12 (not dividing 64) the LMMSE error varies by 0.5 and 2 dB.
- *Tests:* `test_freq_lmmse_closed_form_and_flat_per_subcarrier` (7 (L, D) cases x 3 SNRs: the error is flat to 1e-12 and equals
  the formula; LS is worse beyond the last pilot) and `test_freq_lmmse_not_flat_when_D_does_not_divide_K`. **83/83 tests pass.**

**Pitfalls flagged for Member 1:** the NMSE per-realization average is 62% higher for SISO; with L = 8, D = 12 and 16 are not
identifiable (B3); the agreed pilot pattern must not change for the main results (a guard-band study is a labelled variant).

**Copies:** the changed code, results and Derivations PDF were synced to the group repo and to the package. The handover PDF
goes to the package only (internal, like the Member 3 handover).

---

## Entry 17: Review of Members 1 and 3; conventions v1.4 (1 Dec 2026)

**What arrived.** `member1_siso.zip` (Member 1) and `Channel_Gain_Estimation-main.zip` (group folder with Member 3's
`member3/`, Member 3's files added to `code/main_work/`, Member 1's folder, `merged_final.pdf`). Extracted, unchanged, to
`teammates/member1_zip/` and `teammates/group_repo_zip/`. The second zip was made from a teammate's local folder (no GitHub
commit stamp; GitHub still has 2 commits): the teammates' work is not on GitHub.

**Checks (all run here, results identical to what was delivered)**

| Check | Member 1 | Member 3 |
|---|---|---|
| Their tests | 26/26 pass | 89/89 pass (97/97 merged with our latest `main_work`) |
| Same data through their code and ours | agree to 6e-15 | shared files byte-identical to ours (`commands/check_shared_copies.py`) |
| Delivered results re-run | identical (rel. diff ≤ 2e-13) | Exp. 1, 3, 4 identical (abs. diff ≤ 8e-14 dB; timings excluded) |
| Against our exact values | Exp. 1/2 exact values equal our handover reference to every digit | handover numbers reproduced to 0.01 dB; check against exact formulas passes |
| Proposal coverage | Exp. 1, Exp. 2, band edge, learned R_f, BER, Sec. 8.4 checks | Sec. 5.2–5.4, Exp. 1 (learned), Exp. 3, Exp. 4 |

Member 1's channels are identical to `generate_channel` for every seed; its noise is added before dividing by the pilot,
so simulated values differ from ours by ≈ 0.03 dB (same distribution, B1). No wrong result was found.

**Conventions v1.4** (user, 1 Dec: the teammates' parts are done, so their assumptions are recorded as agreed). New
Section 6.1 lists 10 assumptions (σ² known, unit power, L known or ≤ CP, ρ fitted by moments, training SNR = test SNR,
robust-LMMSE baseline, B = 50 / 200, mismatch design, Exp. 2 target, delay-domain sample covariance), each with quoted
support from the papers in `papers/` and the SDET collection (Savaux, Kalyani, Mei, Morelli & Mengali, Sure & Bhuma, Auer &
Karipidis, Yang, Werner & Jansson). New rules: always state B; BER seeds 4000+s; noise-draw note. Member 1's standalone
package accepted (cross-checked). Found: the proposal's DOI for Sure & Bhuma is wrong (printed: 10.1016/j.jestch.2016.09.011).
One real limitation: σ² cannot be estimated from null subcarriers in our model (all 64 used); recorded, not simulated.

**Notes added to the teammates' reports** (in `teammates/group_repo_zip/...`, text only, no code or results changed):
Member 1's guard-band variant keeps DC (53 vs 802.11a's 52); Member 3's "fixed prior" is the standard robust LMMSE; Exp. 4
update strategy not done; seed spread mixes training and test variation; σ² assumed known. Member 3's report PDF predates
these notes (it needs Word to rebuild); `MEMBER3_REPORT.md` is current.

**New:** `commands/check_shared_copies.py` compares any copy of the shared core files with `code/main_work` (exit 1 if
different).

**Paper reproductions (paused at the user's request).** Proposal reading list items 2, 3, 5, 6 were started in parallel:
Morelli & Mengali (figures + JSON written, no README), Mei (partial), Auer & Karipidis and Al-Salih (empty). All unverified;
to be resumed later. PDFs added to `papers/` (Morelli, Auer from the user's SDET collection; Mei downloaded, open access).

**Open (user decisions):** group-repo layout, `merged_final.pdf` (contains old versions of our documents), and how the
teammates' work reaches GitHub.

---

## Entry 18: One project, one convention (1 Dec 2026)

**User request:** the project must be understandable, clean and follow one convention; edit all three members' code.

**What changed**
- Members 1 and 3 now live in `code/` next to `main_work`: `code/member1_siso/` (flattened; tests moved to `tests/`,
  `pytest.ini` added) and `code/member3_learning/` (Member 3's own files only).
- **One shared core.** Member 3's duplicate copies of config/channel/pilots/estimators/metrics and of the six shared test
  files were removed; Member 3 imports `../main_work` (`runner.py`, `pytest.ini`). The integrated copies of Member 3's files
  that the group zip had placed inside `code/main_work` were not taken over: `main_work` holds the core and Member 2 only.
- **One version.** Every result file now records `"version": "conventions v1.4"` (before: v1.1, v1.2 and v1.3 mixed; two
  files had none). All results were regenerated.
- **One layout per member:** `README.md`, code, `tests/`, `results/`, report or log. New `code/main_work/README.md`; Member 3's
  README rewritten for the new layout (the old one described merging copies); Member 1's README commands updated;
  Member 3's current report text is `REPORT.md`.
- **Paths:** Member 3's cross-check finds Member 1 at `../member1_siso`; Member 1's cross-check finds the shared code at
  `../main_work` by default.
- **Convention check** (`commands/check_shared_copies.py`): (1) the shared core exists only in `code/main_work`; (2) Member 1's
  standalone parameter values and seeds equal `config.py`. `run_tests.bat` runs all three test suites and this check;
  `run_main_experiments.bat` runs every experiment of all three members.
- **Clean-up:** extracted teammate copies removed (the original zips are kept in `teammates/`); empty reproduction folders
  removed; the two partial reproductions (Morelli, Mei) carry a `STATUS.md` "paused, not verified"; caches removed.

**Checks after the change:** Member 2: 83/83 tests, all 8 experiments re-run; Member 1: 26/26 tests, all experiments
re-run, cross-check AGREE; Member 3: 14/14 tests, `run_all.py` (3 experiments, verify, cross-check); convention check OK.

---

## Entry 19: One folder per member, named after the member (1 Dec 2026)

**User request:** three folders, each with one member's code, named after the member.

`code/Member1_Diddigi_Srivatsa/` (was `code/member1_siso/`), `code/Member2_Anumay_Rai/` holding `main_work/` and `paper_reproduction/` (was `code/main_work/`,
`code/paper_reproduction/`), `code/Member3_Karedla_Venkata_Satyaprakash/` (was `code/member3_learning/`). Updated: Member 3's import path and `pytest.ini`,
both cross-checks, the two paused reproductions' paths to `papers/`, the convention check, the four command scripts, all
READMEs, CLAUDE.md, TODO.md and the document sources (text and image paths). Older log entries keep their historical paths.

---

## Entry 20: Paper reproductions moved next to the papers (1 Dec 2026)

**User request:** the paper reproductions are not part of Member 2's folder; keep them separately, with the papers.
`code/Member2_Anumay_Rai/paper_reproduction/` moved to `papers/paper_reproduction/` (own README and requirements). Updated: the
scripts' import path to the shared core and their path to the PDFs, `run_paper_reproductions.bat`, the READMEs,
CLAUDE.md, TODO.md and the document sources. Member 2's README and requirements no longer list the reproductions.

---

## Entry 21: Folders named after the idea of each part (1 Dec 2026)

**User request:** folder names with personal names may not give a positive view; name them after the main idea (proposal),
and give the names only in the report. `code/Member1_Diddigi_Srivatsa` -> `code/Part1_Frequency_Correlation_SISO`,
`code/Member2_Anumay_Rai` -> `code/Part2_Spatial_Correlation_MIMO`, `code/Member3_Karedla_Venkata_Satyaprakash` ->
`code/Part3_Covariance_Learning` (the proposal's three parts: frequency correlation, spatial correlation, covariance
learning). README titles and requirements comments no longer carry names. All path references updated (log history kept).
