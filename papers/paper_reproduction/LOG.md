# Work log: paper reproduction (extra validation, Member 2)

**Purpose.** This is *not* the graded project. Here we re-create published figures using the
*same code* as `main_work/` (the scripts import from it). If our curves match the papers', that is
independent evidence that the project code is correct.

Each entry records **what**, **theory**, **why**, **checks/results** and **decisions**, like
`main_work/LOG.md`.

## Planned reproductions

| # | Figure | Setup given in the paper | What it validates |
|---|---|---|---|
| R1 | Savaux & Louët (2017), **Fig. 12**, p. 132 | Nt = Nr = 4; true R_t = R_r with ρ^\|u−v\|, ρ = 0.3; assumed ρ = 0.8; exact MSE eq. (27), bounds eq. (29) | MIMO spatial covariance and LMMSE, including covariance mismatch |
| R2 | Werner & Jansson (2009), **Fig. 3** (and Fig. 2), p. 9 | m = n = 3; [A]_kl = 0.9^\|k−l\| e^{j(k−l)π/4}, [B]_kl = 0.7^\|k−l\| e^{j(k−l)π/3}; p = 6 training symbols, one antenna at a time; SNR 5 dB (Fig. 3) or N = 100 (Fig. 2); 500 trials; normalised root-MSE eq. (72) | Learning spatial covariance factors from training data (input to Member 3) |

For R2 we reproduce estimators (1) unstructured ML, (3) unstructured high-SNR and (5) Trans./Rec.,
and (2)/(4) if time allows. Estimator (6) and the Cramér–Rao bound need long derivations; leaving them
out was *proposed* by Claude but **not yet decided by the user** (see R2).

**Notation warning for R2.** Werner & Jansson write Cov(vec H) = A ⊗ B, so their transmit factor A
equals **our R_tᵀ**. Their estimator Ã = (1/N) Σ Ĥᵀ Ĥ* therefore estimates our R_tᵀ. It is correct
in their notation; in ours we use R̂_t = mean(H^H H)/Nr.

---

## R1: Savaux & Louët (2017), Fig. 12 (28 Nov 2026)

**Files** (`savaux_fig12/`): `reproduce_fig12.py` (run: `python reproduce_fig12.py`),
`fig12_reproduced.png`, `fig12_side_by_side.png` (paper vs ours), `fig12_results.json`.

**What we did**
- Rebuilt the paper's setup: one subcarrier, Nt = Nr = 4, spatial correlation ρ^|u−v| at both ends,
  true ρ = 0.3, receiver assumes ρ̂ = 0.8. Pilots are orthogonal and equal-power
  (X = √P·I, one antenna at a time, so X Xᴴ = P I). MSE = E‖ĥ − h‖², not normalised.
- Computed the paper's **exact MSE, eq. (27)** and **lower/upper bounds, eq. (29)**.
- Ran a **Monte Carlo simulation with our project code**: `generate_channel`, `stack_h`, `joint_cov`
  and `estimate_lmmse` from `main_work/`, with 20,000 channels per SNR point.
- Read the published curve's values from the figure (page rendered at 400 dpi) to compare numbers.

**Theory**
- With a wrong covariance R̂, the LMMSE filter is W = R̂Aᴴ(AR̂Aᴴ + σ²I)⁻¹, and its error is
  e = (WA − I)h + Wn. So MSE = tr((WA − I) R (WA − I)ᴴ) + σ² tr(WWᴴ). With AᴴA = P·I this becomes
  the paper's eq. (27):
  ε̃ = (P/σ²) tr((R̂⁻¹ + (P/σ²)I)⁻²) + tr(D R D), with D = (I + (P/σ²)R̂)⁻¹.
  The first term is the **noise that passes through the filter**; the second is the
  **bias from smoothing with the wrong correlation**.
- R and R̂ have different eigenvectors, so eq. (27) has no simpler closed form. The paper bounds it
  with Von Neumann's trace inequality (Theorem 1, eq. 28), giving eq. (29).
- With the true covariance (ρ̂ = ρ), the LMMSE is the **MMSE**, the lowest MSE *any* estimator
  can reach: ε = Σ λᵢ / (1 + (P/σ²)λᵢ) (eq. 26).

**Why it is necessary**
- It checks our spatial covariance (`exp_corr`, `joint_cov`), channel generator and LMMSE against
  a published result. It is also the basis for our covariance-mismatch experiment: it shows how
  much a wrong spatial correlation costs.

**Checks and results**

| Check | Result |
|---|---|
| Our eq. (27) vs a direct matrix calculation of the MSE | agree to 5×10⁻¹⁴ (identical) |
| Monte Carlo with our code vs eq. (27) | agree within **0.4%** at every SNR |
| lower ≤ exact ≤ upper (eq. 29) | holds at every SNR |
| Lower bound ≈ exact, as the paper says | yes: 9.25 vs 9.32 at 0 dB, equal at 30 dB |
| Paper's numbers at 0–5 dB | match: exact 9.17 vs our 9.32; upper 14.2 vs 14.25 |
| Paper's numbers at 10–30 dB | **paper is lower**, by a factor of 1.18 (10 dB) up to 1.85 (25–30 dB) |

**The discrepancy, and why the published curve cannot be correct for the stated setup**

| P/σ² | paper (mismatched, read from figure) | lowest possible MSE (matched MMSE) |
|---|---|---|
| 20 dB | 0.18 | 0.158 |
| 25 dB | **0.039** | 0.050 |
| 30 dB | **0.010** | 0.016 |

At 25 and 30 dB the paper's curve for the *mismatched* estimator is below the MSE of the
*optimal* estimator, which is impossible. The minimum possible MSE is Σ λᵢ/(1 + sλᵢ), which is just
below N/s and approaches it at high SNR (proof: `docs/Derivations_and_Proofs.pdf`, C6). At 30 dB that is
0.0160 (N/s = 16/1000 = 0.016), and the paper shows 0.010.
So the published figure must use an SNR or MSE normalisation that the paper does not state.

We tested the simple explanations: swapped ρ and ρ̂, noise term only, bias term only, pilot energy
summed over antennas, and an SNR offset. **None fits all points.** Our code follows the paper's own
equations (27) and (29) exactly, and our simulation agrees with them.

**Conclusion.** Reproduced: the equations, the bounds, the qualitative behaviour (lower bound ≈ exact,
upper bound loose, mismatch costs most at medium SNR) and the low-SNR values. Not reproduced:
the published values above 10 dB, which are physically impossible for the setup as stated. We report
this openly and do not tune anything to make the curves match.

**Problems and decisions**
- Paper values were read from the figure (about ±5% reading error). The discrepancy (up to ×1.85) is
  far larger than that.
- Because ρ is real here, R_tᵀ = R_t, so this figure cannot detect transpose errors. That is covered
  by the complex-ρ unit test in `main_work/`, and by R2 below.

**Addendum (28 Nov, TODO A3): the discrepancy is explained by a stretched SNR axis**

1. Re-read Savaux's setup (p. 131): "pilots equi-powered, X̃ₘX̃ₘᴴ = 𝒫I", which is exactly what we implemented.
2. A key observation: at 30 dB the paper's *upper-bound* curve (0.0129) is below the noise term of its own
   bound (≈ 0.0155). No choice of correlation values can do that; only a different effective SNR can.
3. For each published point we solved for the SNR scaling c that makes the paper's formula hit it, separately
   for the exact curve and the upper bound. **Both curves need the same c at every SNR** (agreement within
   ≈ 0.1 dB), and c grows with SNR: +0.2 dB at 0 dB, +1.0 dB at 10 dB, +1.8 dB at 20 dB, +2.4 dB at 30 dB.
4. One parameter, s_eff = s^α (a stretched SNR axis), fitted to all 14 published points: **α = 1.087**
   (the label "30 dB" corresponds to 32.6 dB). With it, the paper's own eqs. (27) and (29) reproduce **all 14
   points within 4.1%**, inside the ±5% reading error. Without it, the deviation is up to 127%. The plot now
   shows this corrected curve (pink, dash-dot).

**Conclusion:** Savaux's equations are correct, and so is our code. The published Fig. 12 is those equations
plotted on an SNR axis stretched by about 8.7%. *Why* the axis is stretched (a code or plotting detail)
cannot be determined without the authors' code or refs. [70]/[75]. That last step stays open, but the
discrepancy itself is explained. A power law is assumed for the axis mapping: it fits within reading error
and is the simplest form consistent with a 0 shift at 0 dB, but it is a model, not the authors' confirmed
procedure.

---

## R2: Werner & Jansson (2009), Figs. 3 and 2 (28 Nov 2026)

**Files** (`werner_fig3/`): `reproduce_werner.py` (run: `python reproduce_werner.py`, about 15 s),
`fig3_reproduced.png`, `fig2_reproduced.png`, `fig3_side_by_side.png`, `fig2_side_by_side.png`,
`werner_results.json`.

**What we did**
- Rebuilt the paper's setup (Sec. 8.1): m = n = 3 antennas; complex exponential correlation
  [A]_kl = 0.9^|k−l| e^{j(k−l)π/4} (Tx), [B]_kl = 0.7^|k−l| e^{j(k−l)π/3} (Rx); N training blocks,
  each with p = 6 training symbols X = α[I I] (one antenna at a time); noise variance 1; SNR = α²;
  500 Monte Carlo trials; error metric = normalised root-MSE, eq. (72).
- Training channels are drawn with **our `generate_channel`**, translated into Werner's notation:
  their Cov(vec H) = A ⊗ B, ours is R_tᵀ ⊗ R_r, so **R_r = B and R_t = Aᵀ**. The script asserts
  that our `joint_cov` then equals A ⊗ B exactly.
- Reproduced 5 of the paper's 8 curves:

| # | Estimator | Formula | Uses Kronecker structure? | Corrects for noise? |
|---|---|---|---|---|
| 1 | Unstructured ML | eq. (15): Ψ†R̂Ψ†* − σ̂²(ΨᴴΨ)⁻¹ | no | yes |
| 2 | Structured | best A⊗B fit to (1), eqs. (16)–(17) | yes | yes |
| 3 | Unstructured high-SNR | eq. (13): sample covariance of LS channel estimates | no | no |
| 4 | Structured high-SNR | best A⊗B fit to (3) | yes | no |
| 5 | Trans./Rec. | eq. (73): Ã = mean ĤᵀĤ*, B̃ = mean ĤĤ*, normalised | yes | no |

  Not reproduced (yet): (6) the paper's covariance-matching method, (7) the Cramér–Rao bound and
  (8) its asymptotic variance. They need long derivations (Sections 4–5). Leaving them out was
  Claude's proposal, not an agreed decision; it is still the user's call.

**Theory**
- Each training block gives y_t = Ψ vec(H_t) + e_t with Ψ = Xᵀ ⊗ I. The sample covariance R̂ of
  y_t is all the information there is (eq. 11).
- *Noise bias.* Estimators 3–5 treat the LS channel estimates Ĥ_t as if they were the true channels.
  But E[vec(Ĥ)vec(Ĥ)ᴴ] = R_H + σ²(ΨᴴΨ)⁻¹, so they overestimate the diagonal. Estimator 1 subtracts
  this using a noise-variance estimate taken from the part of y that Ψ cannot explain (eq. 15).
- *Kronecker structure.* A full 9×9 Hermitian covariance has 81 real unknowns; A ⊗ B has about
  2 × 9 = 18 (minus 1 for the scale ambiguity). Fewer unknowns means less estimation error from
  the same data. The best Frobenius-norm fit of A ⊗ B (eq. 17) is found by rearranging the matrix
  so that A ⊗ B becomes rank one (vec A · vec Bᵀ) and keeping the largest singular value
  (Van Loan–Pitsianis method).

**Why it is necessary**
- Estimator 5 (Trans./Rec.) is exactly the spatial-factor estimate we will hand to Member 3
  (`estimate_spatial_factors`). This reproduction shows, from a published source, its two
  properties: it benefits from the Kronecker structure, and it has a **noise-bias floor**.
- The paper uses **complex** correlation, so it is a real test of our transpose convention.

**Checks and results** (paper values read from the figures by eye, about ±10%)

| Point | Estimator | Paper | Ours |
|---|---|---|---|
| Fig. 2, −8 dB | Unstruct. / Struct. | ≈ 0.60 / 0.36 | 0.584 / 0.351 |
| Fig. 2, −6 dB | HSNR / Unstruct. / Struct. | ≈ 1.0 / 0.43 / 0.27 | 1.02 / 0.42 / 0.268 |
| Fig. 2, 0 dB | Unstruct. / Struct. | ≈ 0.21 / 0.17 | 0.21 / 0.17 |
| Fig. 2, ≥ 10 dB | all five | ≈ 0.13–0.15 | 0.13–0.15 |
| Fig. 3, N ≈ 6 | all five | ≈ 0.55–0.65 | 0.54–0.66 |
| Fig. 3, large N | Trans./Rec. / HSNR / Unstruct. / Struct. | ≈ 0.11 / 0.095 / 0.06 / 0.055 | 0.115 / 0.09–0.10 / 0.066 / 0.060 |

The paper's qualitative claims are all reproduced:
- Structured (2) beats unstructured (1) at every N and SNR. Imposing the Kronecker structure helps.
- The biased estimators (3–5) are as good as (1) for small N, but stop improving for large N
  (floor ≈ 0.09–0.12 at 5 dB SNR), because their noise bias does not shrink with more data.
- At low SNR the bias dominates: at −6 dB estimators 3–5 have error ≈ 1.0 vs 0.27 for (2).
- At high SNR all estimators converge (≈ 0.14 at N = 100), limited by the number of blocks.

**Transpose check (deliberately wrong mapping).** With the wrong mapping R_t = A instead of Aᵀ
(N = 600, SNR = 20 dB), the error of every estimator jumps from **0.054–0.059 to 1.24–1.25**.
So the match with the paper depends on our Kronecker ordering being correct, which confirms the
ordering for complex correlation from a published source.

**Consequences for the main project**
1. `estimate_spatial_factors` (= estimator 5) is fine with oracle (true) channels. With **noisy LS
   estimates** it has a bias floor, so Member 3's practical learner should subtract the noise term
   (as estimator 1 does) or at least report this limitation.
2. The Kronecker-approximation step (eq. 17) is a cheap, useful tool for Member 3 (fitting A ⊗ B to
   any covariance estimate). It is implemented here as `kron_approx`, and can be moved to
   `main_work/` if Member 3 wants it.
3. Notation: Werner's A ↔ our R_tᵀ (also noted in the conventions PDF, Section 2.1).

**Problems and decisions**
- Fig. 3's x-axis goes up to N ≈ 700; we used 13 points from N = 6 to 600 (log-spaced).
- Paper values were read by eye from the figures. The agreement is within that reading error at
  every point compared.

---

## R2b: Werner & Jansson Cramér–Rao bound (TODO A1) (28 Nov 2026)

**Files:** `werner_fig3/werner_crb.py` (new); `reproduce_werner.py` now draws the CRB in Figs. 2–3;
`werner_results.json` has the CRB values.

**What we did:** instead of transcribing the paper's Theorem 1 notation (rearrangement matrices P_A, P_B, Γ₀),
we computed the bound from first principles:
- Slepian–Bangs Fisher information for x_t = vec(Y_t) ~ CN(0, R₀), R₀ = Ψ(A⊗B)Ψᴴ + σ²I.
- 19 real unknowns: Hermitian A (9), Hermitian B (9), σ² (1). That is "Hermitian only", as in the Fig. 2–3 captions.
- The singular Fisher matrix is handled with the pseudo-inverse for the identifiable R_H = A⊗B.

Theory: derivations PDF **C14**. Agreement with the paper's own CRB curve therefore checks both their bound
and ours.

**Checks**
- Fisher matrix: exactly 1 null direction (the scale ambiguity); ‖J·null‖ = 5×10⁻¹⁴, so R_H does not change
  along it and the pseudo-inverse bound is valid.
- Values vs the paper's "7. CRB" curve (read from the figures):

| Point | paper | ours |
|---|---|---|
| Fig. 3, N ≈ 6 | ≈ 0.52–0.55 | 0.533 |
| Fig. 3, N ≈ 700 | ≈ 0.045–0.05 | 0.049 |
| Fig. 2, −8 dB | ≈ 0.35–0.37 | 0.343 |
| Fig. 2, 0 dB | ≈ 0.165 | 0.162 |
| Fig. 2, 20 dB | ≈ 0.095 | 0.094 |

- Every simulated estimator lies above the bound (smallest ratio estimator/CRB = 1.01). The structured
  estimator (2) touches it at low SNR, as in the paper.
- Note: the CRB is a bound for *unbiased* estimators. Estimators 3–5 are biased, so the bound does not formally
  apply to them, but they are above it here anyway.

**Result:** the CRB curve is reproduced. Figs. 2–3 now have 6 of the paper's 8 curves (missing: (6) the
covariance-matching estimator and (8) its asymptotic variance).

**Use for the project:** a "best achievable" reference for Member 3's training-size experiment. It applies
directly when Member 3 learns the Kronecker factors from training data with known pilots.

---

## R2c: Werner & Jansson estimator (6), covariance matching (TODO A2) (28 Nov 2026)

**Files:** `werner_fig3/werner_cm.py` (new); `reproduce_werner.py` now runs all six estimators plus the CRB
(about 7 min); figures, side-by-side comparisons and `werner_results.json` are updated. **Reproduction only.**
Per the proposal (Sec. 5.3) this is not the project's learner.

**What we did:** implemented Sec. 5–6 of the paper (derivations PDF **C15**):
- weighted least-squares fit of R̂ with weight Q ≈ R₀⁻¹ (σ² concentrated out), giving the unconstrained Φ̂ and Ω;
- a weighted rank-one fit Φ ≈ abᵀ by **one Gauss–Newton step (eq. 44)**;
- two passes: Q = I, then Q from eq. (55).

**Problem found and fixed (important lesson)**

Our first version iterated the weighted rank-one fit to convergence instead of taking one step. Theorem 2 says
both are asymptotically equivalent, so it looked like a safe simplification. It was not at small N.
We located the cause step by step (N = 20, 200 trials):

| Variant | nrmse (CRB 0.292) |
|---|---|
| pass 1, unweighted SVD | 0.332 |
| pass 2, weighted fit iterated to convergence | **0.443** (over-fits the noisy Ω) |
| estimator (2) for comparison | 0.338 |
| **pass 2, one Gauss–Newton step (paper's eq. 44)** | **0.303** |

We also ruled out the noise-variance estimate: pass-1 σ² is ≈ 1 in every trial. We then switched to the
paper's exact eq. (44).

**Results**
- Estimator (6) lies on the CRB across both figures, as in the paper:
  - Fig. 3: 0.555 (N = 6), 0.303 (N = 19), 0.053 (N = 600) vs CRB 0.533 / ≈0.30 / 0.053.
  - Fig. 2: 0.351 at −8 dB, 0.165 at 0 dB, 0.099 at 20 dB vs CRB 0.343 / 0.162 / 0.094; paper ≈ 0.095 at 20 dB.
- Smallest ratio estimator/CRB over all points: 0.992 (Fig. 3), 0.984 (Fig. 2). Values 1–2% below the bound
  are within the Monte Carlo uncertainty of 500 trials (about ±2% on these values). The CRB is also an
  asymptotic bound for unbiased estimators.
- Figs. 2–3 now contain **7 of the paper's 8 curves**; only (8), the asymptotic variance of the structured
  estimate, is not drawn.

**Meaning:** our implementation of the paper's method reaches its theoretical optimum, which independently
confirms (i) the CRB computation (R2b), (ii) the channel generator with complex correlation, and (iii) the
Kronecker conventions. For Member 3: this optimal learner exists and works, but the proposal asks for one
simple method first. It is kept here as a reference point, not as the project's learner.

---

## R3: Morelli & Mengali (2001), Figs. 2, 7, 8 (1 Dec 2026)

**Files** (`morelli_mengali_2001/`): `reproduce_morelli.py` (about 45 s), `fig{2,7,8}_reproduced.png`,
`fig{2,7,8}_side_by_side.png`, `morelli_results.json`, `README.md`.

**How it was made.** Started by a helper agent (proposal reading list, item 2), paused, then reviewed line by line,
run and checked here against the paper (setup in Sec. V-A, eqs. 44, 46–50; figures on pp. 3070–3071).

**What we did.** Paper's system exactly: N = 2048, 1801 used subcarriers, L = 40 taps with power exp(−k/10), 151 or 76
comb pilots (eqs. 46–47), SNR = 1/σ² with unit signal energy; Fig. 2: N = 512, L = 20, 28 pilots, 10 dB. Four linear
estimators: MLE, MMSEE, RRE (linear interpolation, eq. 48), LE (sinc interpolation, eqs. 49–50). For each: exact error,
the paper's closed forms (30)/(31)/(35)/(36), Monte Carlo.

**Theory.** Every estimator is Ĥ = W Z, so its error covariance is (WB − G) C_h (WB − G)ᴴ + σ² W Wᴴ (derivations PDF C4).
MLE ignores the prior; MMSEE adds σ² C_h⁻¹ (diagonal, so no matrix inverse is formed); interpolators have an error floor
when the pilot spacing is too wide for the channel's delay spread.

**Checks and results**

| Check | Result |
|---|---|
| Paper's closed forms vs our generic formula | equal to 1e-13 |
| Project's `linear_estimator_mse` vs our formula | equal to 1e-13 |
| Monte Carlo vs exact | ≤ 0.7 % (Figs. 7–8), ≤ 1.8 % per subcarrier (Fig. 2) |
| Fig. 7 vs paper (largest difference) | MLE 0.15, MMSEE 0.14, RRE 0.46, LE 0.24 dB |
| Fig. 8 vs paper | MLE 0.27, MMSEE 0.29, RRE 0.52, LE 0.25 dB |
| LE loss vs MLE (paper text: ≈ 6 dB / 3 dB) | 5.9 / 3.0 dB |
| Fig. 2 | shape and levels reproduced (MLE peak 0.126 vs 0.124; middle 0.0645 vs 0.064; MMSEE peak 0.082 vs 0.081) |

**Discrepancy (reported, not tuned away).** Fig. 8's RRE floor is 10–12 % below the paper's at high SNR; the floor is
pure interpolation error and would match with L ≈ 44, so it is sensitive to unstated model details.

**Finding.** Fig. 2 matches only with the power profile as written in Sec. IV (not normalised, total 9.09); Figs. 7–8 use
the normalised profile of Sec. V. Both variants are drawn in `fig2_reproduced.png`.

**Meaning for the project.** Confirms, on a published system, the estimator ranking Part 1 reports, the growth of the
interpolation floor with sparser pilots, the band-edge error peaks with a finite used band (Part 1's guard-band variant),
and our exact error formula.

---

## R4: Mei et al. (2021), Figs. 4, 9, 13 (1 Dec 2026)

**Files** (`mei_2021/`): `reproduce_mei.py` (about 2.5 min), `fig{4,9,13}_reproduced.png`, `fig{4,9,13}_side_by_side.png`,
`mei_results.json`, `README.md`.

**How it was made.** Started by a helper agent (proposal reading list, item 5), paused, then reviewed line by line, run
and checked here against the paper (Sec. 3.1.2 eq. 8, Sec. 5.3 eq. 23, Sec. 6, Tables 1–2, Figs. 4, 9, 13).

**What we did.** Paper's system: 512-point FFT, 408 used subcarriers, CP 128, block pilot, ITU-R Office B / Ped. A /
Ped. B at random, 100 channels × 100 noise draws per SNR. Estimators: LS, LMMSE with a robust CCF (uniform profile),
LMMSE with the exact CCF, and the paper's CCF selection (simplified comparison, eq. 23) with different candidate sets.

**Theory.** The selection compares candidates by how well each predicts one half of the pilots from the other half; the
fuzzy bound (eqs. 17–20) is the smallest MSE difference the comparison resolves with probability 1 − ε₀.

**Corrections made to the paused version (both from the paper's text, not fitted):**
1. Robust CCF: eq. (8) is "the FFT of a uniform PDP", i.e. a discrete profile with one tap per sample. The helper's
   continuous profile was 1.5–2.1 dB worse than Fig. 9; the discrete one is within 0.12 dB.
2. The self-check of eq. (17) integrated to infinity and missed the peak of the chi-square density (gap 0.32); with the
   integration limited to where the density lives the gap is 4e-15.

**Checks and results**

| Check | Result |
|---|---|
| Monte Carlo vs exact (fixed linear estimators) | within 0.1–2.5 % |
| Fig. 4 | B(165) = 0.0999 vs 0.099; all digitised points on the curve |
| Fig. 9 | LS, robust and exact-CCF LMMSE within 0.05–0.2 dB; complete-set selection within 0.1 dB; incomplete-set selection within 0.15 dB from 2 dB up (+0.9 dB at 0 dB) |
| Fig. 13 | τ_max = CP within 0.12 dB; selection within 0.4 dB up to 18 dB; τ_max = CP/4 and CP/16 differ (up to 4.3 / 1.5 dB) |

**Open (reported, not fitted).** The timing-error range for Fig. 13 is not stated; a scan over {0..k} shows no single
range matching all three robust curves (CP and CP/4 need k ≤ 8, CP/16 needs k = 9). **Finding:** Fig. 4 matches
κ = K, not the κ = 2K stated below eq. (17).

**Meaning for the project.** Choosing the covariance from data comes within 0.1 dB of the exact CCF (supports Part 3's
idea); the robust uniform-profile LMMSE (Part 3's baseline) is far worse; a too-narrow assumed delay range gives an
error floor (covariance mismatch, as in Part 3).
