# Member 1: SISO-OFDM Channel Estimation. Frequency-Domain Theory and Results

MIMO-OFDM covariance-learning project, Member 1 (frequency domain and pilot design). Conventions v1.4.

This report covers everything assigned to Member 1 in the proposal (Sec. 9): the tap-to-frequency-response model, LS with interpolation, the oracle frequency LMMSE, the pilot-spacing sweep (Experiments 1 and 2), the band-edge analysis, the implementation checks of Sec. 8.4, and the frequency-domain theory. All of it is built in this package (`siso_ofdm.py`) without using Member 2's code; Section 9 shows that it agrees with Member 2's code on identical data. Oracle = LMMSE with the true covariance, a benchmark and not a practical receiver. NMSE = total error / total channel energy (ratio of means, conventions v1.1).

## 1. What was assigned and where it is

| Proposal item (Member 1) | Where |
|---|---|
| OFDM tap-to-CFR model | `gen_taps`, `taps_to_cfr`, `freq_cov` in siso_ofdm.py (Section 2) |
| LS and interpolation | `ls_at_pilots`, `interp_matrix`, `ls_interp` (Section 3) |
| Oracle frequency LMMSE | `lmmse_filter`, `lmmse` (Section 3), exact error and closed form (Section 4) |
| Experiment 1: NMSE vs SNR, LS vs oracle vs learned LMMSE; optional per-subcarrier NMSE and BER | Section 6 and 7, `run_experiments.py exp1`, `band` |
| Experiment 2: NMSE vs D, pilot overhead, largest D for a pre-declared target, band-edge plots | Section 8 and 9, `exp2`, `band` |
| Learned-R_f curve (with Member 3) | stand-in learners in Section 5, Experiment 1b |
| Sec. 8.4 implementation checks, config/seed/version saved per run | `test_siso_ofdm.py` (26 tests), JSON files in results/ |
| Cross-check of another member's code (Sec. 9.1) | `crosscheck_member2.py`, Section 10 |

## 2. Model

K = 64 subcarriers, all used. L = 4 taps (8 in the second case), independent g_l ~ CN(0, p_l) with p_l proportional to exp(-l T_s / tau), T_s = tau = 50 ns, sum p_l = 1. For L = 4 the tap powers are (0.644, 0.237, 0.087, 0.032) and the actual rms delay spread is 39.3 ns (the 50 ns figure is the decay constant). The frequency response is H[k] = sum_l g_l exp(-j 2 pi k l / K), computed as a zero-padded FFT along the tap axis. It has covariance R_f = F diag(p) F^H with F[k,l] = exp(-j 2 pi k l / K) and unit diagonal, so E|H[k]|^2 = 1. The system is simulated in the frequency domain (Y[k] = H[k] X[k] + W[k], no IFFT or cyclic prefix). Pilots are on a comb k = 0, D, 2D, ..., with the unit-modulus symbol (1+j)/sqrt(2); noise is CN(0, sigma^2) and SNR = 1/sigma^2 per subcarrier. SNR grid 0 to 30 dB in 5 dB steps, 10 seeds x 200 test channels. Seeds: test channels s, test noise 2000+s (one draw reused at every SNR and for every estimator), training channels 1000+s, training noise 3000+s, BER data and noise 4000+s (added for the BER check).

## 3. Estimators

- **LS + linear interpolation** (agreed baseline): LS at the pilots is Y/X; real and imaginary parts are interpolated linearly (np.interp); the last pilot value is held beyond the last pilot.
- **Oracle LMMSE**: h_hat = R_f S_P^T (S_P R_f S_P^T + sigma^2 I)^-1 y_p, computed with np.linalg.solve (no explicit inverse).
- **Learned-R_f LMMSE**: the same filter with an estimated covariance (Section 5).
- **Variant (not the agreed rule)**: LS with periodic interpolation, which places a copy of the first pilot at k = K. It is valid only because all 64 subcarriers are used and the response is periodic.

## 4. Theory

**4.1 Exact error of any linear estimator.** For h_hat = W y_p the error covariance is C_e = (WA - I) R (WA - I)^H + sigma^2 W W^H with A = S_P, so NMSE = tr(C_e)/tr(R) and the per-subcarrier NMSE is diag(C_e)[k]/R[k,k]. LS + interpolation is linear (W = M, the K x |P| interpolation matrix), so its exact error is available too. Simulations agree with these formulas within 1.1 %.

**4.2 Closed form of the oracle LMMSE NMSE.** *Claim.* If D divides K, |P| = K/D >= L and sum p_l = 1, then NMSE_LMMSE = sum_l p_l / (1 + |P| p_l SNR).

*Proof.* The pilot frequencies are mD, so F_P[m,l] = exp(-j 2 pi m l / |P|). For 0 <= l, l' < L <= |P|, (F_P^H F_P)[l,l'] = sum_m exp(j 2 pi m (l-l')/|P|) = |P| delta_{ll'} (a geometric sum of a |P|-th root of unity different from 1 vanishes). Hence y_p = F_P g + n has orthogonal columns. Put z = F_P^H y_p / |P| = g + n' with n' ~ CN(0, (sigma^2/|P|) I); the part of y_p orthogonal to the columns of F_P is pure noise independent of g and carries no information. The problem therefore splits into L independent scalar Gaussian problems, g_l ~ CN(0, p_l) observed in noise of variance sigma^2/|P|, whose MMSE is p_l (sigma^2/|P|) / (p_l + sigma^2/|P|) = p_l / (1 + |P| p_l / sigma^2). Since h = F g and F^H F = K I (L <= K), the error energy is K times the sum of these MMSEs and E||h||^2 = K sum p_l, which gives the claim. QED

*Consequences.* (i) The LMMSE is a Wiener shrinkage per tap, g_hat_l = p_l / (p_l + sigma^2/|P|) z_l: weak taps are suppressed, which is why LMMSE removes so much noise. (ii) At high SNR the NMSE tends to L/(|P| SNR) = L D / (K SNR): each doubling of D costs 3 dB. (iii) Learning R_f means learning only L tap powers. (iv) Checked: the formula equals the matrix formula to 1e-8 for every (L, D) with D | K at 0, 10, 20 and 30 dB; for D = 6 and 12 (not dividing 64) the columns are not orthogonal and it does not hold (both are tests).

**4.3 The LMMSE has no band edge in this model.** In the setting of 4.2, C_e = F diag(m_l) F^H with m_l the per-tap MMSE and |F[k,l]| = 1, so every diagonal entry equals sum m_l: the error is the same on every subcarrier. This is a property of the model (all 64 subcarriers used, so R_f is circulant and subcarrier 63 neighbours subcarrier 0), not of real 802.11a, which uses 52 of 64.

**4.4 The band edge of LS + hold.** For k beyond the last pilot k_last the estimate is H[k_last] + n, so the error is exactly E|H[k] - H[k_last]|^2 + sigma^2 = 2 (1 - Re R_f[k, k_last]) + sigma^2. It grows with the distance from the last pilot (tested to 1e-9 against the matrix formula for D = 4 and D = 16).

**4.5 Identifiability.** The L taps are recoverable from noiseless pilots iff |P| >= L: F_P is a Vandermonde matrix with distinct nodes, so it has full column rank exactly when |P| >= L (tested against numerical rank for D up to 32).

## 5. Learning the frequency covariance (stand-ins for Member 3's learner)

Each learner states its training source. All return a K x K matrix with trace K.

- **Sample covariance** of training channel vectors (true_channels).
- **Tap powers from true channels** (true_channels): g = F^H h / K, p_l = mean |g_l|^2, R_f = F diag(p) F^H.
- **Tap powers from noisy pilots only** (ls_estimates): the pilot LS sample covariance has expectation F_P diag(p) F_P^H + sigma^2 I. Subtract sigma^2 I (valid because the noise at the pilots is exactly i.i.d. CN(0, sigma^2)), solve the linear problem in p by non-negative least squares, normalise sum p = 1. It assumes L is known.
- **Naive learner** (kept as a counter-example): the sample covariance of LS + interpolated estimates, used as if they were channels.

## 6. Experiment 1: NMSE versus SNR (L = 4, D = 4, 16 pilots)

**Experiment 1: NMSE in dB, simulated mean (exact in brackets)**

| SNR (dB) | LS + interp. | Oracle LMMSE | LMMSE, R_f learned from pilots | LS, periodic variant |
|---|---|---|---|---|
| 0 | -1.46 (-1.49) | -7.90 (-7.85) | -7.88 | -1.61 |
| 5 | -6.43 (-6.46) | -11.86 (-11.82) | -11.85 | -6.60 |
| 10 | -11.32 (-11.35) | -16.35 (-16.32) | -16.34 | -11.56 |
| 15 | -16.01 (-16.04) | -21.15 (-21.12) | -21.15 | -16.46 |
| 20 | -20.14 (-20.17) | -26.08 (-26.05) | -26.08 | -21.14 |
| 25 | -23.18 (-23.21) | -31.06 (-31.03) | -31.06 | -25.26 |
| 30 | -24.87 (-24.88) | -36.05 (-36.02) | -36.05 | -28.27 |


Findings.
1. LMMSE beats LS + interpolation by 5 to 11 dB. LS flattens at high SNR because of interpolation error between pilots and the band edge (Section 10); the periodic variant removes the band-edge part (3.4 dB at 30 dB SNR) but not the floor.
2. All simulated curves are within 1.1 % of the exact formulas, so simulator and theory check each other.
3. With B = 200 the learned estimators are indistinguishable from the oracle: the gap is at most 0.013 dB (at 0 dB SNR) and at most 0.001 dB from 20 dB upwards. The structured learner estimates only four numbers and knows L, so this should not be generalised.
4. The periodic-interpolation variant gains up to 3.4 dB over LS-hold at 30 dB SNR (band edge), but never approaches LMMSE.

## 7. BER after equalisation (secondary check)

QPSK on every subcarrier, 10 OFDM symbols per channel, zero-forcing equalisation with the estimated channel, the same bits and noise for every estimator. With perfect CSI the simulated BER follows the Rayleigh-fading theory value, which validates the BER chain. BER is measured, not inferred from NMSE.

**BER (QPSK, zero-forcing equalisation, mean over seeds)**

| SNR (dB) | perfect CSI | LS + interp. | oracle LMMSE | learned LMMSE | theory (perfect CSI) |
|---|---|---|---|---|---|
| 0 | 2.12e-01 | 2.94e-01 | 2.43e-01 | 2.44e-01 | 2.11e-01 |
| 5 | 1.09e-01 | 1.67e-01 | 1.30e-01 | 1.30e-01 | 1.09e-01 |
| 10 | 4.38e-02 | 7.25e-02 | 5.35e-02 | 5.35e-02 | 4.36e-02 |
| 15 | 1.51e-02 | 2.65e-02 | 1.87e-02 | 1.87e-02 | 1.51e-02 |
| 20 | 4.97e-03 | 9.54e-03 | 6.18e-03 | 6.17e-03 | 4.93e-03 |
| 25 | 1.63e-03 | 3.74e-03 | 2.02e-03 | 2.02e-03 | 1.57e-03 |
| 30 | 5.52e-04 | 1.90e-03 | 6.67e-04 | 6.68e-04 | 4.99e-04 |


At 10 dB SNR LS + interpolation has a BER about 1.7 times that of perfect CSI and LMMSE about 1.2 times. At 30 dB LS is about 2.8 times worse than LMMSE: the NMSE floor of LS (Section 6) shows up as a BER floor. Oracle and learned LMMSE have the same BER within 0.5 %.

## 8. Experiment 1b: how R_f is learned, and two traps

**Experiment 1b: NMSE (dB) vs training size B at 10 dB SNR (oracle -16.35 dB, LS + interp. -11.32 dB)**

| B | naive | pilots, corrected | tap powers, true ch. | sample cov., true ch. |
|---|---|---|---|---|
| 5 | -10.04 | -16.31 | -16.32 | -15.10 |
| 10 | -12.80 | -16.33 | -16.34 | -16.24 |
| 20 | -13.91 | -16.34 | -16.34 | -16.30 |
| 50 | -14.30 | -16.34 | -16.34 | -16.32 |
| 100 | -14.29 | -16.34 | -16.34 | -16.34 |
| 200 | -14.30 | -16.34 | -16.35 | -16.34 |

**Experiment 1b: B = 200, relative covariance error ||R_hat - R_f|| / ||R_f|| and NMSE (dB)**

| SNR (dB) | naive (err / NMSE) | pilots, corrected (err / NMSE) | tap powers, true ch. (err / NMSE) | sample cov., true ch. (err / NMSE) |
|---|---|---|---|---|
| 0 | 0.383 / -6.25 | 0.030 / -7.88 | 0.030 / -7.89 | 0.067 / -7.88 |
| 5 | 0.182 / -10.03 | 0.028 / -11.85 | 0.030 / -11.85 | 0.067 / -11.85 |
| 10 | 0.095 / -14.30 | 0.028 / -16.34 | 0.030 / -16.35 | 0.067 / -16.34 |
| 15 | 0.077 / -18.54 | 0.029 / -21.15 | 0.030 / -21.15 | 0.067 / -21.15 |
| 20 | 0.075 / -22.05 | 0.029 / -26.08 | 0.030 / -26.08 | 0.067 / -26.08 |
| 25 | 0.075 / -24.30 | 0.030 / -31.06 | 0.030 / -31.06 | 0.067 / -31.06 |
| 30 | 0.075 / -25.35 | 0.030 / -36.05 | 0.030 / -36.05 | 0.067 / -36.05 |


**The naive learner fails.** Treating interpolated LS estimates as channels adds noise on the diagonal and smooths the off-diagonal entries. At B = 200 its relative covariance error stays at 7.5 % from 20 dB upwards, so its NMSE flattens (-25.35 dB at 30 dB SNR against -36.05 dB for the oracle) however much data is used; at B = 5 it is even worse than LS (-10.04 against -11.32 dB). The corrected learner has a covariance error of about 3 % at every SNR and matches the oracle from B = 5. Subtracting sigma^2 is valid only at the pilots; interpolated values mix several pilots' noise. The sample covariance of true channels needs more samples than the structured learner (-15.10 dB at B = 5) because it fits 64 x 64 entries instead of four numbers.

**The NMSE definition.** The v1.0 definition (mean over realizations of ||e||^2/||h||^2) is far above the theory in SISO:

**NMSE definitions: mean of ratios above ratio of means**

| SNR (dB) | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|
| oracle LMMSE | +55 % | +61 % | +63 % | +64 % | +64 % | +64 % | +64 % |
| LS + interp. | +63 % | +63 % | +62 % | +60 % | +56 % | +50 % | +44 % |


Weak channels get a full vote in the mean of ratios, because the noise does not shrink with the channel (E[1/X] > 1/E[X], and ||h||^2 has only 1/sum(p_l^2) = 2.09 effective independent terms for L = 4). The ratio of means matches the formula within 1.1 %, so it is the one reported. Comparisons between estimators are unaffected.

## 9. Experiment 2: pilot spacing and pilot efficiency

Sweep D in {2, 4, 6, 8, 12, 16} for L = 4 and L = 8. **Target, declared before the sweep: NMSE <= -20 dB at 20 dB SNR.** Overhead is |P|/K.

**Experiment 2: L = 4, SNR = 20 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -21.06 | -21.18 | -29.09 | -29.09 | -29.05 |
| 4 | 16 (25.0 %) | -20.14 | -21.14 | -26.08 | -26.08 | -26.05 |
| 6 | 11 (17.2 %) | -19.09 | -19.84 | -24.43 | -24.43 | n/a |
| 8 | 8 (12.5 %) | -14.82 | -17.47 | -23.08 | -23.08 | -23.07 |
| 12 | 6 (9.4 %) | -12.94 | -13.11 | -21.70 | -21.70 | n/a |
| 16 | 4 (6.2 %) | -7.36 | -9.56 | -20.12 | -20.12 | -20.13 |

**Experiment 2: L = 8, SNR = 20 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -20.99 | -21.13 | -26.40 | -26.39 | -26.38 |
| 4 | 16 (25.0 %) | -19.29 | -20.37 | -23.59 | -23.58 | -23.60 |
| 6 | 11 (17.2 %) | -17.29 | -17.92 | -22.10 | -22.08 | n/a |
| 8 | 8 (12.5 %) | -13.07 | -15.00 | -20.91 | -20.90 | -20.91 |
| 12 | 6 (9.4 %), < L | -11.05 | -11.19 | -17.82 | n/a | n/a |
| 16 | 4 (6.2 %), < L | -6.69 | -8.45 | -13.47 | n/a | n/a |

**Experiment 2: L = 4, SNR = 10 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -11.15 | -11.21 | -19.22 | -19.22 | -19.19 |
| 4 | 16 (25.0 %) | -11.32 | -11.56 | -16.35 | -16.34 | -16.32 |
| 6 | 11 (17.2 %) | -11.24 | -11.46 | -14.81 | -14.81 | n/a |
| 8 | 8 (12.5 %) | -10.15 | -11.06 | -13.57 | -13.57 | -13.56 |
| 12 | 6 (9.4 %) | -9.49 | -9.64 | -12.38 | -12.37 | n/a |
| 16 | 4 (6.2 %) | -6.01 | -7.69 | -10.95 | -10.95 | -10.96 |

**Experiment 2: L = 8, SNR = 10 dB, NMSE in dB (simulated mean; closed form where D divides K)**

| D | pilots (overhead) | LS + interp. | LS periodic | oracle LMMSE | learned (pilots) | closed form |
|---|---|---|---|---|---|---|
| 2 | 32 (50.0 %) | -11.15 | -11.21 | -17.52 | -17.51 | -17.48 |
| 4 | 16 (25.0 %) | -11.21 | -11.48 | -15.01 | -14.99 | -14.99 |
| 6 | 11 (17.2 %) | -10.89 | -11.12 | -13.64 | -13.62 | n/a |
| 8 | 8 (12.5 %) | -9.45 | -10.36 | -12.59 | -12.57 | -12.59 |
| 12 | 6 (9.4 %), < L | -8.54 | -8.68 | -11.22 | n/a | n/a |
| 16 | 4 (6.2 %), < L | -5.52 | -6.93 | -9.48 | n/a | n/a |

**Largest feasible D for the pre-declared target (NMSE <= -20 dB at 20 dB SNR)**

| case | ls_interp | ls_interp_periodic | lmmse_freq | lmmse_freq_pdp_ls |
|---|---|---|---|---|
| L = 4 | 4 | 4 | 16 | 16 |
| L = 8 | 2 | 4 | 8 | 8 |


Findings.
1. For the declared target, LMMSE (oracle or learned from pilots) needs 4 pilots (D = 16) for L = 4, while LS + interpolation needs 16 (D = 4): four times less pilot overhead. For L = 8 it is 8 pilots (D = 8) against 32 (D = 2), again four times fewer. The L = 4, D = 16 point is marginal (-20.12 dB against the -20 dB target), so a stricter target would move it to D = 12; it also sits exactly at the identifiability limit |P| = L.
2. The closed form of Section 4.2 matches the simulation at every D that divides 64; at high SNR each doubling of D costs about 3 dB, as predicted.
3. For L = 8, D = 12 (6 pilots) and D = 16 (4 pilots) have fewer pilots than taps. The oracle LMMSE still runs because the true prior fills in the missing information, but these points are not identifiable, are shaded in the plot and have no learned curve.
4. Part of LS's loss at large D is a band-edge effect: at D = 16, 15 subcarriers (49 to 63) lie beyond the last pilot.

## 10. Band-edge analysis (20 dB SNR, L = 4)

**Band edge at 20 dB SNR, L = 4 (NMSE in dB, exact)**

| D | LS between pilots | LS beyond last pilot (mean) | LS at k = 63 | LMMSE (every k) |
|---|---|---|---|---|
| 4 (last pilot 60, 3 beyond) | -21.61 | -13.16 | -10.80 | -26.05 |
| 16 (last pilot 48, 15 beyond) | -9.30 | -3.63 | -0.63 | -20.13 |


The LMMSE error is flat (Section 4.3). For combs that do not divide 64 it is not: the spread over subcarriers is 0.53 dB for D = 6 and 1.97 dB for D = 12. **Labelled variant (not the agreed model):** with 802.11a-style guard bands, estimating only the 53 used subcarriers {38 ... 63, 0 ... 26} from the 13 pilots inside that band (D = 4; note: this keeps the DC subcarrier k = 0, whereas 802.11a nulls it and uses 52), the used band is no longer a full circle, and the LMMSE also degrades at the edges: -25.84 dB in the centre against -22.49 dB at the worst edge subcarrier, while LS + hold reaches -13.65 dB. The flat LMMSE error of the main model should therefore not be quoted as a general property of OFDM. The agreed pilot pattern is unchanged for the main results.

## 11. Verification

- **26 tests** (`test_siso_ofdm.py`) cover Sec. 8.4: LS against a known channel, taps against the explicit DFT sum, pilot values and interpolation at the pilots (exact for affine channels), covariance Hermitian / unit diagonal / eigenvalues K p_l, generated channels against R_f, LMMSE against the textbook formula and its noiseless and very-low-SNR limits, no explicit inverse in the LMMSE (source check), oracle uses the true covariance, simulation against theory (ratio of means within 5 %, mean of ratios not), closed form, flat error, band-edge formula, identifiability, noise statistics and common noise, reproducibility, learners, and BER against Rayleigh theory. One test reproduces the numbers published in Handover_to_Member1 (typed in, to 0.006 dB).
- **Agreement with Member 2's code** (`crosscheck_member2.py`, optional): on identical channel and noise data this package and Member 2's shared code agree to at most 6e-15 on R_f, the pilot matrix, the interpolation matrix, the LS and LMMSE estimates and the exact NMSE.
- Every JSON in results/ stores the config, all seed families, the NMSE definition, library versions and a hash of siso_ofdm.py.

## 12. Limitations and claims not made

SISO only; all 64 subcarriers used and a circular channel, so the flat LMMSE error is a property of the model. The learner assumes L and sigma^2 are known. The learners are stand-ins for Member 3's; the near-perfect match with the oracle at B = 200 holds for this exponential profile with known L and a Gaussian model and should not be generalised. The NMSE target was declared before the sweep, but the handover's reference tables were already available. Interpolation is linear in real and imaginary parts; spline or DFT-based interpolation might narrow the LS gap. Nothing here claims novelty: LMMSE channel estimation and covariance learning are established (Savaux and Louet 2017; Werner and Jansson 2009).

## 13. Reproduce

    pip install numpy scipy matplotlib
    python test_siso_ofdm.py            # or: pytest -q
    python run_experiments.py           # about a minute; writes results/*.png, *.json, tables.md
    python crosscheck_member2.py <path to Member 2's main_work>     # optional

Files: siso_ofdm.py (toolkit), run_experiments.py, test_siso_ofdm.py, crosscheck_member2.py, results/.
