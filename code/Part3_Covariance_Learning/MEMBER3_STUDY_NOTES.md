# Member 3 study notes (for the presentation)

## The story in four sentences
1. LMMSE needs the channel covariance, which a real receiver does not know.
2. We learn it from training pilots in two ways: a structured model (few numbers) and a raw sample covariance.
3. The structured one gets close to the oracle with about 20 training blocks in the main setting; the raw one does not even with 200 at 0 dB.
4. A covariance learned in one environment and used in another can be worse than assuming no spatial correlation, so it must be relearned.

## Likely questions

**What exactly is learned?** L = 4 tap powers and one complex correlation coefficient at each end (Tx, Rx).
The sample covariance instead estimates a 256 × 256 matrix.

**Why subtract σ²?** Noisy pilots have covariance (true covariance) + σ²I. Without subtracting, the diagonal is
too large and the correlations look weaker than they are.

**Why only at pilot positions?** There the noise is independent with variance σ². Interpolated values mix
noise from two pilots.

**What is method of moments?** Write an expected value in terms of the unknowns, replace it by the average over
the training data, and solve.

**Why is the sample covariance worse than plain LS at B = 5 and 10 dB?** Five blocks cannot describe a
256-dimensional covariance: whatever the training data never showed is treated as impossible.

**Is the comparison fair?** All estimators see the same test channels, pilots and noise. Test channels are never
used for training. Both pilot-based learners know σ² and L.

**What do you assume that a real receiver may not have?** Known noise variance, unit channel power, known L (or
a bound), and that the Kronecker and exponential models hold.

**Why is the learned estimator so close to the oracle?** The test channels come from the same model family the
learner assumes, and there are only a few parameters. This is a favourable case; do not generalise it.

**Why is the gain over frequency-only small at 10 dB?** With 16 pilots for 4 taps the frequency correlation
already removes most of the noise. Spatial correlation helps more at low SNR and high ρ.

**Is this new?** No. Kronecker covariance learning is prior work (Werner & Jansson 2009). We evaluate it for
MIMO-OFDM pilot estimation.

## Be able to write
- LMMSE: h_hat = R Aᴴ (A R Aᴴ + σ²I)⁻¹ y
- Structure: R = R_f ⊗ (R_tᵀ ⊗ R_r), R_f = F diag(p) Fᴴ
- NMSE = Σ‖h_hat − h‖² / Σ‖h‖²
