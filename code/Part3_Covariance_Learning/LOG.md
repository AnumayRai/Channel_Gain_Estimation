# Work log: Member 3 (covariance learning and evaluation)

## Entry 1: learners and experiments
- `learning.py`: structured (method of moments) and sample covariance learners, from true channels or pilots.
- Experiments: learned NMSE vs SNR, training size (Exp. 3), mismatch (Exp. 4). Common splits, result format and
  plot style in `experiments/runner.py`.
- `verify.py`: simulation against exact formulas.

## Entry 2: check against Member 1 and Member 2, and fixes
- `crosscheck.py`: tap-power learners agree with Member 1's SISO code to machine precision; Member 2's handover
  reference values (16 numbers) are reproduced to 0.01 dB.
- Found: the sample covariance from TRUE channels was not scaled to unit average power (the pilot version and
  Member 1's version are). Difference 0.12 in the largest entry on a 50-block SISO check. Fixed, test added,
  experiments rerun.
- Added the error of each factor R_f, R_t, R_r to Experiment 3 (proposal Exp. 3 asks for factor error); for a full
  covariance the factors are its best Kronecker fit (`kron_approx`). Test with complex rho added.
- Each learned estimator in the JSON files now records its training source (conventions Sec. 6).
- 89 tests pass.

## Entry 3: Member 1's final package confirmed (`member1_siso/`)
- `member1.zip` was the wrong file; `member1_siso/` is Member 1's final work. All checks repeated against it.
- Member 1's 26 tests pass; Member 1's cross-check agrees with the shared code.
- `crosscheck.py` extended: Member 1's saved Experiment 1 values and learning curve are reproduced with Member 3's
  learners and the shared estimators (relative difference below 1e-13). No learner code had to change.
- Credit: the tap-power learner uses the same method as Member 1's stand-in learner; now stated in the report.
