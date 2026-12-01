# main_work: shared core + Member 2's MIMO part

The **shared core** used by everyone (`config.py`, `channel.py`, `pilots.py`, `estimators.py`, `metrics.py`), and
Member 2's MIMO channel model, spatial correlation, Kronecker ordering and MIMO experiments (including proposal
Exp. 5 and 6). There is exactly one copy of the shared core: Member 3 imports it from here
(`commands/check_shared_copies.py` checks that no copies exist).

| File / folder | Content |
|---|---|
| `config.py` | the agreed parameters (conventions v1.4) and seed offsets |
| `channel.py` | `exp_corr`, `pdp`, `freq_cov`, `joint_cov`, `generate_channel`, `stack_h` (+ non-separable per-tap channel) |
| `pilots.py` | `generate_pilots`, `observe` |
| `estimators.py` | LS + interpolation, LMMSE (+ fast Kronecker form), spatial factors (+ bias correction), `ls_at_pilots`, `project_psd`, `kron_approx` |
| `metrics.py` | `nmse` (ratio of means), `theoretical_nmse`, `linear_estimator_mse` |
| `tests/` | 83 tests |
| `experiments/` | M1 NMSE vs SNR (also L = 8), M2 spatial gain vs ρ, gain vs pilot spacing, complexity, non-separable channel, NMSE-definition diagnostic, handover examples |
| `results/` | plots (.png) and data (.json) |
| `LOG.md` | work log: what, theory, why, checks, decisions |

Run from this folder (`code/Part2_Spatial_Correlation_MIMO/main_work/`):

    python -m pytest -q
    python experiments/exp_mimo_nmse_vs_snr.py        # add 8 for L = 8; other experiments likewise

Proofs of every mathematical claim: `docs/Derivations_and_Proofs.pdf`. Conventions: `docs/Shared_Code_Conventions.pdf`.
