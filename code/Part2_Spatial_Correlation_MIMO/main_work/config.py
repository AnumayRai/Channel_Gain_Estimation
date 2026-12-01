"""Shared configuration (conventions v1.1, docs/Shared_Code_Conventions.pdf, Section 1 and Appendix A).

All three members import CFG from here. Change a value only after the group agrees,
and update the conventions document at the same time.
"""

CFG = dict(
    K=64, cp=16, Ts=50e-9,             # OFDM (all 64 subcarriers used)
    L=4, tau=50e-9,                    # taps, PDP decay constant
    Nr=2, Nt=2, rho_t=0.7, rho_r=0.7,  # MIMO and spatial correlation
    D=4, pilot_value=(1 + 1j) / 2**0.5,
    snr_db=[0, 5, 10, 15, 20, 25, 30],
    n_seeds=10, n_test=200,
    train_sizes=[5, 10, 20, 50, 100, 200],
)
SEED_TEST, SEED_TRAIN, SEED_NOISE, SEED_TRAIN_NOISE = 0, 1000, 2000, 3000
