"""Runnable example for Member 3 (the code shown in docs/Handover_to_Member3.pdf).

Oracle vs practical training of the spatial factors, then plug-in LMMSE, compared with the oracle.
Run from main_work/:  python experiments/example_member3_handover.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, SEED_TEST, SEED_TRAIN, SEED_NOISE, SEED_TRAIN_NOISE     # noqa: E402
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h    # noqa: E402
from pilots import generate_pilots, observe                                    # noqa: E402
from estimators import estimate_lmmse, estimate_spatial_factors, ls_at_pilots  # noqa: E402
from metrics import nmse                                                       # noqa: E402

cfg = dict(CFG)
s = 0                                       # one seed here; experiments use s = 0..9
snr_db = 10
s2 = 10 ** (-snr_db / 10)
_, _, A = generate_pilots(cfg)
R_f = freq_cov(cfg)                         # frequency factor taken as known here (Member 3 may learn it too)

# --- training data (never the test channels) ---
B_train = 50
H_train = generate_channel(cfg, seed=SEED_TRAIN + s, B=B_train)                         # true channels
y_train = observe(stack_h(H_train), A, s2, seed=SEED_TRAIN_NOISE + s)                   # what a receiver sees

R_t_or, R_r_or = estimate_spatial_factors(H_train)                                      # oracle training
R_t_pr, R_r_pr = estimate_spatial_factors(ls_at_pilots(y_train, cfg), sigma2=s2)        # practical, bias-corrected
R_t_un, R_r_un = estimate_spatial_factors(ls_at_pilots(y_train, cfg))                   # practical, uncorrected

# --- test data ---
h = stack_h(generate_channel(cfg, seed=SEED_TEST + s, B=cfg["n_test"]))
y = observe(h, A, s2, seed=SEED_NOISE + s)
R_true = joint_cov(R_f, exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))
results = {
    "joint oracle (true R)": R_true,
    "plug-in, oracle training": joint_cov(R_f, R_t_or, R_r_or),
    "plug-in, practical, bias-corrected": joint_cov(R_f, R_t_pr, R_r_pr),
    "plug-in, practical, uncorrected": joint_cov(R_f, R_t_un, R_r_un),
    "frequency only": np.kron(R_f, np.eye(cfg["Nt"] * cfg["Nr"])),
}
print(f"SNR {snr_db} dB, B_train = {B_train}, test = {cfg['n_test']} channels (seed {s})")
for name, R in results.items():
    print(f"  {name:38s} NMSE = {10 * np.log10(nmse(h, estimate_lmmse(y, A, R, s2))):7.2f} dB")
