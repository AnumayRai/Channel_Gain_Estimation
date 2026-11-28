"""Tests for metrics.py (conventions PDF v1.1; derivations PDF C2, C2.1)."""
import numpy as np

from config import CFG
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h
from estimators import estimate_lmmse
from metrics import nmse, nmse_per_realization, theoretical_nmse


def test_two_definitions_on_hand_example():
    # The two-channel example from the discussion: energies 10 and 1, errors 1.0 and 0.5.
    h = np.array([[np.sqrt(10.0), 0.0], [1.0, 0.0]])
    h_hat = h + np.array([[1.0, 0.0], [np.sqrt(0.5), 0.0]])
    assert np.isclose(nmse(h, h_hat), 1.5 / 11)                  # ratio of means = 0.136
    assert np.isclose(nmse_per_realization(h, h_hat), 0.30)      # mean of ratios = 0.30


def test_perfect_estimate_and_single_vector():
    h = np.array([1 + 1j, 2 - 1j, 0.5j])
    assert nmse(h, h) == 0.0
    assert np.isclose(nmse(h, np.zeros(3)), 1.0)                 # estimating 0 gives NMSE 1


def test_oracle_lmmse_matches_theory():
    # CLAUDE.md Task 2: simulated oracle LMMSE NMSE matches the theoretical formula (within 5%).
    # Main setting: 2x2, K=64, L=4, D=4, rho=0.7, SNR 10 dB. A = S_P kron I (derivations PDF B2).
    cfg = dict(CFG)
    K, NtNr = cfg["K"], cfg["Nt"] * cfg["Nr"]
    A = np.kron(np.eye(K)[np.arange(0, K, cfg["D"])], np.eye(NtNr))
    R = joint_cov(freq_cov(cfg), exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))
    s2 = 0.1
    h = stack_h(generate_channel(cfg, seed=11, B=4000))
    rng = np.random.default_rng(2011)
    n = np.sqrt(s2 / 2) * (rng.standard_normal((4000, A.shape[0])) + 1j * rng.standard_normal((4000, A.shape[0])))
    h_hat = estimate_lmmse(h @ A.T + n, A, R, s2)
    th = theoretical_nmse(R, A, s2)
    assert abs(nmse(h, h_hat) / th - 1) < 0.05
    # and the old definition is clearly biased upward (derivations PDF C2.1), so it is not used:
    assert nmse_per_realization(h, h_hat) / th - 1 > 0.15
