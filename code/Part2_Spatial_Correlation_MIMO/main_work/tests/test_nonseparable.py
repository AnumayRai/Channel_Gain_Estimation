"""Tests for the non-separable (per-tap spatial correlation) channel (derivations PDF A13; proposal Exp. 5)."""
import numpy as np

from config import CFG
from channel import (exp_corr, freq_cov, joint_cov, generate_channel, stack_h,
                     generate_channel_per_tap, joint_cov_per_tap)
from estimators import kron_approx


def rel(A, B):
    return np.linalg.norm(A - B) / np.linalg.norm(B)


def taps(L, mag, delta, sign=1):
    return [mag * np.exp(sign * 1j * l * delta) for l in range(L)]


def test_per_tap_reduces_to_separable():
    # All taps with the same correlation: identical channels (same seed) and covariance as the separable model.
    rt, rr = 0.6 * np.exp(-0.9j), 0.7 * np.exp(0.6j)
    cfg = dict(CFG, K=16, rho_t=rt, rho_r=rr)
    L = cfg["L"]
    H1 = generate_channel(cfg, seed=3, B=5)
    H2 = generate_channel_per_tap(cfg, seed=3, rho_t_taps=[rt] * L, rho_r_taps=[rr] * L, B=5)
    assert np.allclose(H1, H2)
    R_sep = joint_cov(freq_cov(cfg), exp_corr(2, rt), exp_corr(2, rr))
    assert np.allclose(joint_cov_per_tap(cfg, [rt] * L, [rr] * L), R_sep)


def test_per_tap_covariance_matches_samples():
    # A13 (i) with complex, tap-dependent correlation: K=8, L=3, 2x2, 40000 draws.
    cfg = dict(CFG, K=8, L=3)
    rt_l, rr_l = taps(3, 0.8, 0.9, -1), taps(3, 0.9, 1.3)
    h = stack_h(generate_channel_per_tap(cfg, seed=4, rho_t_taps=rt_l, rho_r_taps=rr_l, B=40000))
    R_s = h.T @ h.conj() / h.shape[0]
    assert rel(R_s, joint_cov_per_tap(cfg, rt_l, rr_l)) < 0.03


def test_per_tap_separability_and_marginals():
    # A13 (ii) marginals and (iii) separable iff all S_l are equal.
    cfg = dict(CFG, K=16)
    L, N, K = cfg["L"], 4, 16
    rt_l, rr_l = taps(L, 0.9, np.pi / 4), taps(L, 0.9, np.pi / 4)
    R = joint_cov_per_tap(cfg, rt_l, rr_l)
    F, S = kron_approx(R, K, N)
    assert rel(np.kron(F, S), R) > 0.05                                   # not a Kronecker product
    R_eq = joint_cov_per_tap(cfg, [0.9] * L, [0.9] * L)
    F2, S2 = kron_approx(R_eq, K, N)
    assert np.allclose(np.kron(F2, S2), R_eq)                             # separable when all taps are equal
    # frequency covariance of every antenna pair is still R_f; spatial covariance of each subcarrier is S_bar
    Rr = R.reshape(K, N, K, N)
    for a in range(N):
        assert np.allclose(Rr[:, a, :, a], freq_cov(cfg))
    from channel import pdp
    p = pdp(cfg)
    S_bar = sum(p[l] * np.kron(exp_corr(2, rt_l[l]).T, exp_corr(2, rr_l[l])) for l in range(L))
    for k in range(K):
        assert np.allclose(Rr[k, :, k, :], S_bar)
