"""Tests for pilots.py and the Task 2 estimators (CLAUDE.md Task 2; derivations PDF B1-B5, C3, C8, C9, D1-D3)."""
import numpy as np
import pytest

from config import CFG
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h
from pilots import generate_pilots, observe
from estimators import (estimate_lmmse, estimate_ls_interp, ls_interp_matrix,
                        estimate_spatial_factors)
from metrics import nmse, theoretical_nmse, linear_estimator_mse

RHO_R = 0.7 * np.exp(1j * 0.6)
RHO_T = 0.6 * np.exp(-1j * 0.9)


def covariances(cfg):
    R_f = freq_cov(cfg)
    R = joint_cov(R_f, exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))
    return R, np.kron(R_f, np.eye(cfg["Nt"] * cfg["Nr"]))           # joint, frequency-only


def lmmse_matrix(R, A, s2):
    RAh = R @ A.conj().T
    return np.linalg.solve(A @ RAh + s2 * np.eye(A.shape[0]), RAh.conj().T).conj().T


# ---------- pilots and observation ----------
def test_generate_pilots_shapes_and_selection():
    P, x, A = generate_pilots(CFG)
    NtNr = CFG["Nt"] * CFG["Nr"]
    assert np.array_equal(P, np.arange(0, 64, 4)) and len(P) == 16
    assert np.allclose(x, CFG["pilot_value"]) and np.allclose(np.abs(x), 1.0)    # unit modulus
    assert A.shape == (16 * NtNr, 64 * NtNr)
    h = stack_h(generate_channel(CFG, seed=1, B=3))
    # A h picks out exactly the pilot blocks of h (derivations PDF B2)
    assert np.allclose(h @ A.T, h.reshape(3, 64, NtNr)[:, P, :].reshape(3, -1))


def test_observe_noise_statistics_and_common_noise():
    _, _, A = generate_pilots(CFG)
    h = stack_h(generate_channel(CFG, seed=2, B=2000))
    n1 = observe(h, A, 0.5, seed=7) - h @ A.T
    n2 = observe(h, A, 2.0, seed=7) - h @ A.T
    assert abs(np.mean(np.abs(n1) ** 2) - 0.5) < 0.01                 # variance sigma^2
    assert abs(np.mean(n1**2)) < 0.01                                  # circular: E[n^2] = 0
    assert np.allclose(n2, 2.0 * n1)                                   # same draw, scaled (common noise)
    assert np.allclose(observe(h, A, 0.5, seed=7), observe(h, A, 0.5, seed=7))


# ---------- LS + linear interpolation ----------
def test_ls_noiseless_equals_true_channel_at_pilots():
    # CLAUDE.md Task 2: noiseless LS equals the true channel at pilot positions.
    P, _, A = generate_pilots(CFG)
    H = generate_channel(CFG, seed=3, B=4)
    h_hat = estimate_ls_interp(observe(stack_h(H), A, 0.0, seed=0), CFG)
    H_hat = h_hat.reshape(4, 64, CFG["Nt"], CFG["Nr"]).transpose(0, 1, 3, 2)
    assert np.allclose(H_hat[:, P], H[:, P])


def test_ls_interp_band_edge_hold_and_linear_exactness():
    # derivations PDF B4: hold the last pilot value at k = 61..63; exact for a channel linear in k.
    cfg = dict(CFG, Nr=1, Nt=1)
    P, _, A = generate_pilots(cfg)
    k = np.arange(64)
    h_lin = ((2 + 1j) + (0.03 - 0.05j) * k)[None, :]
    h_hat = estimate_ls_interp(observe(h_lin, A, 0.0, seed=0), cfg)[0]
    assert np.allclose(h_hat[:61], h_lin[0, :61])                      # exact up to the last pilot
    assert np.allclose(h_hat[61:], h_lin[0, 60])                       # held beyond it


def test_ls_interp_is_the_matrix_kron_M_I():
    # LS + interpolation is linear: h_hat = (M kron I) y, with M from ls_interp_matrix (derivations PDF B4).
    _, _, A = generate_pilots(CFG)
    y = observe(stack_h(generate_channel(CFG, seed=4, B=5)), A, 0.3, seed=1)
    W = np.kron(ls_interp_matrix(CFG), np.eye(CFG["Nt"] * CFG["Nr"]))
    assert np.allclose(estimate_ls_interp(y, CFG), y @ W.T)
    assert np.allclose(estimate_ls_interp(y[0], CFG), y[0] @ W.T)      # single vector


# ---------- exact orderings between estimators (no Monte Carlo noise) ----------
@pytest.mark.parametrize("snr_db", CFG["snr_db"])
def test_oracle_le_freq_only_le_ls_at_every_snr(snr_db):
    # CLAUDE.md Task 2 "oracle LMMSE <= LS at every SNR"; derivations PDF C3 (1)-(3), D2. Exact MSEs.
    _, _, A = generate_pilots(CFG)
    R, R_fo = covariances(CFG)
    s2 = 10 ** (-snr_db / 10)
    W_ls = np.kron(ls_interp_matrix(CFG), np.eye(CFG["Nt"] * CFG["Nr"]))
    mse_joint = linear_estimator_mse(lmmse_matrix(R, A, s2), A, R, s2)
    mse_fo = linear_estimator_mse(lmmse_matrix(R_fo, A, s2), A, R, s2)
    mse_ls = linear_estimator_mse(W_ls, A, R, s2)
    assert np.isclose(mse_joint / np.trace(R).real, theoretical_nmse(R, A, s2))   # consistent with C2
    assert mse_joint <= mse_fo * (1 + 1e-12)
    assert mse_fo <= mse_ls * (1 + 1e-12)


def test_spatial_gain_exactly_zero_at_rho_zero():
    # derivations PDF D1.
    cfg = dict(CFG, rho_t=0.0, rho_r=0.0)
    R, R_fo = covariances(cfg)
    assert np.allclose(R, R_fo)


@pytest.mark.parametrize("Nr, Nt", [(2, 2), (3, 2), (1, 1)])
def test_kron_lmmse_equals_full_lmmse(Nr, Nt):
    # derivations PDF D4: the eigen-decomposition form equals the generic LMMSE (non-square 3x2 catches index swaps).
    from estimators import estimate_lmmse_kron
    cfg = dict(CFG, Nr=Nr, Nt=Nt, rho_r=RHO_R, rho_t=RHO_T)
    _, _, A = generate_pilots(cfg)
    R_f = freq_cov(cfg)
    S = np.kron(exp_corr(Nt, RHO_T).T, exp_corr(Nr, RHO_R))
    y = observe(stack_h(generate_channel(cfg, seed=12, B=4)), A, 0.2, seed=5)
    for S_use in (S, np.eye(Nr * Nt)):                                 # joint and frequency-only
        full = estimate_lmmse(y, A, np.kron(R_f, S_use), 0.2)
        assert np.allclose(estimate_lmmse_kron(y, cfg, R_f, S_use, 0.2), full)
        assert np.allclose(estimate_lmmse_kron(y[1], cfg, R_f, S_use, 0.2), full[1])


def test_freq_only_nmse_independent_of_rho():
    # derivations PDF D5: the exact NMSE of frequency-only LMMSE does not depend on rho; the joint one does.
    _, _, A = generate_pilots(CFG)
    s2 = 0.1
    fo, jt = [], []
    for rho in (0.0, 0.5, 0.9, 0.6 * np.exp(-1j * 0.9)):
        R, R_fo = covariances(dict(CFG, rho_t=rho, rho_r=rho))
        fo.append(linear_estimator_mse(lmmse_matrix(R_fo, A, s2), A, R, s2) / np.trace(R).real)
        jt.append(linear_estimator_mse(lmmse_matrix(R, A, s2), A, R, s2) / np.trace(R).real)
    assert np.allclose(fo, fo[0], rtol=1e-12)
    assert jt[2] < jt[1] < jt[0]                                       # joint improves with correlation


def test_freq_only_mimo_equals_per_pair_siso():
    # derivations PDF D3: frequency-only MIMO LMMSE == Member 1's SISO LMMSE applied to each antenna pair.
    P, _, A = generate_pilots(CFG)
    _, R_fo = covariances(CFG)
    NtNr, nP = CFG["Nt"] * CFG["Nr"], len(P)
    y = observe(stack_h(generate_channel(CFG, seed=5, B=3)), A, 0.1, seed=2)
    h_mimo = estimate_lmmse(y, A, R_fo, 0.1)
    _, _, A_siso = generate_pilots(dict(CFG, Nr=1, Nt=1))
    y_pairs = y.reshape(3, nP, NtNr).transpose(0, 2, 1).reshape(-1, nP)
    h_siso = estimate_lmmse(y_pairs, A_siso, freq_cov(CFG), 0.1)
    assert np.allclose(h_mimo, h_siso.reshape(3, NtNr, 64).transpose(0, 2, 1).reshape(3, -1))


@pytest.mark.parametrize("snr_db", [0, 15, 30])
def test_simulated_ls_and_freq_only_match_their_formulas(snr_db):
    # The simulated NMSE (ratio of means) of LS+interp and frequency-only LMMSE matches the exact formula.
    _, _, A = generate_pilots(CFG)
    R, R_fo = covariances(CFG)
    s2 = 10 ** (-snr_db / 10)
    h = stack_h(generate_channel(CFG, seed=6, B=4000))
    y = observe(h, A, s2, seed=2006)
    W_ls = np.kron(ls_interp_matrix(CFG), np.eye(CFG["Nt"] * CFG["Nr"]))
    for h_hat, W in ((estimate_ls_interp(y, CFG), W_ls), (estimate_lmmse(y, A, R_fo, s2), lmmse_matrix(R_fo, A, s2))):
        assert abs(nmse(h, h_hat) / (linear_estimator_mse(W, A, R, s2) / np.trace(R).real) - 1) < 0.05


# ---------- spatial factor estimate ----------
def test_spatial_factors_from_true_channels_are_unbiased():
    # derivations PDF C8, with a non-square 3x2 array and complex rho; traces normalised (C11).
    cfg = dict(CFG, K=16, Nr=3, Nt=2, rho_r=RHO_R, rho_t=RHO_T)
    R_t_hat, R_r_hat = estimate_spatial_factors(generate_channel(cfg, seed=8, B=20000))
    assert R_t_hat.shape == (2, 2) and R_r_hat.shape == (3, 3)
    assert np.isclose(np.trace(R_t_hat).real, 2) and np.isclose(np.trace(R_r_hat).real, 3)
    assert np.linalg.norm(R_t_hat - exp_corr(2, RHO_T)) / np.linalg.norm(exp_corr(2, RHO_T)) < 0.02
    assert np.linalg.norm(R_r_hat - exp_corr(3, RHO_R)) / np.linalg.norm(exp_corr(3, RHO_R)) < 0.02


def test_spatial_factors_from_noisy_estimates_are_biased():
    # derivations PDF C9: with H_hat = H + E, E ~ CN(0, s2), the normalised estimate tends to (R + s2 I)/(1 + s2).
    cfg = dict(CFG, K=16, Nr=3, Nt=2, rho_r=RHO_R, rho_t=RHO_T)
    H = generate_channel(cfg, seed=9, B=20000)
    s2 = 0.5
    rng = np.random.default_rng(9)
    E = np.sqrt(s2 / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    _, R_r_hat = estimate_spatial_factors(H + E)
    target = (exp_corr(3, RHO_R) + s2 * np.eye(3)) / (1 + s2)
    assert np.linalg.norm(R_r_hat - target) / np.linalg.norm(target) < 0.02
    assert np.linalg.norm(R_r_hat - exp_corr(3, RHO_R)) / np.linalg.norm(exp_corr(3, RHO_R)) > 0.15


def _per_subcarrier_error(W, A, R, s2):
    E = W @ A - np.eye(A.shape[1])
    return np.real(np.diag(E @ R @ E.conj().T) + s2 * np.diag(W @ W.conj().T))


@pytest.mark.parametrize("L, D", [(4, 2), (4, 4), (4, 8), (4, 16), (8, 2), (8, 4), (8, 8)])
def test_freq_lmmse_closed_form_and_flat_per_subcarrier(L, D):
    """B6: with D | K and |P| >= L the oracle LMMSE error is the same on every subcarrier and equals
    sum_l p_l s2 / (s2 + |P| p_l); LS + interpolation is not flat (band edge, B4)."""
    from channel import pdp
    cfg = dict(CFG, Nt=1, Nr=1, L=L, D=D)
    R_f = freq_cov(cfg)
    P, _, A = generate_pilots(cfg)
    p = pdp(cfg)
    for snr_db in (0, 10, 20):
        s2 = 10 ** (-snr_db / 10)
        C = A @ R_f @ A.conj().T + s2 * np.eye(len(P))
        W = np.linalg.solve(C, A @ R_f).conj().T
        per_k = _per_subcarrier_error(W, A, R_f, s2)
        closed = np.sum(p * s2 / (s2 + len(P) * p))
        assert np.max(np.abs(per_k - closed)) < 1e-12
        assert abs(theoretical_nmse(R_f, A, s2) - closed) < 1e-12
        ls = _per_subcarrier_error(ls_interp_matrix(cfg), A, R_f, s2)
        if P[-1] < cfg["K"] - 1:                                     # subcarriers beyond the last pilot exist
            assert ls[-1] > ls[P[-1] - 1]                              # worse at k = K-1 than just inside the comb


def test_freq_lmmse_not_flat_when_D_does_not_divide_K():
    """B6 condition: with D = 6 (does not divide 64) the comb is not uniform around the circle."""
    cfg = dict(CFG, Nt=1, Nr=1, D=6)
    R_f = freq_cov(cfg)
    P, _, A = generate_pilots(cfg)
    s2 = 0.01
    W = np.linalg.solve(A @ R_f @ A.conj().T + s2 * np.eye(len(P)), A @ R_f).conj().T
    per_k = _per_subcarrier_error(W, A, R_f, s2)
    assert 10 * np.log10(per_k.max() / per_k.min()) > 0.3
