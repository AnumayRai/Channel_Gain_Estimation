"""Tests for the learning helpers handed to Member 3 (proposal Sec. 5.2-5.4, 6; derivations PDF C10, C12, C13)."""
import numpy as np

from config import CFG
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h
from pilots import generate_pilots, observe
from estimators import estimate_spatial_factors, ls_at_pilots, kron_approx, project_psd

RHO_R = 0.7 * np.exp(1j * 0.6)
RHO_T = 0.6 * np.exp(-1j * 0.9)


def rel(A, B):
    return np.linalg.norm(A - B) / np.linalg.norm(B)


# ---------- kron_approx (C10) ----------
def test_kron_approx_recovers_exact_factors_with_trace_normalisation():
    A, B = exp_corr(3, 0.9 * np.exp(-0.7j)), 2.5 * exp_corr(2, 0.5j)
    A_hat, B_hat = kron_approx(np.kron(A, B), 3, 2)
    assert np.allclose(np.kron(A_hat, B_hat), np.kron(A, B))
    assert np.isclose(np.trace(A_hat), 3)                              # tr(A_hat) = n (C11)
    assert np.allclose(A_hat, A_hat.conj().T) and np.allclose(B_hat, B_hat.conj().T)
    assert np.allclose(A_hat, A) and np.allclose(B_hat, B)             # unique once the scale is fixed


def test_kron_approx_splits_our_joint_covariance():
    # R_h = R_f kron (R_t^T kron R_r): two-level split recovers R_f, R_t^T, R_r (our ordering, complex rho).
    cfg = dict(CFG, K=16, rho_r=RHO_R, rho_t=RHO_T)
    R_f, R_t, R_r = freq_cov(cfg), exp_corr(2, RHO_T), exp_corr(2, RHO_R)
    F_hat, S_hat = kron_approx(joint_cov(R_f, R_t, R_r), 16, 4)
    assert np.allclose(F_hat, R_f)
    Rt_T_hat, R_r_hat = kron_approx(S_hat, 2, 2)
    assert np.allclose(Rt_T_hat, R_t.T) and np.allclose(R_r_hat, R_r)


def test_kron_approx_is_best_fit():
    # Any other pair (here: small perturbations of the optimum) gives a larger Frobenius error.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    R = np.kron(exp_corr(3, 0.8), exp_corr(2, 0.4j)) + 0.3 * (X + X.conj().T)
    A, B = kron_approx(R, 3, 2)
    best = np.linalg.norm(R - np.kron(A, B))
    for _ in range(20):
        dA = 0.05 * (rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))
        assert np.linalg.norm(R - np.kron(A + dA, B)) >= best - 1e-12


# ---------- PSD projection (C13) ----------
def test_project_psd_is_nearest_psd():
    X = np.diag([2.0, -0.5, 0.3]).astype(complex)
    U, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((3, 3)) + 1j * np.random.default_rng(2).standard_normal((3, 3)))
    Xr = U @ X @ U.conj().T
    P = project_psd(Xr)
    assert np.linalg.eigvalsh(P).min() >= -1e-12
    assert np.allclose(P, U @ np.diag([2.0, 0.0, 0.3]) @ U.conj().T)
    assert np.allclose(project_psd(exp_corr(3, 0.5)), exp_corr(3, 0.5))   # PSD input is unchanged


# ---------- LS at pilots and the bias-corrected spatial factors (C12) ----------
def test_ls_at_pilots_shape_and_noiseless_values():
    P, _, A = generate_pilots(CFG)
    H = generate_channel(CFG, seed=3, B=5)
    H_P = ls_at_pilots(observe(stack_h(H), A, 0.0, seed=0), CFG)
    assert H_P.shape == (5, len(P), CFG["Nr"], CFG["Nt"])
    assert np.allclose(H_P, H[:, P])


def test_bias_corrected_spatial_factors_from_noisy_pilots():
    # Practical training: LS estimates at pilots, sigma^2 = 0.5 (3 dB). Uncorrected -> biased (C9);
    # corrected (subtract sigma^2 I, project to PSD, normalise) -> close to the truth (C12, C13).
    cfg = dict(CFG, Nr=3, Nt=2, rho_r=RHO_R, rho_t=RHO_T)
    _, _, A = generate_pilots(cfg)
    s2 = 0.5
    H_P = ls_at_pilots(observe(stack_h(generate_channel(cfg, seed=10, B=2000)), A, s2, seed=3010), cfg)
    R_t, R_r = exp_corr(2, RHO_T), exp_corr(3, RHO_R)
    Rt_u, Rr_u = estimate_spatial_factors(H_P)
    Rt_c, Rr_c = estimate_spatial_factors(H_P, sigma2=s2)
    assert rel(Rr_u, R_r) > 0.15 and rel(Rt_u, R_t) > 0.15
    assert rel(Rr_c, R_r) < 0.03 and rel(Rt_c, R_t) < 0.03
    assert np.isclose(np.trace(Rr_c).real, 3) and np.linalg.eigvalsh(Rr_c).min() >= -1e-12


def test_sigma2_zero_or_none_gives_the_plain_estimate():
    H = generate_channel(dict(CFG, rho_r=RHO_R, rho_t=RHO_T), seed=4, B=50)
    a = estimate_spatial_factors(H)
    b = estimate_spatial_factors(H, sigma2=0.0)
    assert all(np.allclose(x, y) for x, y in zip(a, b))
