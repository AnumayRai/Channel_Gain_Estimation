"""Tests for channel.py (CLAUDE.md Task 1; conventions PDF Sections 2-4)."""
import numpy as np
import pytest

from config import CFG
from channel import exp_corr, pdp, freq_cov, joint_cov, generate_channel, stack_h

# Complex correlations for the ordering tests (conventions PDF, Section 1, "unit tests").
RHO_R = 0.7 * np.exp(1j * 0.6)
RHO_T = 0.6 * np.exp(-1j * 0.9)


def small_cfg(**changes):
    cfg = dict(CFG, K=8, L=3, rho_r=RHO_R, rho_t=RHO_T)
    cfg.update(changes)
    return cfg


def rel_err(A, B):
    return np.linalg.norm(A - B) / np.linalg.norm(B)


# ---------- exp_corr ----------
@pytest.mark.parametrize("rho", [0.0, 0.3, 0.7, 0.9, RHO_R, RHO_T, 0.99j])
def test_exp_corr_hermitian_psd_unit_diagonal(rho):
    R = exp_corr(4, rho)
    assert R.shape == (4, 4)
    assert np.allclose(R, R.conj().T)                       # Hermitian
    assert np.allclose(np.diag(R), 1.0)                     # ones on the diagonal
    assert np.linalg.eigvalsh(R).min() > -1e-12             # PSD


def test_exp_corr_matches_loyka_definition():
    # Loyka (2001) eq. (10): r_ij = r^(j-i) for i <= j, r_ij = conj(r_ji) for i > j.
    R = exp_corr(3, RHO_R)
    assert np.isclose(R[0, 1], RHO_R) and np.isclose(R[0, 2], RHO_R**2)
    assert np.isclose(R[1, 0], np.conj(RHO_R)) and np.isclose(R[2, 0], np.conj(RHO_R) ** 2)
    assert np.allclose(exp_corr(3, 0.0), np.eye(3))         # rho = 0 gives no correlation


# ---------- pdp and freq_cov ----------
def test_pdp_normalised_exponential():
    p = pdp(CFG)
    assert p.shape == (CFG["L"],)
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p[1:] / p[:-1], np.exp(-CFG["Ts"] / CFG["tau"]))   # exponential decay


@pytest.mark.parametrize("L, rms_ns", [(4, 39.3), (8, 47.4)])
def test_pdp_rms_delay_spread(L, rms_ns):
    # Conventions PDF, Section 2.3: truncated profile is 39.3 ns (L=4), 47.4 ns (L=8), not 50 ns.
    p = pdp(dict(CFG, L=L))
    delay = np.arange(L) * CFG["Ts"]
    mean = (p * delay).sum()
    rms = np.sqrt((p * delay**2).sum() - mean**2)
    assert abs(rms * 1e9 - rms_ns) < 0.05


def test_freq_cov_properties():
    R_f = freq_cov(CFG)
    assert R_f.shape == (CFG["K"], CFG["K"])
    assert np.allclose(R_f, R_f.conj().T)
    assert np.allclose(np.diag(R_f), 1.0)                   # unit power per subcarrier
    eig = np.linalg.eigvalsh(R_f)
    assert eig.min() > -1e-10
    assert np.sum(eig > 1e-8) == CFG["L"]                   # rank L: only L independent taps


# ---------- generate_channel ----------
def test_shape_dtype_and_seed_reproducibility():
    cfg = dict(CFG)
    H1 = generate_channel(cfg, seed=5, B=3)
    H2 = generate_channel(cfg, seed=5, B=3)
    H3 = generate_channel(cfg, seed=6, B=3)
    assert H1.shape == (3, cfg["K"], cfg["Nr"], cfg["Nt"])
    assert H1.dtype == np.complex128
    assert np.array_equal(H1, H2)                           # same seed -> same channel
    assert not np.allclose(H1, H3)                          # different seed -> different channel


def test_default_batch_size_is_n_test():
    H = generate_channel(CFG, seed=0)
    assert H.shape[0] == CFG["n_test"]


def test_fft_equals_explicit_dft_sum():
    # CLAUDE.md Task 1: FFT of zero-padded taps equals H[k] = sum_l G[l] exp(-j 2 pi k l / K).
    cfg = small_cfg()
    H, G = generate_channel(cfg, seed=1, B=2, return_taps=True)
    K, L = cfg["K"], cfg["L"]
    k = np.arange(K)[:, None]
    l = np.arange(L)[None, :]
    F = np.exp(-2j * np.pi * k * l / K)                     # (K, L)
    H_dft = np.einsum("kl,blrt->bkrt", F, G)
    assert np.allclose(H, H_dft)


def test_average_power_is_one():
    # E|H_rt[k]|^2 = 1, needed for SNR = 1/sigma^2.
    H = generate_channel(dict(CFG), seed=2, B=4000)
    assert abs(np.mean(np.abs(H) ** 2) - 1.0) < 0.02


# ---------- stack_h and the Kronecker ordering ----------
def test_stack_h_index_convention():
    # Conventions PDF, Section 3.2: idx = k*(Nt*Nr) + t*Nr + r.
    B, K, Nr, Nt = 2, 5, 3, 2
    H = np.random.default_rng(0).standard_normal((B, K, Nr, Nt))
    h = stack_h(H)
    assert h.shape == (B, K * Nt * Nr)
    for k in range(K):
        for t in range(Nt):
            for r in range(Nr):
                assert h[1, k * (Nt * Nr) + t * Nr + r] == H[1, k, r, t]


def test_kronecker_ordering_with_complex_rho():
    # CLAUDE.md Task 1 ordering test: K=8, L=3, 2x2, complex rho, B=40000.
    cfg = small_cfg()
    h = stack_h(generate_channel(cfg, seed=3, B=40000))
    R_sample = h.T @ h.conj() / h.shape[0]                  # E[h h^H]
    R_f = freq_cov(cfg)
    R_r = exp_corr(cfg["Nr"], cfg["rho_r"])
    R_t = exp_corr(cfg["Nt"], cfg["rho_t"])

    assert rel_err(R_sample, joint_cov(R_f, R_t, R_r)) < 0.03          # correct ordering
    assert rel_err(R_sample, np.kron(R_f, np.kron(R_t, R_r))) > 0.15   # wrong: missing transpose
    assert rel_err(R_sample, np.kron(R_f, np.kron(R_r, R_t.T))) > 0.15 # wrong: swapped factors


def test_freq_cov_eigenvalues_are_K_times_pdp():
    # Derivations PDF, A4: nonzero eigenvalues of R_f are K * p_l.
    ev = np.sort(np.linalg.eigvalsh(freq_cov(CFG)))[::-1][: CFG["L"]]
    assert np.allclose(ev, np.sort(CFG["K"] * pdp(CFG))[::-1])


@pytest.mark.parametrize("rho", [0.7, RHO_T, 0.95j])
def test_exp_corr_determinant(rho):
    # Derivations PDF, A5: det = (1 - |rho|^2)^(n-1).
    n = 5
    assert np.isclose(np.linalg.det(exp_corr(n, rho)).real, (1 - abs(rho) ** 2) ** (n - 1))


def test_spatial_outer_product_expectations():
    # Derivations PDF, C8: E[H H^H]/Nt = R_r, E[H^H H]/Nr = R_t, E[H^T conj(H)]/Nr = R_t^T (non-square 3x2).
    cfg = dict(CFG, K=16, Nr=3, Nt=2, rho_r=RHO_R, rho_t=RHO_T)
    H = generate_channel(cfg, seed=4, B=20000).reshape(-1, 3, 2)
    Hh = H.conj().transpose(0, 2, 1)
    R_r, R_t = exp_corr(3, RHO_R), exp_corr(2, RHO_T)
    assert rel_err(np.mean(H @ Hh, axis=0) / 2, R_r) < 0.02
    assert rel_err(np.mean(Hh @ H, axis=0) / 3, R_t) < 0.02
    assert rel_err(np.mean(H.transpose(0, 2, 1) @ H.conj(), axis=0) / 3, R_t.T) < 0.02


@pytest.mark.parametrize("L", [4, 8])
@pytest.mark.parametrize("D", [2, 4, 8, 16, 21, 32])
def test_pilot_vandermonde_rank(L, D):
    # Derivations PDF, B3: taps recoverable from comb pilots iff number of pilots >= L.
    K = CFG["K"]
    P = np.arange(0, K, D)
    F_P = np.exp(-2j * np.pi * np.outer(P, np.arange(L)) / K)
    assert np.linalg.matrix_rank(F_P) == min(len(P), L)
    assert (len(P) >= L) == (D < K / (L - 1))


def test_joint_cov_formula():
    R_f, R_t, R_r = freq_cov(small_cfg()), exp_corr(2, RHO_T), exp_corr(2, RHO_R)
    assert np.allclose(joint_cov(R_f, R_t, R_r), np.kron(R_f, np.kron(R_t.T, R_r)))
