"""MIMO-OFDM channel model (Member 2).

Conventions: docs/Shared_Code_Conventions.pdf, Sections 3-4.
  H has shape (B, K, Nr, Nt); H[b, k, r, t] = gain from Tx t to Rx r on subcarrier k.
  h = stack_h(H) has index k*(Nt*Nr) + t*Nr + r, and Cov(h) = kron(R_f, kron(R_t.T, R_r)).
"""
import numpy as np


def exp_corr(n, rho):
    """Exponential correlation matrix (Loyka 2001, eq. 10).

    R[i, j] = rho^(j-i) for j >= i and conj(rho)^(i-j) for j < i.
    Hermitian Toeplitz with ones on the diagonal; rho may be complex, |rho| <= 1.
    """
    i, j = np.indices((n, n))
    d = np.abs(j - i)
    return np.where(j >= i, complex(rho) ** d, np.conj(complex(rho)) ** d)


def pdp(cfg):
    """Power-delay profile p_l proportional to exp(-l*Ts/tau), l = 0..L-1, normalised to sum 1."""
    p = np.exp(-np.arange(cfg["L"]) * cfg["Ts"] / cfg["tau"])
    return p / p.sum()


def freq_cov(cfg):
    """Frequency covariance R_f = F diag(p) F^H with F[k, l] = exp(-j 2 pi k l / K).

    It is the Fourier transform of the delay profile (Savaux & Louet 2017, Sec. 2.4);
    diag(R_f) = 1 because sum(p) = 1.
    """
    K, L = cfg["K"], cfg["L"]
    F = np.exp(-2j * np.pi * np.outer(np.arange(K), np.arange(L)) / K)
    return (F * pdp(cfg)) @ F.conj().T


def joint_cov(R_f, R_t, R_r):
    """Covariance of the stacked vector h: kron(R_f, kron(R_t^T, R_r)).

    The transpose on R_t comes from vec(A X B) = (B^T kron A) vec(X)
    (Matrix Cookbook, eq. 520) applied to G = R_r^(1/2) W R_t^(1/2).
    """
    return np.kron(R_f, np.kron(R_t.T, R_r))


def _sqrtm_hermitian(R):
    """Hermitian square root via eigh (tiny negative eigenvalues from rounding are clipped)."""
    w, V = np.linalg.eigh(R)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T


def generate_channel(cfg, seed, B=None, return_taps=False):
    """Draw B channel realizations, returns H of shape (B, K, Nr, Nt), complex128.

    Taps: G[l] = sqrt(p_l) R_r^(1/2) W[l] R_t^(1/2), with W[l] i.i.d. CN(0, 1) entries.
    Frequency response: H[k] = sum_l G[l] exp(-j 2 pi k l / K) = FFT of the zero-padded taps.
    B defaults to cfg["n_test"]. return_taps=True also returns G, shape (B, L, Nr, Nt) (for tests).
    """
    B = cfg["n_test"] if B is None else B
    L, K, Nr, Nt = cfg["L"], cfg["K"], cfg["Nr"], cfg["Nt"]
    rng = np.random.default_rng(seed)

    W = (rng.standard_normal((B, L, Nr, Nt)) + 1j * rng.standard_normal((B, L, Nr, Nt))) / np.sqrt(2)
    Rr_half = _sqrtm_hermitian(exp_corr(Nr, cfg["rho_r"]))
    Rt_half = _sqrtm_hermitian(exp_corr(Nt, cfg["rho_t"]))
    G = np.sqrt(pdp(cfg))[None, :, None, None] * (Rr_half @ W @ Rt_half)

    H = np.fft.fft(G, n=K, axis=1)      # numpy's FFT uses exp(-j 2 pi k l / K), as required
    return (H, G) if return_taps else H


def generate_channel_per_tap(cfg, seed, rho_t_taps, rho_r_taps, B=None):
    """Non-separable channel (derivations PDF A13; proposal Exp. 5): tap l has its own spatial correlation,
    G[l] = sqrt(p_l) R_r,l^(1/2) W[l] R_t,l^(1/2), with R_t,l = exp_corr(Nt, rho_t_taps[l]) etc.
    Uses the same random draws W as generate_channel, so equal coefficients for all taps give the same H.
    Returns H of shape (B, K, Nr, Nt).
    """
    B = cfg["n_test"] if B is None else B
    L, K, Nr, Nt = cfg["L"], cfg["K"], cfg["Nr"], cfg["Nt"]
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((B, L, Nr, Nt)) + 1j * rng.standard_normal((B, L, Nr, Nt))) / np.sqrt(2)
    Rr_half = np.stack([_sqrtm_hermitian(exp_corr(Nr, rho_r_taps[l])) for l in range(L)])   # (L, Nr, Nr)
    Rt_half = np.stack([_sqrtm_hermitian(exp_corr(Nt, rho_t_taps[l])) for l in range(L)])   # (L, Nt, Nt)
    G = np.sqrt(pdp(cfg))[None, :, None, None] * (Rr_half[None] @ W @ Rt_half[None])
    return np.fft.fft(G, n=K, axis=1)


def joint_cov_per_tap(cfg, rho_t_taps, rho_r_taps):
    """Covariance of stack_h(H) for the per-tap model: R_h = sum_l p_l (f_l f_l^H) kron (R_t,l^T kron R_r,l)."""
    K, L, Nr, Nt = cfg["K"], cfg["L"], cfg["Nr"], cfg["Nt"]
    p = pdp(cfg)
    F = np.exp(-2j * np.pi * np.outer(np.arange(K), np.arange(L)) / K)
    R = np.zeros((K * Nt * Nr, K * Nt * Nr), dtype=complex)
    for l in range(L):
        S_l = np.kron(exp_corr(Nt, rho_t_taps[l]).T, exp_corr(Nr, rho_r_taps[l]))
        R += p[l] * np.kron(np.outer(F[:, l], F[:, l].conj()), S_l)
    return R


def stack_h(H):
    """Stack H (B, K, Nr, Nt) into h (B, K*Nt*Nr): subcarrier outermost, then column-major vec(H[k])."""
    return H.transpose(0, 1, 3, 2).reshape(H.shape[0], -1)
