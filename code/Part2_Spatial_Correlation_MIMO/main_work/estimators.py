"""Channel estimators (conventions PDF, Section 5).

Observation model: y = A h + n, n ~ CN(0, sigma2 I). Batches: y has shape (B, M) or (M,).
"""
import numpy as np


def estimate_lmmse(y, A, R, sigma2):
    """LMMSE estimate h_hat = R A^H (A R A^H + sigma2 I)^(-1) y.

    R is the channel covariance the receiver *assumes*: the true one gives the oracle LMMSE,
    an estimated one gives the plug-in LMMSE. Uses np.linalg.solve; no explicit inverse.
    (Savaux & Louet 2017, eqs. 6-7 and 20; eq. 24 for MIMO.)
    """
    y = np.asarray(y)
    single = y.ndim == 1
    Y = y[None, :] if single else y                       # (B, M)
    RAh = R @ A.conj().T                                  # (N, M)
    C = A @ RAh + sigma2 * np.eye(A.shape[0])             # (M, M), Hermitian positive definite
    H_hat = (RAh @ np.linalg.solve(C, Y.T)).T             # (B, N)
    return H_hat[0] if single else H_hat


def estimate_lmmse_kron(y, cfg, R_f, S, sigma2):
    """Same result as estimate_lmmse(y, A, kron(R_f, S), sigma2) for our pilots A = S_P kron I_N, but computed
    from the eigen-decompositions of the small factors (derivations PDF D4). Needs sigma2 > 0.

    R_f: (K, K) frequency factor; S: (N, N) spatial factor with N = Nt*Nr (e.g. kron(R_t.T, R_r), or I for
    frequency-only). y: (B, |P|*N) or (|P|*N,). Returns h_hat in the stacked order of h.
    """
    K, N = cfg["K"], cfg["Nt"] * cfg["Nr"]
    P = np.arange(0, K, cfg["D"])
    y = np.asarray(y)
    Y = np.atleast_2d(y).reshape(-1, len(P), N)                       # Y[b, p, a] = y[b, p*N + a]
    lam, U = np.linalg.eigh(R_f[np.ix_(P, P)])                        # S_P R_f S_P^T = U diag(lam) U^H
    mu, V = np.linalg.eigh(S)                                         # S = V diag(mu) V^H
    # Batched matrix products (np.matmul broadcasts over the batch axis). A 3-operand np.einsum without
    # optimize=True loops over all index combinations and was slower than the full LMMSE (LOG.md Entry 10).
    Z = U.conj().T @ Y @ V.conj()                                     # U^H Y conj(V)
    Z = Z / (lam[:, None] * mu[None, :] + sigma2)                     # divide by G[i, j] = lam_i mu_j + sigma2
    W = U @ Z @ V.T                                                   # U Z V^T
    H_hat = R_f[:, P] @ W @ S.T                                       # (R_f S_P^T) W S^T
    out = H_hat.reshape(H_hat.shape[0], -1)
    return out[0] if y.ndim == 1 else out


def ls_interp_matrix(cfg):
    """K x |P| matrix M of linear interpolation from the pilot comb to all K subcarriers.

    Column j is np.interp applied to the j-th unit vector, so M @ v == np.interp(k, P, v) for any v.
    Beyond the last pilot np.interp holds the last value (agreed band-edge rule, derivations PDF B4).
    M is real, so applying it to complex values interpolates real and imaginary parts separately.
    """
    K = cfg["K"]
    P = np.arange(0, K, cfg["D"])
    return np.column_stack([np.interp(np.arange(K), P, e) for e in np.eye(len(P))])


def estimate_ls_interp(y, cfg):
    """LS at the pilots (h_ls = y, already normalised) + linear interpolation over k per antenna pair.

    y: (B, |P|*Nt*Nr) or (|P|*Nt*Nr,). Returns h_hat in the stacked order of h: (B, K*Nt*Nr) or (K*Nt*Nr,).
    Equivalent to h_hat = (M kron I_{Nt*Nr}) y (linear in y; derivations PDF B4).
    """
    y = np.asarray(y)
    single = y.ndim == 1
    Y = y[None, :] if single else y
    M = ls_interp_matrix(cfg)
    NtNr = cfg["Nt"] * cfg["Nr"]
    Yp = Y.reshape(Y.shape[0], M.shape[1], NtNr)            # (B, |P|, Nt*Nr): one column per antenna pair
    H_hat = np.einsum("kp,bpa->bka", M, Yp).reshape(Y.shape[0], -1)
    return H_hat[0] if single else H_hat


def estimate_spatial_factors(H, sigma2=None):
    """Spatial covariance factors from channel matrices H (..., Nr, Nt): returns (R_t_hat, R_r_hat).

    R_r_hat = mean over all leading axes of H H^H / Nt,  R_t_hat = mean of H^H H / Nr  (NOT H^T conj(H),
    which estimates R_t^T; derivations PDF C8). Each is normalised to trace = its dimension (C11).

    - Oracle training (true channels): call with sigma2=None. Unbiased (C8).
    - Practical training (noisy LS estimates H + E, E ~ CN(0, sigma2) i.i.d.): pass sigma2. Then sigma2*I is
      subtracted before normalising, and the result is projected onto the PSD cone (C12, C13). Without the
      correction the estimate tends to (R + sigma2 I)/(1 + sigma2) (C9).
      IMPORTANT: the noise is i.i.d. CN(0, sigma2) only at the PILOT subcarriers. Use ls_at_pilots(y, cfg),
      not interpolated estimates, as input when sigma2 is given.
    """
    Nr, Nt = H.shape[-2], H.shape[-1]
    Hm = H.reshape(-1, Nr, Nt)
    Hh = Hm.conj().transpose(0, 2, 1)
    R_r = np.mean(Hm @ Hh, axis=0) / Nt
    R_t = np.mean(Hh @ Hm, axis=0) / Nr
    if sigma2 is not None:
        R_r = project_psd(R_r - sigma2 * np.eye(Nr))
        R_t = project_psd(R_t - sigma2 * np.eye(Nt))
    return R_t * (Nt / np.trace(R_t).real), R_r * (Nr / np.trace(R_r).real)


def ls_at_pilots(y, cfg):
    """LS channel estimates at the pilot subcarriers only, as matrices: (B, |P|, Nr, Nt).

    y is the normalised observation from pilots.observe (shape (B, |P|*Nt*Nr), order: pilot, then t, then r).
    At the pilots the LS error is exactly i.i.d. CN(0, sigma2) (derivations PDF B1, B2), which is what the
    bias correction in estimate_spatial_factors(..., sigma2) assumes.
    """
    y = np.atleast_2d(y)
    Nt, Nr = cfg["Nt"], cfg["Nr"]
    return y.reshape(y.shape[0], -1, Nt, Nr).transpose(0, 1, 3, 2)


def project_psd(X):
    """Nearest Hermitian PSD matrix in Frobenius norm: clip negative eigenvalues of the Hermitian part to 0
    (derivations PDF C13; the 'principled PSD projection' asked for in proposal Sec. 5.4)."""
    Xh = (X + X.conj().T) / 2
    w, V = np.linalg.eigh(Xh)
    return (V * np.clip(w, 0, None)) @ V.conj().T


def kron_approx(R, n, m):
    """Best Frobenius-norm fit R ~ A kron B with A (n x n), B (m x m) (Van Loan-Pitsianis; derivations PDF C10).

    Returns (A, B), scaled so that tr(A) = n (the scale is otherwise arbitrary, C11) and made Hermitian.
    Examples in our ordering:  kron_approx(R_h, K, Nt*Nr) -> (R_f, R_t^T kron R_r);
                               kron_approx(R_t^T kron R_r, Nt, Nr) -> (R_t^T, R_r).
    """
    Rr = R.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(n * n, m * m)   # block (i,j) -> row (i,j)
    U, s, Vh = np.linalg.svd(Rr)
    A = np.sqrt(s[0]) * U[:, 0].reshape(n, n)
    B = np.sqrt(s[0]) * Vh[0, :].reshape(m, m)
    c = np.trace(A)                                                          # fix scale and common phase
    A, B = A * (n / c), B * (c / n)
    return (A + A.conj().T) / 2, (B + B.conj().T) / 2
