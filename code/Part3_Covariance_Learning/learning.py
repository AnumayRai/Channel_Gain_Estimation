"""Covariance learners (Member 3; proposal Sec. 5, conventions PDF Sec. 6-7).

Two families, each from either training source:
  structured  R_h = R_f kron (R_t^T kron R_r) with a few parameters fitted by the METHOD OF MOMENTS:
              L tap powers p_l (frequency) and one complex coefficient per array side (spatial).
  sample      the sample covariance of the full stacked vector h (no Kronecker or exponential structure).

Training source:
  "true_channels"  H itself is available (idealised; not possible in a real receiver)
  "ls_estimates"   only the noisy pilot observations y are available (practical)

What the learners assume is known: the noise variance sigma2, unit average channel power, and the number of
delay taps L (cfg["L"]; pass a larger L, e.g. the cyclic-prefix length, if only a bound is known).
None of them ever sees a test channel.

Objective / constraints / stopping rule (proposal Sec. 5.3): each parameter solves a moment equation in closed
form (tap powers: non-negative least squares), so there is no iteration, step size or initialisation to tune.
Constraints: p_l >= 0, sum p = 1; |rho| <= RHO_MAX; every returned covariance is Hermitian PSD.
"""
import numpy as np
from scipy.optimize import nnls

from channel import exp_corr, joint_cov, stack_h
from estimators import estimate_spatial_factors, kron_approx, ls_at_pilots, project_psd

RHO_MAX = 0.999


def _dft(K, L):
    """F[k, l] = exp(-j 2 pi k l / K), shape (K, L)."""
    return np.exp(-2j * np.pi * np.outer(np.arange(K), np.arange(L)) / K)


def _pilots(cfg):
    return np.arange(0, cfg["K"], cfg["D"])


def pdp_to_cov(p, K):
    """R_f = F diag(p) F^H."""
    F = _dft(K, len(p))
    return (F * p) @ F.conj().T


def _normalise_pdp(p):
    p = np.clip(np.real(p), 0, None)
    total = p.sum()
    return p / total if total > 0 else np.full(len(p), 1 / len(p))


def learn_pdp_from_channels(H, L):
    """Tap powers from true channels H (B, K, Nr, Nt): g = F^H h / K, p_l = mean |g_l|^2 (normalised)."""
    K = H.shape[1]
    G = np.tensordot(_dft(K, L).conj().T, H, axes=(1, 1)) / K          # (L, B, Nr, Nt)
    return _normalise_pdp(np.mean(np.abs(G) ** 2, axis=(1, 2, 3)))


def learn_pdp_from_pilots(y, cfg, sigma2, L=None):
    """Tap powers from noisy pilot observations only.

    For every antenna pair, E[h_P h_P^H] = F_P diag(p) F_P^H + sigma2 I. Subtract sigma2 I (the noise is exactly
    i.i.d. at the pilots) and solve for p by non-negative least squares. Needs L <= number of pilots.
    """
    L = cfg["L"] if L is None else L
    P = _pilots(cfg)
    if L > len(P):
        raise ValueError(f"{L} taps cannot be identified from {len(P)} pilots")
    H_P = ls_at_pilots(y, cfg)                                          # (B, |P|, Nr, Nt)
    X = H_P.transpose(1, 0, 2, 3).reshape(len(P), -1)                   # one column per (block, antenna pair)
    C = X @ X.conj().T / X.shape[1] - sigma2 * np.eye(len(P))
    F = _dft(cfg["K"], L)[P]
    G = np.stack([np.outer(F[:, l], F[:, l].conj()).ravel() for l in range(L)], axis=1)
    c = C.ravel()
    p, _ = nnls(np.vstack([G.real, G.imag]), np.concatenate([c.real, c.imag]))
    return _normalise_pdp(p)


def fit_exp_rho(R):
    """Method-of-moments fit of the exponential model exp_corr(n, rho) to a correlation matrix R:
    rho = mean of the first superdiagonal, with |rho| clipped to RHO_MAX."""
    n = R.shape[0]
    if n == 1:
        return 0j
    rho = complex(np.mean(np.diag(R, 1)))
    mag = abs(rho)
    return rho if mag <= RHO_MAX else rho * (RHO_MAX / mag)


def learn_structured(cfg, sigma2=None, H=None, y=None, L=None):
    """Structured learner. Give exactly one of H (true channels, (B, K, Nr, Nt)) or y (pilot observations,
    (B, |P|*Nt*Nr), together with sigma2).

    Returns a dict: R (joint covariance), R_f, R_t, R_r, p, rho_t, rho_r, training_source.
    """
    if (H is None) == (y is None):
        raise ValueError("give exactly one of H (true channels) or y (pilot observations)")
    L = cfg["L"] if L is None else L
    if H is not None:
        p = learn_pdp_from_channels(H, L)
        R_t_s, R_r_s = estimate_spatial_factors(H)
        source = "true_channels"
    else:
        if sigma2 is None:
            raise ValueError("sigma2 is needed with pilot observations")
        p = learn_pdp_from_pilots(y, cfg, sigma2, L)
        R_t_s, R_r_s = estimate_spatial_factors(ls_at_pilots(y, cfg), sigma2=sigma2)
        source = "ls_estimates"
    rho_t, rho_r = fit_exp_rho(R_t_s), fit_exp_rho(R_r_s)
    R_f = pdp_to_cov(p, cfg["K"])
    R_t, R_r = exp_corr(cfg["Nt"], rho_t), exp_corr(cfg["Nr"], rho_r)
    return dict(R=joint_cov(R_f, R_t, R_r), R_f=R_f, R_t=R_t, R_r=R_r, p=p,
                rho_t=rho_t, rho_r=rho_r, training_source=source)


def learn_sample_cov(cfg, sigma2=None, H=None, y=None, L=None):
    """Unstructured sample covariance of the stacked vector h. Same arguments as learn_structured.

    true_channels: (1/B) sum h h^H, scaled to unit average power (trace = dimension, as for all learners).
    ls_estimates:  each block is first fitted in the delay domain, g = F_P^+ h_P (uses L only), the sample
                   covariance of g is corrected for the noise, sigma2 (F_P^H F_P)^-1 per antenna pair,
                   projected onto the PSD cone and mapped back to all K subcarriers.
    Returns a dict: R, training_source.
    """
    if (H is None) == (y is None):
        raise ValueError("give exactly one of H (true channels) or y (pilot observations)")
    if H is not None:
        h = stack_h(H)
        R = h.T @ h.conj() / h.shape[0]
        R *= R.shape[0] / np.trace(R).real                              # unit average power
        return dict(R=(R + R.conj().T) / 2, training_source="true_channels")
    if sigma2 is None:
        raise ValueError("sigma2 is needed with pilot observations")
    L = cfg["L"] if L is None else L
    P, N = _pilots(cfg), cfg["Nt"] * cfg["Nr"]
    if L > len(P):
        raise ValueError(f"{L} taps cannot be identified from {len(P)} pilots")
    F = _dft(cfg["K"], L)
    F_pinv = np.linalg.pinv(F[P])                                       # (L, |P|)
    Y = np.atleast_2d(y).reshape(-1, len(P), N)
    g = (F_pinv @ Y).reshape(Y.shape[0], -1)                            # (B, L*N), tap outermost
    C = g.T @ g.conj() / g.shape[0] - sigma2 * np.kron(F_pinv @ F_pinv.conj().T, np.eye(N))
    T = np.kron(F, np.eye(N))                                           # taps -> subcarriers
    R = T @ project_psd(C) @ T.conj().T
    R *= R.shape[0] / np.trace(R).real                                  # unit average power
    return dict(R=(R + R.conj().T) / 2, training_source="ls_estimates")


def rel_error(R_hat, R):
    """Relative Frobenius error ||R_hat - R|| / ||R||."""
    return float(np.linalg.norm(R_hat - R) / np.linalg.norm(R))


def factors(out, cfg):
    """(R_f, R_t, R_r) of a learner's output. The structured learner has them directly; for a full covariance
    they are the best Kronecker fit (Member 2's kron_approx, applied twice)."""
    if "R_f" in out:
        return out["R_f"], out["R_t"], out["R_r"]
    Nt, Nr = cfg["Nt"], cfg["Nr"]
    R_f, S = kron_approx(out["R"], cfg["K"], Nt * Nr)               # S ~ R_t^T kron R_r
    A, B = kron_approx(S, Nt, Nr)
    R_f = R_f * (cfg["K"] / np.trace(R_f).real)
    return R_f, A.T * (Nt / np.trace(A).real), B * (Nr / np.trace(B).real)
