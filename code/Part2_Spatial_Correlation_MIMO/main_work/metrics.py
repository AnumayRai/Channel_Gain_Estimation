"""Error metrics (conventions PDF v1.1, Sections 1 and 6; derivations PDF C2, C2.1).

Agreed NMSE (v1.1): ratio of means,  NMSE = sum_b ||h_hat_b - h_b||^2 / sum_b ||h_b||^2.
It equals the theoretical value tr(C_e)/tr(R) in expectation (derivations PDF C2).
"""
import numpy as np


def nmse(h_true, h_hat):
    """Agreed NMSE: total squared error divided by total channel energy (ratio of means).

    Works for one vector (N,) or a batch (B, N). Returns a float.
    """
    err = np.sum(np.abs(np.asarray(h_hat) - np.asarray(h_true)) ** 2)
    return float(err / np.sum(np.abs(np.asarray(h_true)) ** 2))


def nmse_per_realization(h_true, h_hat):
    """Reference only (the old v1.0 definition): mean over realizations of ||e_b||^2 / ||h_b||^2.

    Not the reported metric: it is biased upward by Jensen's inequality (derivations PDF C2.1).
    """
    h_true, h_hat = np.atleast_2d(h_true), np.atleast_2d(h_hat)
    ratios = np.sum(np.abs(h_hat - h_true) ** 2, axis=1) / np.sum(np.abs(h_true) ** 2, axis=1)
    return float(np.mean(ratios))


def linear_estimator_mse(W, A, R, sigma2):
    """Exact E||W y - h||^2 for ANY linear estimator W when y = A h + n, Cov(h) = R, n ~ CN(0, sigma2 I):
    tr((WA - I) R (WA - I)^H) + sigma2 tr(W W^H)   (derivations PDF C4). Divide by tr(R) for NMSE."""
    E = W @ A - np.eye(A.shape[1])
    return float(np.trace(E @ R @ E.conj().T).real + sigma2 * np.trace(W @ W.conj().T).real)


def theoretical_nmse(R, A, sigma2):
    """Theoretical NMSE of the LMMSE estimator that uses the true covariance R:
    tr(R - R A^H (A R A^H + sigma2 I)^(-1) A R) / tr(R)   (derivations PDF C2). Uses solve, no inverse."""
    C = A @ R @ A.conj().T + sigma2 * np.eye(A.shape[0])
    Ce = R - R @ A.conj().T @ np.linalg.solve(C, A @ R)
    return float(np.trace(Ce).real / np.trace(R).real)
