"""Tests for estimators.py (conventions PDF, Section 5)."""
import numpy as np

from estimators import estimate_lmmse
from channel import exp_corr


def random_problem(seed=0, n=6, m=4, B=5):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    R = np.kron(exp_corr(2, 0.5 + 0.3j), exp_corr(3, 0.7))          # Hermitian PD, 6x6
    y = rng.standard_normal((B, m)) + 1j * rng.standard_normal((B, m))
    return A, R, y


def test_lmmse_matches_push_through_form():
    # R A^H (A R A^H + s I)^-1 y  ==  (I + R A^H A / s)^-1 R A^H y / s   (push-through identity)
    A, R, y = random_problem()
    s = 0.3
    h1 = estimate_lmmse(y, A, R, s)
    n = R.shape[0]
    h2 = np.linalg.solve(np.eye(n) + R @ A.conj().T @ A / s, R @ A.conj().T @ y.T / s).T
    assert np.allclose(h1, h2)


def test_lmmse_single_vector_equals_batch_row():
    A, R, y = random_problem()
    hb = estimate_lmmse(y, A, R, 0.1)
    h0 = estimate_lmmse(y[0], A, R, 0.1)
    assert h0.shape == (R.shape[0],)
    assert np.allclose(h0, hb[0])


def test_lmmse_noiseless_full_observation_returns_y():
    # A = I and sigma^2 -> 0: nothing to smooth, LMMSE must return the observation itself.
    _, R, _ = random_problem()
    y = np.random.default_rng(1).standard_normal((3, 6)) + 0j
    assert np.allclose(estimate_lmmse(y, np.eye(6), R, 1e-10), y, atol=1e-6)
