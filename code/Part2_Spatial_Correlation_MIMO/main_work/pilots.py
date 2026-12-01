"""Pilots and noisy observations (conventions PDF v1.1, Section 5; derivations PDF B1, B2, B5).

Time-orthogonal pilots: N_t pilot OFDM symbols; in symbol t only Tx t transmits, on the comb
P = {0, D, 2D, ...}. After dividing by the known unit-modulus pilot symbol the observations are
    y = A h + n,   A = S_P kron I_{Nt*Nr},   n ~ CN(0, sigma2 I)
in the same order as h (pilot subcarrier outermost, then t, then r).
"""
import numpy as np


def generate_pilots(cfg):
    """Returns pilot_idx (|P|,), x_pilot (|P|,) and the observation matrix A (|P|*Nt*Nr, K*Nt*Nr)."""
    K, NtNr = cfg["K"], cfg["Nt"] * cfg["Nr"]
    pilot_idx = np.arange(0, K, cfg["D"])
    x_pilot = np.full(len(pilot_idx), cfg["pilot_value"], dtype=complex)
    S_P = np.eye(K)[pilot_idx]                           # selects the pilot rows of I_K
    A = np.kron(S_P, np.eye(NtNr))
    return pilot_idx, x_pilot, A


def observe(h, A, sigma2, seed):
    """Normalised pilot observations y = A h + n, n ~ CN(0, sigma2 I). h: (B, N) or (N,).

    The pilot symbol is already divided out: with |x| = 1 this leaves the noise CN(0, sigma2)
    (derivations PDF B1). The noise is sqrt(sigma2) times a fixed standard draw for a given seed,
    so the same seed gives the same noise at every SNR (common noise, derivations PDF B5).
    """
    h = np.asarray(h)
    y_clean = h @ A.T
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal(y_clean.shape) + 1j * rng.standard_normal(y_clean.shape)) / np.sqrt(2)
    return y_clean + np.sqrt(sigma2) * w
