"""siso_ofdm.py: self-contained SISO-OFDM channel-estimation toolkit (Member 1, conventions v1.4).

Nothing here imports Member 2's code. It builds, from scratch:
  channel     L-tap Rayleigh channel with exponential power-delay profile, frequency response by FFT, R_f = F diag(p) F^H
  pilots      comb pilots k = 0, D, 2D, ..., unit-modulus pilot symbol, noise CN(0, sigma^2), common noise across SNRs
  estimators  LS at pilots, linear interpolation (hold at the band edge; periodic variant), LMMSE (np.linalg.solve)
  theory      exact error of any linear estimator (overall and per subcarrier), closed-form oracle NMSE
  learning    R_f learners from true channels or from noisy pilots (+ a naive learner kept as a counter-example)
  metrics     NMSE (ratio of means, agreed) and the old mean-of-ratios, BER after equalisation (QPSK, zero forcing)

Conventions (Shared_Code_Conventions v1.4): K = 64 (all used), L = 4 (8), p_l ~ exp(-l Ts / tau), Ts = tau = 50 ns,
comb D = 4, pilot (1+j)/sqrt(2), SNR = 1/sigma^2 per subcarrier, seeds: test s, train 1000+s, test noise 2000+s,
train noise 3000+s (BER data/noise: 4000+s, added by Member 1), s = 0..9, 200 test channels per seed.
Channel arrays are (B, K): H[b, k] is the gain on subcarrier k of realization b (SISO = the (B, K, 1, 1) layout squeezed).
"""
import numpy as np
from scipy.optimize import nnls

CODE_VERSION = "member1-siso 1.0 (conventions v1.4)"
CFG = dict(K=64, L=4, Ts=50e-9, tau=50e-9, D=4, pilot_value=(1 + 1j) / np.sqrt(2),
           snr_db=[0, 5, 10, 15, 20, 25, 30], n_seeds=10, n_test=200, n_train=200,
           train_sizes=[5, 10, 20, 50, 100, 200], n_sym_ber=10)
SEED = dict(test=0, train=1000, noise=2000, train_noise=3000, data=4000)


# ------------------------------------------------------------------------------------------------ channel
def pdp(L, Ts=CFG["Ts"], tau=CFG["tau"]):
    """Tap powers p_l proportional to exp(-l Ts / tau), l = 0..L-1, sum = 1."""
    p = np.exp(-np.arange(L) * Ts / tau)
    return p / p.sum()


def rms_delay_spread(p, Ts=CFG["Ts"]):
    l = np.arange(len(p)) * Ts
    return float(np.sqrt(np.sum(p * l ** 2) - np.sum(p * l) ** 2))


def dft_matrix(K, L):
    """F[k, l] = exp(-j 2 pi k l / K), shape (K, L)."""
    return np.exp(-2j * np.pi * np.outer(np.arange(K), np.arange(L)) / K)


def freq_cov(K, p):
    """R_f = F diag(p) F^H: covariance of the frequency response of one antenna pair (unit diagonal when sum p = 1)."""
    F = dft_matrix(K, len(p))
    return (F * p) @ F.conj().T


def gen_taps(p, B, seed):
    """B independent realizations of the taps g_l ~ CN(0, p_l), shape (B, L)."""
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((B, len(p))) + 1j * rng.standard_normal((B, len(p)))) / np.sqrt(2)
    return w * np.sqrt(p)


def taps_to_cfr(g, K):
    """H[k] = sum_l g_l exp(-j 2 pi k l / K): zero-padded FFT along the tap axis. (B, L) -> (B, K)."""
    return np.fft.fft(g, n=K, axis=1)


def gen_channel(cfg, seed, B=None):
    B = cfg["n_test"] if B is None else B
    return taps_to_cfr(gen_taps(pdp(cfg["L"], cfg["Ts"], cfg["tau"]), B, seed), cfg["K"])


# ------------------------------------------------------------------------------------------------ pilots
def pilot_idx(K, D):
    return np.arange(0, K, D)


def identifiable(K, D, L):
    """The L taps are recoverable from noiseless pilots iff |P| >= L (Vandermonde argument)."""
    return len(pilot_idx(K, D)) >= L


def observe(H, cfg, sigma2, seed):
    """Received pilots Y[k] = H[k] X[k] + W[k] at k in P (frequency domain, no IFFT/CP simulated), (B, |P|).
    W = sqrt(sigma2) w with w ~ CN(0, 1) drawn from default_rng(seed): the same draw for every sigma2 (common noise)."""
    P = pilot_idx(cfg["K"], cfg["D"])
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((H.shape[0], len(P))) + 1j * rng.standard_normal((H.shape[0], len(P)))) / np.sqrt(2)
    return H[:, P] * cfg["pilot_value"] + np.sqrt(sigma2) * w


def ls_at_pilots(Y, cfg):
    """LS estimate at the pilots: H_ls = Y / X."""
    return Y / cfg["pilot_value"]


# ------------------------------------------------------------------------------------------------ estimators
def interp_matrix(K, P, mode="hold"):
    """K x |P| matrix of linear interpolation (real and imaginary parts alike). mode 'hold': np.interp rule, the last
    pilot value is held beyond the last pilot (agreed). mode 'periodic': a copy of the first pilot sits at k = K
    (valid here because all K subcarriers are used and H[k + K] = H[k]); a labelled variant."""
    k = np.arange(K)
    cols = []
    for e in np.eye(len(P)):
        if mode == "hold":
            cols.append(np.interp(k, P, e))
        else:
            cols.append(np.interp(k, np.append(P, K), np.append(e, e[0])))
    return np.column_stack(cols)


def ls_interp(h_p, K, P):
    """LS + linear interpolation, realization by realization: np.interp on real and imaginary parts separately."""
    k = np.arange(K)
    return np.array([np.interp(k, P, r.real) + 1j * np.interp(k, P, r.imag) for r in h_p])


def lmmse_filter(R, P, sigma2):
    """W = R[:, P] (R[P, P] + sigma2 I)^-1 as a K x |P| matrix; the system is solved with np.linalg.solve (no inverse)."""
    C = R[np.ix_(P, P)] + sigma2 * np.eye(len(P))
    return np.linalg.solve(C, R[P, :]).conj().T        # R Hermitian, C Hermitian: W^H = C^-1 R[P, :]


def lmmse(h_p, R, P, sigma2):
    """LMMSE estimate of all K subcarriers from LS values at the pilots (B, |P|) -> (B, K), assumed covariance R."""
    return h_p @ lmmse_filter(R, P, sigma2).T


# ------------------------------------------------------------------------------------------------ theory
def _selection(K, P):
    return np.eye(K)[P]


def error_cov(W, K, P, R, sigma2):
    """Error covariance of h_hat = W y with y = A h + n, A = S_P: (WA - I) R (WA - I)^H + sigma2 W W^H."""
    E = W @ _selection(K, P) - np.eye(K)
    return E @ R @ E.conj().T + sigma2 * (W @ W.conj().T)


def nmse_exact(W, K, P, R, sigma2):
    """Exact ratio-of-means NMSE of a linear estimator: tr(C_e) / tr(R)."""
    return float(np.trace(error_cov(W, K, P, R, sigma2)).real / np.trace(R).real)


def nmse_per_subcarrier_exact(W, K, P, R, sigma2):
    C = error_cov(W, K, P, R, sigma2)
    return np.real(np.diag(C)) / np.real(np.diag(R))


def nmse_closed_form(p, n_pilots, snr_lin):
    """Oracle LMMSE: sum_l p_l / (1 + |P| p_l SNR). Valid for D | K, |P| >= L, sum p = 1 (proof in REPORT.md 3.2)."""
    p = np.asarray(p)
    return float(np.sum(p / (1 + n_pilots * p * snr_lin)))


# ------------------------------------------------------------------------------------------------ metrics
def nmse(h, h_hat):
    """Agreed NMSE: ratio of means, sum ||h_hat - h||^2 / sum ||h||^2."""
    return float(np.sum(np.abs(h_hat - h) ** 2) / np.sum(np.abs(h) ** 2))


def nmse_mean_of_ratios(h, h_hat):
    """Old (v1.0) definition, kept only to show the difference: mean over realizations of ||e||^2 / ||h||^2."""
    return float(np.mean(np.sum(np.abs(h_hat - h) ** 2, axis=1) / np.sum(np.abs(h) ** 2, axis=1)))


def nmse_per_subcarrier(h, h_hat):
    return np.sum(np.abs(h_hat - h) ** 2, axis=0) / np.sum(np.abs(h) ** 2, axis=0)


def ber_qpsk(H, h_hat, sigma2, seed, n_sym=10):
    """BER of QPSK (unit-energy Gray symbols) over the channel H with zero-forcing equalisation x_hat = y / h_hat.
    Same bits and noise for every estimator and SNR (seed). h_hat = H gives perfect CSI. SNR = 1/sigma2."""
    B, K = H.shape
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(B, n_sym, K, 2))
    w = (rng.standard_normal((B, n_sym, K)) + 1j * rng.standard_normal((B, n_sym, K))) / np.sqrt(2)
    x = ((1 - 2 * bits[..., 0]) + 1j * (1 - 2 * bits[..., 1])) / np.sqrt(2)
    y = H[:, None, :] * x + np.sqrt(sigma2) * w
    xh = y / h_hat[:, None, :]
    err = (xh.real < 0) != (bits[..., 0] == 1)
    err2 = (xh.imag < 0) != (bits[..., 1] == 1)
    return float((err.sum() + err2.sum()) / (2 * err.size))


def ber_rayleigh_theory(snr_lin):
    """QPSK per-bit error with perfect CSI over Rayleigh fading, E|H|^2 = 1, noise variance 1/snr: 0.5 (1 - sqrt(c / (2 + c)))
    with c = snr (E[Q(sqrt(c X))] for X ~ Exp(1))."""
    return 0.5 * (1 - np.sqrt(snr_lin / (2 + snr_lin)))


# ------------------------------------------------------------------------------------------------ learning R_f
def _tr_norm(R, K):
    return R * (K / np.trace(R).real)


def _cov_from_pdp(p, K):
    return freq_cov(K, p)


def learn_sample_cov(H_train):
    """Sample covariance of channel vectors (B, K): training source 'true_channels'."""
    return _tr_norm((H_train.T @ H_train.conj()) / H_train.shape[0], H_train.shape[1])


def learn_pdp_from_channels(H_train, L):
    """Tap powers from true channels (g = F^H h / K, p_l = mean |g_l|^2, normalised): 'true_channels'. Returns (R_f, p)."""
    K = H_train.shape[1]
    g = H_train @ dft_matrix(K, L).conj() / K
    p = np.mean(np.abs(g) ** 2, axis=0)
    p = p / p.sum()
    return _cov_from_pdp(p, K), p


def learn_pdp_from_pilots(h_p_train, K, P, L, sigma2):
    """Tap powers from NOISY pilot LS estimates only: 'ls_estimates'. L is assumed known.
    C = (1/B) sum h_p h_p^H = F_P diag(p) F_P^H + sigma2 I  ->  subtract sigma2 I (noise is exactly i.i.d. at the pilots),
    solve the linear problem in p with non-negative least squares, normalise sum p = 1. Returns (R_f, p)."""
    B, N = h_p_train.shape
    C = (h_p_train.T @ h_p_train.conj()) / B - sigma2 * np.eye(N)
    F = dft_matrix(K, L)[P]
    G = np.stack([np.outer(F[:, l], F[:, l].conj()).ravel() for l in range(L)], axis=1)
    p, _ = nnls(np.vstack([G.real, G.imag]), np.concatenate([C.ravel().real, C.ravel().imag]))
    p = p / p.sum() if p.sum() > 0 else np.ones(L) / L
    return _cov_from_pdp(p, K), p


def learn_naive(h_p_train, K, P):
    """NAIVE learner (counter-example): sample covariance of LS + interpolated estimates, used as if they were channels.
    Biased by the noise and by the interpolation smoothing; the error does not vanish as B grows."""
    return _tr_norm(*(lambda h: ((h.T @ h.conj()) / h.shape[0], K))(ls_interp(h_p_train, K, P)))
