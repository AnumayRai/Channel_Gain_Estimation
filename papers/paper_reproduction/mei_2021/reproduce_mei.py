"""Reproduce Mei et al. (2021), "LMMSE channel estimation for OFDM systems with channel correlation
function selection", IET Communications 15:2159-2175, doi:10.1049/cmu2.12250.

Figures reproduced
  Fig. 4  : fuzzy bound B_0.25 versus sequence length K (analytic, eqs. (17)-(20)).
  Fig. 9  : scenario I  -- MSE vs SNR: LS, LMMSE with robust / accurate CCF, proposed method with a
            complete and an incomplete candidate set Omega (no timing offset).
  Fig. 13 : scenario IV -- MSE vs SNR: robust LMMSE with tau_max = K_CP, K_CP/4, K_CP/16 and the
            proposed method choosing among those (plus timing-shifted versions), timing offset present.

Setup (Sec. 6, Tables 1-2): 512-point FFT, CP 128 samples, sample time 0.1 us, K = 408 used subcarriers,
block pilot (every used subcarrier is a pilot), one OFDM symbol, ITU-R Office B / Pedestrian A / Pedestrian B
channels chosen at random per realization, 100 channel realizations x 100 noise draws per SNR.

For every FIXED linear estimator W (LS, LMMSE with any assumed CCF) we also compute the exact MSE
    MSE = [tr((W - I) R (W - I)^H) + sigma^2 tr(W W^H)] / K,   R = TRUE covariance,
and overlay it on the Monte Carlo points (they must agree). The proposed method picks W from the data,
so it has no closed form and is Monte Carlo only.

Run:  python reproduce_mei.py      (from any folder; about 1 minute)
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import integrate, stats
from scipy.linalg import toeplitz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "code" / "Part2_Spatial_Correlation_MIMO" / "main_work"))
from metrics import linear_estimator_mse          # noqa: E402  exact MSE of any linear estimator

PDF = HERE.parents[2] / "papers" / "Mei_2021_LMMSE_correlation_function_selection.pdf"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]

# ---------------- paper parameters (Table 1, Table 2, Sec. 6) ----------------
N_FFT, N_CP, K = 512, 128, 408          # FFT size, CP length (samples), used subcarriers
TS_NS = 100.0                           # sample time 0.1 us
MODELS = {                              # ITU-R channel models, Table 2: delays (ns), powers (dB)
    "Office B":     ([0, 100, 200, 300, 500, 700],       [0, -3.6, -7.2, -10.8, -18.0, -25.5]),
    "Pedestrian A": ([0, 110, 190, 410],                 [0, -9.7, -19.2, -22.8]),
    "Pedestrian B": ([0, 200, 800, 1200, 2300, 3700],    [0, -0.9, -4.9, -8.0, -7.8, -23.9]),
}
NAMES = list(MODELS)
SNR_DB = np.arange(0, 21, 2)
N_CH, N_NOISE = 100, 100                # 100 channel realizations x 100 noise draws per SNR (Sec. 6)
STO_MAX = 10                            # timing error uniform on {-10, ..., 0} samples (Sec. 6, scenario II)
SEED_CH9, SEED_N9, SEED_CH13, SEED_N13 = 0, 2000, 1, 2001

# SNR definition (assumption, see README): signal power is measured in the time domain over the whole
# 512-point FFT while only 408 subcarriers carry (unit-power) data, so the per-subcarrier noise variance is
# sigma^2 = (K / N_FFT) / SNR. This is what makes LS MSE = 0.80 at 0 dB, as in the paper's Fig. 9.
SNR_SCALE = K / N_FFT

# ---------------- values read from the published figures (by pixel, 300-dpi render) ----------------
# Fig. 9/13: log axis, one decade = 180 px (Fig. 9) / 248 px (Fig. 13). Each value = straight-line fit of the
# coloured curve between markers, evaluated at the marker. Reading uncertainty about +-5 % (+-0.2 dB);
# NaN = hidden (inset of Fig. 9, or green curve exactly under the red one).
PAPER9 = {
    "LS":               [0.807, 0.509, 0.321, 0.2025, 0.1278, 0.0806, 0.0508, 0.0321, 0.0202, 0.01276, 0.00805],
    "robust":           [0.182, 0.1227, 0.0801, 0.0512, 0.0327, 0.0208, 0.0131, 0.00827, 0.00522, 0.00329, 0.00208],
    "prop_incomplete":  [0.0567, 0.0409, np.nan, 0.01865, 0.01217, 0.00768, 0.00481, 0.00304, 0.00192, 0.00121, 0.00076],
    "prop_complete":    [0.00974, 0.00637, 0.00408, 0.00262, 0.00167, 0.00105, 0.00065, 0.00040, np.nan, np.nan, np.nan],
    "accurate":         [0.00898, 0.00590, 0.00382, 0.00248, 0.00158, 0.000993, 0.000614, 0.000379, 0.000241, 0.000155, 0.0000972],
}
PAPER13 = {
    "tau=K_CP":    [0.173, 0.1159, 0.0767, 0.0498, 0.0319, 0.0205, 0.01309, 0.00831, 0.00528, 0.00335, 0.00213],
    "tau=K_CP/4":  [0.0514, 0.0332, 0.0215, 0.01393, 0.00914, 0.00606, 0.00402, 0.00274, 0.00195, 0.00142, 0.00106],
    "tau=K_CP/16": [0.279, 0.277, 0.274, 0.271, 0.268, 0.266, 0.263, 0.263, 0.264, 0.264, 0.266],
    "proposed":    [0.0326, 0.0222, 0.01495, 0.01002, 0.00672, 0.0045, 0.0030, 0.0020, 0.00133, 0.00088, 0.00058],
}
# Fig. 4: linear axis, 0.05 per 413 px, reading error about +-0.001; K = 165 is the paper's own data tip.
PAPER4_K = [60, 100, 165, 260, 360, 460, 560, 660]
PAPER4_B = [0.157, 0.1255, 0.099, 0.0802, 0.0687, 0.0610, 0.0556, 0.0515]


# ---------------- channel correlation functions (CCFs) ----------------
def pdp_cov(delays_samples, powers_lin):
    """True K x K covariance of h for a tapped-delay-line channel: R = F diag(p) F^H with
    F[k, l] = exp(-j 2 pi k tau_l / N_FFT), p normalised so that E|h_k|^2 = 1 (fractional delays allowed)."""
    p = np.asarray(powers_lin, float) / np.sum(powers_lin)
    F = np.exp(-2j * np.pi * np.outer(np.arange(K), delays_samples) / N_FFT)
    return (F * p) @ F.conj().T


def model_cov(name, shift=0):
    """Covariance of the ITU-R model `name`, all delays shifted by `shift` samples (timing offset)."""
    d, pdb = MODELS[name]
    return pdp_cov(np.array(d) / TS_NS + shift, 10 ** (np.array(pdb) / 10))


def robust_cov(tau_max, shift=0):
    """Robust CCF, eq. (8). The paper describes it as "the fast Fourier transform (FFT) of a uniform PDP", i.e. a
    DISCRETE uniform PDP: one equal-power tap at every sample delay shift, shift+1, ..., shift+tau_max-1.
    (Checked against Fig. 9: this form matches the published robust-LMMSE curve within 0.12 dB; the continuous form
    below is 1.5-2.1 dB worse, so it is kept only as a recorded alternative.)"""
    return pdp_cov(np.arange(tau_max) + shift, np.ones(tau_max))


def robust_cov_continuous(tau_max, shift=0):
    """Alternative (NOT used for the figures): continuous uniform PDP on [shift, shift + tau_max] samples.
    r(dk) = exp(-j2pi dk shift/N) (1 - exp(-j2pi dk tau_max/N)) / (j2pi dk tau_max/N), r(0) = 1."""
    x = 2 * np.pi * np.arange(K) * tau_max / N_FFT
    r = np.ones(K, complex)
    r[1:] = (1 - np.exp(-1j * x[1:])) / (1j * x[1:])
    r *= np.exp(-2j * np.pi * np.arange(K) * shift / N_FFT)
    return toeplitz(r, r.conj())


def lmmse_matrix(R, sigma2):
    """W = R (R + sigma^2 I)^-1 (eq. (6), block pilots: A = I). Uses solve, no explicit inverse:
    W^H = (R + s2 I)^-1 R because both matrices are Hermitian."""
    return np.linalg.solve(R + sigma2 * np.eye(len(R)), R).conj().T


def exact_mse(W, R_true, sigma2):
    """Exact per-subcarrier MSE of the linear estimator h_hat = W h_LS (h_LS = h + n)."""
    return linear_estimator_mse(W, np.eye(K), R_true, sigma2) / K


# ---------------- channel and noise generation ----------------
def draw_channels(seed, sto):
    """N_CH channels; model chosen uniformly at random, Rayleigh taps with the model's PDP.
    With sto=True a timing offset theta ~ U{-10..0} delays every path by |theta| samples (see README)."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(NAMES), N_CH)
    shifts = rng.integers(0, STO_MAX + 1, N_CH) if sto else np.zeros(N_CH, int)
    H = np.empty((K, N_CH), complex)
    for b in range(N_CH):
        d, pdb = MODELS[NAMES[labels[b]]]
        p = 10 ** (np.array(pdb) / 10)
        p /= p.sum()
        g = np.sqrt(p / 2) * (rng.standard_normal(len(p)) + 1j * rng.standard_normal(len(p)))
        tau = np.array(d) / TS_NS + shifts[b]
        H[:, b] = np.exp(-2j * np.pi * np.outer(np.arange(K), tau) / N_FFT) @ g
    return H, labels, shifts


def unit_noise(seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((K, N_CH * N_NOISE)) + 1j * rng.standard_normal((K, N_CH * N_NOISE))) / np.sqrt(2)


# ---------------- the proposed estimator (Sec. 4-5, simplified comparison eq. (23)) ----------------
G1, G2 = np.arange(0, K, 2), np.arange(1, K, 2)   # two interleaved, uniformly spaced groups (Fig. 6)


def sampled_noise_mse(R, sigma2, Y):
    """xi of eq. (23) for every column of Y (LS estimates): interpolate group 1 from group 2 and vice versa
    with the candidate CCF, and measure the distance to the LS values."""
    P12 = np.linalg.solve(R[np.ix_(G2, G2)] + sigma2 * np.eye(len(G2)), R[np.ix_(G2, G1)]).conj().T
    P21 = np.linalg.solve(R[np.ix_(G1, G1)] + sigma2 * np.eye(len(G1)), R[np.ix_(G1, G2)]).conj().T
    e1 = P12 @ Y[G2] - Y[G1]
    e2 = P21 @ Y[G1] - Y[G2]
    return (np.sum(np.abs(e1) ** 2, 0) + np.sum(np.abs(e2) ** 2, 0)) / K


def proposed(cands, sigma2, Y):
    """Algorithm 1: pick per OFDM symbol the candidate with the smallest xi, then LMMSE with it (eq. (11))."""
    xi = np.array([sampled_noise_mse(R, sigma2, Y) for R in cands])
    sel = np.argmin(xi, axis=0)
    H_hat = np.empty_like(Y)
    for n, R in enumerate(cands):
        cols = sel == n
        if cols.any():
            H_hat[:, cols] = lmmse_matrix(R, sigma2) @ Y[:, cols]
    return H_hat, sel


def mse(H_hat, H):
    return float(np.mean(np.abs(H_hat - H) ** 2))   # per subcarrier; = NMSE since E|h_k|^2 = 1


# ---------------- Fig. 9: scenario I ----------------
def run_fig9():
    H, labels, _ = draw_channels(SEED_CH9, sto=False)
    Hrep = np.repeat(H, N_NOISE, axis=1)                    # each channel used with 100 noise draws
    lab = np.repeat(labels, N_NOISE)
    Z = unit_noise(SEED_N9)
    R_true = [model_cov(n) for n in NAMES]
    R_rob = robust_cov(N_CP)                                # tau_max = CP length
    w = np.bincount(labels, minlength=3) / N_CH             # realised model frequencies
    omegas = {"prop_complete": R_true + [R_rob],            # Omega = models' CCFs + robust CCF (Sec. 5.1.1)
              "prop_incomplete": [R_true[0], R_true[1], R_rob],
              "prop_incomplete_no_robust": [R_true[0], R_true[1]]}
    mc = {k: [] for k in ["LS", "robust", "accurate", *omegas]}
    ex = {k: [] for k in ["LS", "robust", "accurate", "ideal_selection_incomplete", "robust_continuous_alternative"]}
    picks = {k: [] for k in omegas}
    for snr in SNR_DB:
        s2 = SNR_SCALE / 10 ** (snr / 10)
        Y = Hrep + np.sqrt(s2) * Z                          # LS estimates, eq. (21): h_LS = h + n
        mc["LS"].append(mse(Y, Hrep))
        W_rob = lmmse_matrix(R_rob, s2)
        mc["robust"].append(mse(W_rob @ Y, Hrep))
        Ws = [lmmse_matrix(R, s2) for R in R_true]
        Hacc = np.empty_like(Y)
        for m in range(3):
            Hacc[:, lab == m] = Ws[m] @ Y[:, lab == m]
        mc["accurate"].append(mse(Hacc, Hrep))
        for k, cands in omegas.items():
            Hh, sel = proposed(cands, s2, Y)
            mc[k].append(mse(Hh, Hrep))
            picks[k].append([np.bincount(sel[lab == m], minlength=len(cands)).tolist() for m in range(3)])
        # exact values, conditional on the realised model labels (weights w)
        ex["LS"].append(s2)
        ex["robust"].append(sum(w[m] * exact_mse(W_rob, R_true[m], s2) for m in range(3)))
        W_cont = lmmse_matrix(robust_cov_continuous(N_CP), s2)
        ex["robust_continuous_alternative"].append(sum(w[m] * exact_mse(W_cont, R_true[m], s2) for m in range(3)))
        ex["accurate"].append(sum(w[m] * exact_mse(Ws[m], R_true[m], s2) for m in range(3)))
        # best possible choice inside the incomplete Omega if the selector were perfect (reference only)
        Wi = [Ws[0], Ws[1], W_rob]
        ex["ideal_selection_incomplete"].append(
            sum(w[m] * min(exact_mse(Wc, R_true[m], s2) for Wc in Wi) for m in range(3)))
    return dict(mc=mc, exact=ex, picks=picks, model_counts=np.bincount(labels, minlength=3).tolist())


# ---------------- Fig. 13: scenario IV (timing offset present) ----------------
TAU_MAX = {"tau=K_CP": N_CP, "tau=K_CP/4": N_CP // 4, "tau=K_CP/16": N_CP // 16}


def run_fig13():
    H, labels, shifts = draw_channels(SEED_CH13, sto=True)
    Hrep = np.repeat(H, N_NOISE, axis=1)
    Z = unit_noise(SEED_N13)
    # Omega: robust CCFs for the three tau_max, plus versions for timing errors -5..-1 (paths delayed 1..5 samples)
    cands = [robust_cov(t, s) for s in range(0, 6) for t in TAU_MAX.values()]
    # true covariance of this data set: average over the realised (model, shift) pairs
    pairs, counts = np.unique(np.stack([labels, shifts]), axis=1, return_counts=True)
    R_mix = sum(c * model_cov(NAMES[m], s) for (m, s), c in zip(pairs.T, counts)) / N_CH
    R_mix_neg = sum(c * model_cov(NAMES[m], -s) for (m, s), c in zip(pairs.T, counts)) / N_CH
    mc = {k: [] for k in [*TAU_MAX, "proposed"]}
    ex = {k: [] for k in TAU_MAX}
    ex_literal_sign = {k: [] for k in TAU_MAX}
    picks = []
    for snr in SNR_DB:
        s2 = SNR_SCALE / 10 ** (snr / 10)
        Y = Hrep + np.sqrt(s2) * Z
        for k, t in TAU_MAX.items():
            W = lmmse_matrix(robust_cov(t), s2)
            mc[k].append(mse(W @ Y, Hrep))
            ex[k].append(exact_mse(W, R_mix, s2))
            ex_literal_sign[k].append(exact_mse(W, R_mix_neg, s2))   # sensitivity: paths advanced instead
        Hh, sel = proposed(cands, s2, Y)
        mc["proposed"].append(mse(Hh, Hrep))
        picks.append(np.bincount(sel, minlength=len(cands)).tolist())
    return dict(mc=mc, exact=ex, exact_if_paths_advanced=ex_literal_sign, picks=picks,
                candidate_order="for shift in 0..5: for tau_max in (128, 32, 8)")


def scan_fig13_sto_range():
    """Investigation (not used for the plots): the paper states the timing-error range [-10, 0] only for scenario II.
    For each range {0..kmax} (paths delayed), exact MSE of the three robust LMMSEs vs the paper at 0/10/20 dB,
    using the expected mixture over the three models (equal weights) and all shifts."""
    idx = [list(SNR_DB).index(x) for x in (0, 10, 20)]
    base = {n: [model_cov(n, s) for s in range(STO_MAX + 1)] for n in NAMES}
    out = {}
    for kmax in range(STO_MAX + 1):
        Rm = sum(base[n][s] for n in NAMES for s in range(kmax + 1)) / (len(NAMES) * (kmax + 1))
        row = {}
        for key, tau in TAU_MAX.items():
            p = np.array([PAPER13[key][i] for i in idx])
            v = np.array([exact_mse(lmmse_matrix(robust_cov(tau), SNR_SCALE / 10 ** (s / 10)), Rm,
                                    SNR_SCALE / 10 ** (s / 10)) for s in (0, 10, 20)])
            row[key] = float(np.max(np.abs(10 * np.log10(v / p))))
        out[kmax] = row
    return out


# ---------------- Fig. 4: fuzzy bound ----------------
def f_fp(alpha, kappa):
    """False comparison probability, eq. (18): E[F_chi2(kappa)((1 - alpha) X)], X ~ chi2(kappa).
    This equals P(X2 <= (1-alpha) X1) for independent chi2(kappa) X1, X2, i.e. the CDF of an
    F(kappa, kappa) variable at 1 - alpha."""
    return stats.f.cdf(1 - alpha, kappa, kappa)


def fuzzy_bound(K_seq, kappa_per_K, eps0=0.25):
    """Eq. (20): B = f_FP^-1(eps0) for sequence length K, kappa = kappa_per_K * K."""
    return np.array([1 - stats.f.ppf(eps0, kappa_per_K * k, kappa_per_K * k) for k in K_seq])


def check_eq17_integral():
    """Check the F-distribution shortcut against direct numerical integration of eq. (17)."""
    worst = 0.0
    for kappa in (60, 330):
        for a in (0.05, 0.15):
            # integrate over the region where chi2(kappa) has its mass (an infinite range makes quad miss the peak)
            upper = kappa + 30 * np.sqrt(2 * kappa)
            val = integrate.quad(lambda z: stats.chi2.cdf((1 - a) * z, kappa) * stats.chi2.pdf(z, kappa),
                                 0, upper, points=[kappa], limit=400)[0]
            worst = max(worst, abs(val - f_fp(a, kappa)))
    return worst


# ---------------- figures ----------------
def crop_paper_figure(page, box, out):
    """Render a PDF page at 300 dpi with pdftoppm and crop the figure box (pixels at 300 dpi)."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", "300", "-f", str(page), "-l", str(page), "-png", str(PDF),
                        str(Path(tmp) / "pg")], check=True, capture_output=True)
        Image.open(next(Path(tmp).glob("pg*.png"))).crop(box).save(out)
    return out


def side_by_side(paper_png, ours_png, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw=dict(width_ratios=[1, 1.1]))
    for ax, img, t in zip(axes, (paper_png, ours_png), ("Paper (original)", "Our reproduction")):
        ax.imshow(Image.open(img))
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", ls=":", lw=0.6, color="#bbbbbb")
    ax.set_facecolor("white")


def plot_fig9(r):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    rows = [("LS", "LS", "v"), ("robust", "LMMSE, robust CCF ($\\tau_{max}$ = CP)", "+"),
            ("prop_incomplete", "Proposed, incomplete $\\Omega$", "D"),
            ("prop_complete", "Proposed, complete $\\Omega$", ">"), ("accurate", "LMMSE, accurate CCF", "o")]
    for (k, lab, mk), c in zip(rows, PAL):
        if k in r["exact"]:
            ax.semilogy(SNR_DB, r["exact"][k], "-", color=c, lw=1.6)
        ax.semilogy(SNR_DB, r["mc"][k], mk, mfc="none", mec=c, ms=7, mew=1.4,
                    ls="none" if k in r["exact"] else "--", color=c, lw=1.0, label=lab)
        ax.semilogy(SNR_DB, PAPER9[k], "x", color="black", ms=5, mew=1.0)
    ax.plot([], [], "-", color="grey", label="exact formula (fixed linear estimators)")
    ax.plot([], [], "x", color="black", label="paper Fig. 9 (digitised)")
    style(ax, "SNR (dB)  [time-domain, 408 of 512 carriers active]", "MSE per subcarrier",
          "Mei et al. Fig. 9: scenario I, 408 carriers, Office B / Ped. A / Ped. B")
    ax.set_ylim(1e-5, 1.5)
    ax.set_xlim(-0.5, 20.5)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(HERE / "fig9_reproduced.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_fig13(r):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    rows = [("tau=K_CP", "LMMSE, first CCF ($\\tau_{max}=K_{CP}$)", "o"),
            ("tau=K_CP/4", "LMMSE, second CCF ($\\tau_{max}=K_{CP}/4$)", "s"),
            ("tau=K_CP/16", "LMMSE, third CCF ($\\tau_{max}=K_{CP}/16$)", "P"),
            ("proposed", "Proposed method (18 candidates)", "v")]
    for (k, lab, mk), c in zip(rows, [PAL[0], PAL[2], PAL[3], PAL[1]]):
        if k in r["exact"]:
            ax.semilogy(SNR_DB, r["exact"][k], "-", color=c, lw=1.6)
        ax.semilogy(SNR_DB, r["mc"][k], mk, mfc="none", mec=c, ms=7, mew=1.4,
                    ls="none" if k in r["exact"] else "--", color=c, lw=1.0, label=lab)
        ax.semilogy(SNR_DB, PAPER13[k], "x", color="black", ms=5, mew=1.0)
    ax.plot([], [], "-", color="grey", label="exact formula (fixed linear estimators)")
    ax.plot([], [], "x", color="black", label="paper Fig. 13 (digitised)")
    style(ax, "SNR (dB)  [time-domain, 408 of 512 carriers active]", "MSE per subcarrier",
          "Mei et al. Fig. 13: scenario IV, timing error U{-10..0} samples")
    ax.set_ylim(1e-4, 1)
    ax.set_xlim(-0.5, 20.5)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(HERE / "fig13_reproduced.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_fig4(K_seq, b_2k, b_k):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(K_seq, b_k, "-", color=PAL[0], lw=2, label="eq. (20) with $\\kappa = K$ (chi-square with K dof)")
    ax.plot(K_seq, b_2k, "--", color=PAL[1], lw=2, label="eq. (20) with $\\kappa = 2K$ (as stated below eq. (17))")
    ax.plot(PAPER4_K, PAPER4_B, "x", color="black", ms=7, mew=1.4, label="paper Fig. 4 (digitised)")
    style(ax, "Sequence length K (subcarriers)", r"Fuzzy bound $B_{0.25}$",
          r"Mei et al. Fig. 4: fuzzy bound for $\varepsilon_0 = 0.25$")
    ax.set_xlim(60, 660)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "fig4_reproduced.png", dpi=150, facecolor="white")
    plt.close(fig)


def compare(paper, ours):
    """Ratio ours/paper in dB per SNR point (NaN where the paper curve is hidden)."""
    p, o = np.array(paper, float), np.array(ours, float)
    return np.round(10 * np.log10(o / p), 2)


def main():
    t0 = time.time()
    # Fig. 4 (analytic)
    K_seq = np.arange(60, 661)
    b_2k, b_k = fuzzy_bound(K_seq, 2), fuzzy_bound(K_seq, 1)
    eq17_gap = check_eq17_integral()
    plot_fig4(K_seq, b_2k, b_k)
    fig4_cmp = [dict(K=k, paper=b, kappa_K=float(b_k[k - 60]), kappa_2K=float(b_2k[k - 60]))
                for k, b in zip(PAPER4_K, PAPER4_B)]
    print(f"Fig. 4: B(165) = {b_k[105]:.4f} (kappa=K) vs {b_2k[105]:.4f} (kappa=2K); paper data tip 0.099; "
          f"eq.(17) integral vs F-cdf max gap {eq17_gap:.1e}")

    r9 = run_fig9()
    plot_fig9(r9)
    r13 = run_fig13()
    plot_fig13(r13)

    # Monte Carlo vs exact (fixed linear estimators): must agree
    gap9 = {k: float(np.max(np.abs(np.array(r9["mc"][k]) / np.array(r9["exact"][k]) - 1)))
            for k in ("LS", "robust", "accurate")}
    gap13 = {k: float(np.max(np.abs(np.array(r13["mc"][k]) / np.array(r13["exact"][k]) - 1))) for k in TAU_MAX}
    cmp9 = {k: compare(PAPER9[k], r9["mc"][k]).tolist() for k in PAPER9}
    cmp13 = {k: compare(PAPER13[k], r13["mc"][k]).tolist() for k in PAPER13}
    print("max |MC/exact - 1|  Fig. 9:", {k: f"{v:.1%}" for k, v in gap9.items()},
          " Fig. 13:", {k: f"{v:.1%}" for k, v in gap13.items()})
    for name, c in (("Fig. 9", cmp9), ("Fig. 13", cmp13)):
        print(f"{name}: ours/paper in dB at 0, 10, 20 dB (MC):")
        for k, v in c.items():
            print(f"   {k:28s} {v[0]:+6.2f} {v[5]:+6.2f} {v[10]:+6.2f}")
    print("Fig. 9 incomplete Omega WITHOUT robust CCF (MC):",
          np.array2string(np.array(r9["mc"]["prop_incomplete_no_robust"]), precision=4))
    sto_scan = scan_fig13_sto_range()
    print("Fig. 13 timing-error range scan, max |dB| vs paper (CP, CP/4, CP/16):",
          {k: tuple(round(x, 2) for x in v.values()) for k, v in sto_scan.items()})

    # side-by-side images (paper crop from the PDF, 300 dpi)
    crops = {"fig4": (8, (150, 180, 1560, 1180)), "fig9": (12, (150, 1290, 1570, 2330)),
             "fig13": (15, (480, 180, 2000, 1350))}
    for fig, (page, box) in crops.items():
        paper_png = crop_paper_figure(page, box, HERE / f"{fig}_paper_crop.png")
        side_by_side(paper_png, HERE / f"{fig}_reproduced.png", HERE / f"{fig}_side_by_side.png",
                     f"Mei et al. (2021) {fig.replace('fig', 'Fig. ')}: paper vs reproduction")

    runtime = time.time() - t0
    results = dict(
        paper="K. Mei et al., LMMSE channel estimation for OFDM systems with channel correlation function "
              "selection, IET Commun. 15:2159-2175 (2021), doi:10.1049/cmu2.12250",
        config=dict(N_FFT=N_FFT, N_CP=N_CP, K_used=K, sample_time_ns=TS_NS, models=MODELS,
                    snr_db=SNR_DB.tolist(), n_channels=N_CH, n_noise_per_channel=N_NOISE,
                    snr_definition="sigma^2 per subcarrier = (K/N_FFT)/SNR (time-domain SNR, 408/512 active)",
                    mse="mean over subcarriers and realisations of |h_hat - h|^2 (E|h_k|^2 = 1, so = NMSE)",
                    sto="timing error theta ~ U{-10..0}; modelled as delaying all paths by |theta| samples",
                    robust_ccf="eq. (8) as 'FFT of a uniform PDP': discrete taps at 0..tau_max-1 samples "
                               "(continuous form recorded as an alternative in fig9.exact)",
                    omega_fig9="complete: Office B, Ped A, Ped B, robust; incomplete: Office B, Ped A, robust",
                    omega_fig13="robust tau_max in {128, 32, 8}, each also shifted by 1..5 samples (18 cands)",
                    selection="simplified parameter comparison, eq. (23), interleaved groups, known sigma^2"),
        seeds=dict(fig9_channels=SEED_CH9, fig9_noise=SEED_N9, fig13_channels=SEED_CH13, fig13_noise=SEED_N13),
        fig9=dict(monte_carlo=r9["mc"], exact=r9["exact"], selection_counts_per_true_model=r9["picks"],
                  model_counts=r9["model_counts"], paper_digitised=PAPER9, ours_over_paper_dB=cmp9,
                  max_rel_gap_mc_vs_exact=gap9),
        fig13=dict(monte_carlo=r13["mc"], exact=r13["exact"],
                   exact_if_paths_advanced_literal_eq2_sign=r13["exact_if_paths_advanced"],
                   selection_counts=r13["picks"], candidate_order=r13["candidate_order"],
                   paper_digitised=PAPER13, ours_over_paper_dB=cmp13, max_rel_gap_mc_vs_exact=gap13,
                   sto_range_scan_max_abs_dB=sto_scan),
        fig4=dict(eps0=0.25, comparison=fig4_cmp, eq17_integral_vs_Fcdf_max_gap=eq17_gap,
                  paper_data_tip=dict(K=165, B=0.099)),
        paper_reading_uncertainty="Fig. 9/13: about +-5 % (+-0.2 dB), worse where markers overlap; "
                                  "Fig. 4: about +-0.001",
        runtime_s=round(runtime, 1), numpy_version=np.__version__,
    )
    (HERE / "mei_results.json").write_text(json.dumps(results, indent=1, default=float))
    print(f"saved figures and mei_results.json in {runtime:.0f} s")


if __name__ == "__main__":
    main()
