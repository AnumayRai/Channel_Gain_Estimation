"""Reproduce Morelli & Mengali (2001), "A comparison of pilot-aided channel estimation methods for
OFDM systems", IEEE Trans. Signal Processing 49(12):3065-3073.

Figures reproduced
  Fig. 7  total BMSE vs SNR, N = 2048, 1801 used subcarriers, Np = 151 pilots, L = 40 taps
  Fig. 8  same with Np = 76 pilots
  Fig. 2  per-subcarrier BMSE gamma(n) of MLE and MMSEE, N = 512, 433 used subcarriers, Np = 28, L = 20

Model (paper Sec. II-III): Z = B h + w on the pilot tones, h = CIR (L taps), H = G h on the used tones.
All four estimators are LINEAR in Z:  H_hat = W Z.  For every one of them we compute
  (i)  the exact BMSE per subcarrier  gamma(n) = [ (WB - G) C_h (WB - G)^H + sigma2 W W^H ]_{nn}
  (ii) a Monte Carlo estimate (random CIR + noise),
and for MLE / MMSEE also the paper's own closed forms, eqs. (30), (31), (35), (36).

Run from anywhere:  python reproduce_morelli.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                  # D:\New_SDET_New_Final
sys.path.insert(0, str(HERE.parents[2] / "code" / "Part2_Spatial_Correlation_MIMO" / "main_work"))
from metrics import linear_estimator_mse                # noqa: E402  (independent exact-MSE check)

PDF = ROOT / "papers" / "Morelli_Mengali_2001_pilot_aided_channel_estimation_OFDM.pdf"
COL = dict(MLE="#257de0", MMSEE="#f47230", RRE="#00b894", LE="#f2a600")
MARK = dict(MLE="o", MMSEE="s", RRE="P", LE="D")

SNR_DB = np.arange(0, 31, 2)          # the paper puts its markers every 2 dB
B_MC = 2000                           # Monte Carlo channel realisations per SNR (paper does not say)
SEED_CH, SEED_NOISE = 0, 2000         # Figs. 7/8
SEED_CH2, SEED_NOISE2 = 1, 2001       # Fig. 2
B_MC2 = 20000                         # Fig. 2 Monte Carlo (per-subcarrier values need more draws)

# ---------------- values read from the published figures ----------------
# Page rendered at 300 dpi; marker centres located from the dark-pixel runs in each 2-dB column
# (one decade = 236 px). Reading uncertainty: about +-5 % for isolated markers, +-10 % where two
# markers overlap (MLE/MMSEE above 18 dB, RRE/LE near their crossings, all 0 dB points).
PAPER = {
    "fig7": dict(
        MLE=[0.26, 0.164, 0.103, 0.065, 0.041, 0.026, 0.0167, 0.0103, 0.0066, 0.0042, 0.0026, 0.0016, 0.0010, 0.00063, 0.00040, 0.00025],
        MMSEE=[0.162, 0.114, 0.079, 0.053, 0.035, 0.0233, 0.0149, 0.0093, 0.0060, 0.0038, 0.0025, 0.0016, 0.00099, 0.00063, 0.00040, 0.00025],
        RRE=[0.67, 0.43, 0.27, 0.166, 0.107, 0.067, 0.044, 0.028, 0.018, 0.0116, 0.0080, 0.0057, 0.0040, 0.0031, 0.0024, 0.0021],
        LE=[0.52, 0.40, 0.30, 0.205, 0.139, 0.092, 0.060, 0.039, 0.025, 0.0158, 0.0101, 0.0066, 0.0042, 0.0028, 0.00185, 0.00128]),
    "fig8": dict(
        MLE=[0.51, 0.32, 0.202, 0.126, 0.081, 0.051, 0.032, 0.0203, 0.0130, 0.0082, 0.0050, 0.0031, 0.0020, 0.00125, 0.00078, 0.00050],
        MMSEE=[0.27, 0.192, 0.135, 0.094, 0.064, 0.043, 0.028, 0.0183, 0.0117, 0.0075, 0.0048, 0.0031, 0.0020, 0.00125, 0.00078, 0.00050],
        RRE=[0.69, 0.44, 0.29, 0.187, 0.125, 0.087, 0.060, 0.046, 0.036, 0.0295, 0.0257, 0.0233, 0.0217, 0.0208, 0.0201, 0.0195],
        LE=[0.51, 0.40, 0.30, 0.21, 0.138, 0.092, 0.060, 0.0385, 0.025, 0.0161, 0.0104, 0.0069, 0.0047, 0.0032, 0.0023, 0.0017]),
    # Fig. 2 (linear y-axis, 1 px = 2.2e-4): a few characteristic values, uncertainty about +-0.002
    "fig2": dict(MLE_peak=0.124, MLE_peak_n=-207, MLE_middle=0.064, MLE_at_edge_n216=0.10,
                 MMSEE_peak=0.081, MMSEE_peak_n=-204, MMSEE_middle=0.063,
                 # thin MMSEE line read column by column near the left band edge (n, value)
                 MMSEE_edge_profile=[[-212, 0.0731], [-210, 0.0741], [-208, 0.0776], [-206, 0.0800],
                                     [-204, 0.0818], [-200, 0.0793], [-190, 0.0670], [-184, 0.0673],
                                     [-180, 0.0685]]),
}


# ---------------- system model (paper Sec. II-III) ----------------
def make_system(N, Na, pilots, L, normalise_pdp=True):
    """Return G (used tones x L), B (pilots x L), C_h diagonal (L,).
    [G]_{n,k} = exp(-j 2 pi n k / N), |n| <= Na  (eq. 11);  [B]_{m,k} = exp(-j 2 pi k i_m / N)  (eq. 6).
    PDP: E|h_k|^2 = exp(-k/10) (eq. 44), normalised to sum 1 so that E|H(n)|^2 = 1 (Sec. V-A vii)."""
    n = np.arange(-Na, Na + 1)
    k = np.arange(L)
    G = np.exp(-2j * np.pi * np.outer(n, k) / N)
    B = np.exp(-2j * np.pi * np.outer(pilots, k) / N)
    c = np.exp(-k / 10.0)
    if normalise_pdp:
        c = c / c.sum()
    return dict(N=N, Na=Na, n=n, pilots=np.asarray(pilots), L=L, G=G, B=B, c=c)


def W_mle(s):
    """MLE, eqs. (13)-(14): h = D^{-1} B^H Z, D = B^H B; H = G h."""
    B = s["B"]
    return s["G"] @ np.linalg.solve(B.conj().T @ B, B.conj().T)


def W_mmse(s, sigma2):
    """MMSEE, eqs. (19)-(20): h = V^{-1} B^H Z, V = sigma2 C_h^{-1} + D.
    C_h is diagonal, so C_h^{-1} is just 1 / (tap powers) -- no matrix inverse is formed."""
    B = s["B"]
    V = sigma2 * np.diag(1.0 / s["c"]) + B.conj().T @ B
    return s["G"] @ np.linalg.solve(V, B.conj().T)


def W_rre(s):
    """Rinne-Renfors, eq. (48): piecewise-linear interpolation between neighbouring pilots.
    Column m of W = linear interpolation of the unit vector e_m (pilots cover both band edges here)."""
    P = len(s["pilots"])
    return np.stack([np.interp(s["n"], s["pilots"], np.eye(P)[m]) for m in range(P)], axis=1)


def W_le(s, sigma2):
    """Li, eqs. (49)-(50) for a static channel: truncated cardinal (sinc) interpolation,
    p_LE(n) = 1/(1+sigma2) * sin(pi n / Delta) / (pi n / Delta), centred on each pilot i_m."""
    delta = s["pilots"][1] - s["pilots"][0]
    return np.sinc((s["n"][:, None] - s["pilots"][None, :]) / delta) / (1.0 + sigma2)


def estimators(s, sigma2):
    return dict(MLE=W_mle(s), MMSEE=W_mmse(s, sigma2), RRE=W_rre(s), LE=W_le(s, sigma2))


# ---------------- exact MSE of a linear estimator ----------------
def exact_gamma(W, s, sigma2):
    """Per-subcarrier BMSE of H_hat = W Z (C_h diagonal):
    gamma(n) = sum_k |[WB - G]_{nk}|^2 c_k + sigma2 sum_m |W_{nm}|^2."""
    E = W @ s["B"] - s["G"]
    return (np.abs(E) ** 2) @ s["c"] + sigma2 * np.sum(np.abs(W) ** 2, axis=1)


def paper_closed_forms(s, sigma2):
    """The paper's own formulas: gamma(n) from eqs. (30)/(35) and Gamma from eqs. (31)/(36), (32).
    gamma(n) = sigma2 * g_n M^{-1} g_n^H with M = D (MLE) or V (MMSEE); Gamma = sigma2 tr(M^{-1} Q)."""
    B, G, N = s["B"], s["G"], s["N"]
    P = 2 * s["Na"] + 1
    D = B.conj().T @ B
    V = sigma2 * np.diag(1.0 / s["c"]) + D
    k = np.arange(s["L"])
    dm = k[None, :] - k[:, None]                                    # Q[k, m] = q(m - k), eq. (32)
    with np.errstate(invalid="ignore", divide="ignore"):
        Q = np.sin(np.pi * P * dm / N) / (P * np.sin(np.pi * dm / N))
    Q[dm == 0] = 1.0
    out = {}
    for name, M in (("MLE", D), ("MMSEE", V)):
        gamma_n = sigma2 * np.real(np.sum(G * np.linalg.solve(M, G.conj().T).T, axis=1))
        Gamma = sigma2 * np.real(np.trace(np.linalg.solve(M, Q)))
        out[name] = (gamma_n, Gamma)
    return out


# ---------------- Monte Carlo ----------------
def monte_carlo(s, snr_db, n_real, seed_ch, seed_noise, per_subcarrier=False):
    """Random CIR h ~ CN(0, diag(c)) (Rayleigh amplitudes, uniform phases, eq. 44-45), new channel
    every run (Sec. V-A v). Noise w0 ~ CN(0, 1) is drawn once and scaled by sqrt(sigma2) for each SNR.
    Returns the BMSE = mean over realisations (and subcarriers unless per_subcarrier) of |H_hat - H|^2."""
    rng_h, rng_w = np.random.default_rng(seed_ch), np.random.default_rng(seed_noise)
    L, P = s["L"], len(s["pilots"])
    h = (rng_h.standard_normal((n_real, L)) + 1j * rng_h.standard_normal((n_real, L))) * np.sqrt(s["c"] / 2)
    w0 = (rng_w.standard_normal((n_real, P)) + 1j * rng_w.standard_normal((n_real, P))) / np.sqrt(2)
    H = h @ s["G"].T                                       # true response on the used tones
    Zc = h @ s["B"].T                                      # noiseless pilot observations (|a_n| = 1)
    res = {}
    for snr in snr_db:
        sigma2 = 10 ** (-snr / 10)                         # SNR = 1/sigma2 (Sec. V-A vii)
        Z = Zc + np.sqrt(sigma2) * w0
        for name, W in estimators(s, sigma2).items():
            err = np.abs(Z @ W.T - H) ** 2
            res.setdefault(name, []).append(err.mean(axis=0) if per_subcarrier else err.mean())
    return {k: np.array(v) for k, v in res.items()}


# ---------------- figures ----------------
def crop_paper_figure(page, box, out):
    """Render a PDF page at 300 dpi with pdftoppm and crop the figure box (pixels at 300 dpi)."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", "300", "-f", str(page), "-l", str(page), "-png", str(PDF),
                        str(Path(tmp) / "pg")], check=True, capture_output=True)
        png = next(Path(tmp).glob("pg*.png"))
        Image.open(png).crop(box).save(out)
    return out


def side_by_side(paper_png, ours_png, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for ax, img, t in zip(axes, (paper_png, ours_png), ("Paper (original)", "Our reproduction")):
        ax.imshow(Image.open(img))
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_bmse(name, s, snr_curve, exact, snr_mc, mc, paper, Np, out):
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    for est in ("MLE", "MMSEE", "RRE", "LE"):
        ax.semilogy(snr_curve, exact[est], "-", color=COL[est], lw=1.6, label=f"{est}: exact")
        ax.semilogy(snr_mc, mc[est], MARK[est], mfc="none", mec=COL[est], ms=7, mew=1.3,
                    label=f"{est}: Monte Carlo ({B_MC} ch.)")
        ax.semilogy(SNR_DB, paper[est], "x", color="black", ms=5, mew=1.0,
                    label="paper (digitised)" if est == "MLE" else None)
    ax.set_ylim(1e-4, 1)
    ax.set_xlim(0, 30)
    ax.set_xlabel("SNR = 1/σ² (dB)")
    ax.set_ylabel("Total BMSE Γ (mean over used subcarriers of E|Ĥ(n)−H(n)|²)")
    ax.set_title(f"Morelli & Mengali {name}: N=2048, N$_\\alpha$=900, N$_p$={Np}, L=40", fontsize=10)
    ax.grid(True, which="both", ls=":", lw=0.5, color="#bbbbbb")
    ax.legend(fontsize=7.5, loc="lower left", ncol=1, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def run_fig78():
    Na, N, L = 900, 2048, 40
    snr_curve = np.arange(0, 30.01, 0.5)
    results, checks = {}, {}
    for fig, Np, spacing, page, box in (("fig7", 151, 12, 7, (230, 250, 1130, 1360)),
                                        ("fig8", 76, 24, 7, (1330, 250, 2230, 1360))):
        pilots = -900 + spacing * np.arange(Np)              # eqs. (46) and (47)
        s = make_system(N, Na, pilots, L)
        exact = {e: [] for e in COL}
        closed = {"MLE": [], "MMSEE": []}
        for snr in snr_curve:
            sigma2 = 10 ** (-snr / 10)
            for e, W in estimators(s, sigma2).items():
                exact[e].append(exact_gamma(W, s, sigma2).mean())
            for e, (_, Gam) in paper_closed_forms(s, sigma2).items():
                closed[e].append(Gam)
        exact = {e: np.array(v) for e, v in exact.items()}
        mc = monte_carlo(s, SNR_DB, B_MC, SEED_CH, SEED_NOISE)

        # check 1: paper eqs. (31)/(36) equal our generic formula
        gap_closed = max(np.max(np.abs(np.array(closed[e]) - exact[e]) / exact[e]) for e in closed)
        # check 2: Monte Carlo vs exact, all four estimators
        ex_mc = {e: np.interp(SNR_DB, snr_curve, exact[e]) for e in COL}
        gap_mc = {e: float(np.max(np.abs(mc[e] - ex_mc[e]) / ex_mc[e])) for e in COL}
        # check 3: the project's tested linear_estimator_mse (target H itself; Z = S H + w with S
        # selecting the pilot tones, Cov(H) = G C_h G^H) at three SNRs
        S = (s["n"][None, :] == s["pilots"][:, None]).astype(float)
        R_H = (s["G"] * s["c"]) @ s["G"].conj().T
        gap_proj = 0.0
        for snr in (0, 14, 30):
            sigma2 = 10 ** (-snr / 10)
            for e, W in estimators(s, sigma2).items():
                v = linear_estimator_mse(W, S, R_H, sigma2) / len(s["n"])
                gap_proj = max(gap_proj, abs(v - exact_gamma(W, s, sigma2).mean()) / v)
        # alternative interpretation investigated: un-normalised PDP (sum exp(-k/10) = 10.3)
        s_un = make_system(N, Na, pilots, L, normalise_pdp=False)
        unnorm_mmse_over_power = [exact_gamma(W_mmse(s_un, 10 ** (-d / 10)), s_un, 10 ** (-d / 10)).mean()
                                  / s_un["c"].sum() for d in SNR_DB]

        paper = {e: np.array(v) for e, v in PAPER[fig].items()}
        ours_at_paper = {e: ex_mc[e] for e in COL}
        ratio_db = {e: (10 * np.log10(ours_at_paper[e] / paper[e])).round(2).tolist() for e in COL}
        print(f"\n{fig} (Np = {Np}): max rel. gap paper eqs.(31)/(36) vs generic formula: {gap_closed:.1e}")
        print(f"   max rel. gap Monte Carlo vs exact: " + ", ".join(f"{e} {g:.1%}" for e, g in gap_mc.items()))
        print(f"   max rel. gap main_work linear_estimator_mse vs our formula: {gap_proj:.1e}")
        print("   SNR |" + "|".join(f" {e:>5} paper / ours " for e in COL))
        for i, d in enumerate(SNR_DB):
            print(f"   {d:3d} |" + "|".join(f" {paper[e][i]:9.3g} / {ours_at_paper[e][i]:8.3g} " for e in COL))
        print("   ours/paper in dB, max |.| per estimator: " +
              ", ".join(f"{e} {np.max(np.abs(ratio_db[e])):.2f}" for e in COL))

        # paper text (Sec. V-B): "loss of LE from MLE and MMSE is approximately 6 dB in Fig. 7 and 3 dB
        # in Fig. 8". Read as a horizontal SNR gap at a fixed BMSE; we evaluate it at BMSE = 1e-2.
        def snr_at(curve, level=1e-2):
            return float(np.interp(-np.log10(level), -np.log10(curve), snr_curve))
        loss_le = snr_at(exact["LE"]) - snr_at(exact["MLE"])
        loss_le_paper = (snr_at(np.interp(snr_curve, SNR_DB, paper["LE"]))
                         - snr_at(np.interp(snr_curve, SNR_DB, paper["MLE"])))
        # RRE error floor: sensitivity to the channel length (investigation only, NOT used for the plot)
        rre_floor_vs_L = {int(Lx): float(exact_gamma(W_rre(sx), sx, 1e-3).mean())
                          for Lx in (40, 42, 44, 46) for sx in [make_system(N, Na, pilots, Lx)]}
        print(f"   SNR loss of LE vs MLE at BMSE = 1e-2: ours {loss_le:.1f} dB, paper figure {loss_le_paper:.1f} dB")
        print(f"   RRE BMSE at 30 dB vs channel length L (investigation): " +
              ", ".join(f"L={k}: {v:.4g}" for k, v in rre_floor_vs_L.items()))

        ours_png = HERE / f"{fig}_reproduced.png"
        plot_bmse(f"Fig. {fig[-1]}", s, snr_curve, exact, SNR_DB, mc, paper, Np, ours_png)
        paper_png = crop_paper_figure(page, box, HERE / f"{fig}_paper_crop.png")
        side_by_side(paper_png, ours_png, HERE / f"{fig}_side_by_side.png",
                     f"Morelli & Mengali (2001) Fig. {fig[-1]}: total BMSE vs SNR, Np = {Np}")
        results[fig] = dict(
            setup=dict(N=N, N_alpha=Na, used_subcarriers=2 * Na + 1, Np=Np, pilot_positions=f"-900 + {spacing} m",
                       L=L, pdp="exp(-k/10), normalised to sum 1", snr="1/sigma2"),
            snr_db_curve=snr_curve.tolist(), exact={e: v.tolist() for e, v in exact.items()},
            paper_eq31_36={e: list(map(float, v)) for e, v in closed.items()},
            snr_db_mc=SNR_DB.tolist(), monte_carlo={e: v.tolist() for e, v in mc.items()},
            paper_digitised={e: v.tolist() for e, v in paper.items()},
            ours_exact_at_paper_snrs={e: v.tolist() for e, v in ours_at_paper.items()},
            ours_over_paper_dB=ratio_db,
            alternative_unnormalised_pdp_MMSEE_nmse=unnorm_mmse_over_power,
            loss_LE_vs_MLE_at_30dB_dB=float(10 * np.log10(exact["LE"][-1] / exact["MLE"][-1])),
            snr_loss_LE_vs_MLE_at_bmse_0p01_dB=dict(ours=loss_le, paper_figure=loss_le_paper,
                                                    paper_text=6.0 if Np == 151 else 3.0),
            rre_bmse_30dB_vs_channel_length_investigation=rre_floor_vs_L,
        )
        checks[fig] = dict(max_rel_gap_paper_eqs_vs_generic=float(gap_closed), max_rel_gap_mc_vs_exact=gap_mc,
                           max_rel_gap_main_work_linear_estimator_mse=float(gap_proj))
    return results, checks


def run_fig2():
    N, Na, L, snr = 512, 216, 20, 10
    sigma2 = 10 ** (-snr / 10)
    pilots = -216 + 16 * np.arange(28)                              # eq. (42)
    out = {}
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    # Main curve: Sec. IV-C (i) taken literally, sigma_k^2 = exp(-k/10) (NOT normalised; total power 9.09)
    # with SNR = 1/sigma2. Dashed alternative: normalised PDP as in Sec. V (sum = 1).
    for norm, ls in ((False, "-"), (True, "--")):
        s = make_system(N, Na, pilots, L, normalise_pdp=norm)
        cf = paper_closed_forms(s, sigma2)
        g = {e: exact_gamma(W, s, sigma2) for e, W in (("MLE", W_mle(s)), ("MMSEE", W_mmse(s, sigma2)))}
        gap = max(np.max(np.abs(cf[e][0] - g[e]) / g[e]) for e in g)
        tag = "normalised" if norm else "unnormalised"
        mid = np.abs(s["n"]) <= 50
        inner = np.abs(s["n"]) <= 210          # paper's MMSEE edge value is hidden under the thick MLE line
        prof = PAPER["fig2"]["MMSEE_edge_profile"]
        edge_dev = [g["MMSEE"][n_ + Na] - v for n_, v in prof]
        out[tag] = dict(gamma_MLE=g["MLE"].tolist(), gamma_MMSEE=g["MMSEE"].tolist(),
                        max_rel_gap_eq30_35_vs_generic=float(gap),
                        MLE_middle=float(g["MLE"][mid].mean()), MMSEE_middle=float(g["MMSEE"][mid].mean()),
                        MLE_peak=float(g["MLE"].max()), MLE_peak_n=int(s["n"][np.argmax(g["MLE"])]),
                        MLE_at_n216=float(g["MLE"][-1]),
                        MMSEE_peak=float(g["MMSEE"][inner].max()),           # local peak inside |n| <= 210
                        MMSEE_peak_n=int(s["n"][inner][np.argmax(g["MMSEE"][inner])]),
                        MMSEE_at_n216=float(g["MMSEE"][-1]),
                        Gamma_MLE=float(g["MLE"].mean()), Gamma_MMSEE=float(g["MMSEE"].mean()),
                        sigma2_L_over_Np=sigma2 * L / 28,
                        MMSEE_minus_paper_at_edge_profile=[round(float(d), 4) for d in edge_dev])
        sel = slice(0, None, 6)
        if not norm:
            ax.plot(s["n"], g["MLE"], "-", color=COL["MLE"], lw=2.2, label="MLE, eq. (30) (any PDP)")
            mc = monte_carlo(s, [snr], B_MC2, SEED_CH2, SEED_NOISE2, per_subcarrier=True)
            ax.plot(s["n"][sel], mc["MLE"][0][sel], "o", mfc="none", mec=COL["MLE"], ms=4,
                    label=f"MLE, Monte Carlo ({B_MC2} ch.)")
            out[tag]["mc_max_rel_gap"] = float(max(np.max(np.abs(mc[e][0] - g[e]) / g[e]) for e in g))
        ax.plot(s["n"], g["MMSEE"], ls, color=COL["MMSEE"] if not norm else COL["LE"], lw=1.3,
                label="MMSEE, eq. (35), " + ("σ²ₖ = e$^{-k/10}$ as written in Sec. IV" if not norm
                                             else "alternative: PDP normalised to Σσ²ₖ = 1"))
        if not norm:
            ax.plot(s["n"][sel], mc["MMSEE"][0][sel], "s", mfc="none", mec=COL["MMSEE"], ms=4,
                    label=f"MMSEE, Monte Carlo ({B_MC2} ch.)")
    ax.vlines(pilots, 0, 0.03, color="#888888", lw=0.8)
    ax.plot(pilots, np.full(len(pilots), 0.03), "o", mfc="white", mec="#888888", ms=4, label="pilot positions")
    p = PAPER["fig2"]
    ax.plot([p["MLE_peak_n"], -p["MLE_peak_n"]], [p["MLE_peak"]] * 2, "x", color="black", ms=7,
            label="paper (digitised): MLE peak, MMSEE peak")
    ax.plot([p["MMSEE_peak_n"], -p["MMSEE_peak_n"]], [p["MMSEE_peak"]] * 2, "x", color="black", ms=7)
    prof = np.array(p["MMSEE_edge_profile"])
    ax.plot(prof[:, 0], prof[:, 1], "+", color="black", ms=6, label="paper (digitised): MMSEE near left edge")
    ax.axhline(p["MLE_middle"], color="black", ls=":", lw=1, label="paper (digitised): middle level 0.064")
    ax.set_xlim(-250, 250)
    ax.set_ylim(0, 0.15)
    ax.set_xlabel("Subcarrier index n")
    ax.set_ylabel("γ(n) = E|Ĥ(n) − H(n)|²")
    ax.set_title("Morelli & Mengali Fig. 2: N=512, L=20, N$_\\alpha$=216, N$_p$=28, SNR=10 dB", fontsize=10)
    ax.grid(True, ls=":", lw=0.5, color="#bbbbbb")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(HERE / "fig2_reproduced.png", dpi=150, facecolor="white")
    plt.close(fig)
    paper_png = crop_paper_figure(5, (1240, 250, 2320, 1100), HERE / "fig2_paper_crop.png")
    side_by_side(paper_png, HERE / "fig2_reproduced.png", HERE / "fig2_side_by_side.png",
                 "Morelli & Mengali (2001) Fig. 2: per-subcarrier BMSE, uniformly spaced pilots")
    for tag, v in out.items():
        print(f"\nfig2 ({tag} PDP): middle MLE {v['MLE_middle']:.4f} MMSEE {v['MMSEE_middle']:.4f}; "
              f"MLE peak {v['MLE_peak']:.4f} at n={v['MLE_peak_n']}, at n=216 {v['MLE_at_n216']:.4f}; "
              f"MMSEE peak (|n|<=210) {v['MMSEE_peak']:.4f} at n={v['MMSEE_peak_n']}, at n=216 {v['MMSEE_at_n216']:.4f}; eq.(30)/(35) gap {v['max_rel_gap_eq30_35_vs_generic']:.1e}"
              + (f"; MC gap {v['mc_max_rel_gap']:.1%}" if "mc_max_rel_gap" in v else ""))
    print(f"   paper: middle MLE ~{p['MLE_middle']} MMSEE ~{p['MMSEE_middle']}; MLE peak {p['MLE_peak']} at n={p['MLE_peak_n']}, "
          f"MMSEE peak {p['MMSEE_peak']}; sigma2 L/Np = {sigma2 * 20 / 28:.4f}")
    return dict(setup=dict(N=N, N_alpha=Na, L=L, Np=28, pilot_positions="-216 + 16 m", snr_db=snr,
                           pdp_main="sigma_k^2 = exp(-k/10), not normalised (Sec. IV-C i as written)",
                           pdp_alternative="normalised to sum 1",
                           seeds=dict(channel=SEED_CH2, noise=SEED_NOISE2), n_monte_carlo=B_MC2),
                n=list(range(-Na, Na + 1)), paper_digitised=PAPER["fig2"], ours=out)


def main():
    t0 = time.time()
    res78, checks = run_fig78()
    res2 = run_fig2()
    runtime = time.time() - t0
    results = dict(
        paper="M. Morelli and U. Mengali, IEEE Trans. Signal Processing 49(12):3065-3073, 2001",
        metric="BMSE = E|H_hat(n) - H(n)|^2 (absolute; equals NMSE because E|H(n)|^2 = 1); "
               "total BMSE = mean over the 2N_alpha+1 used subcarriers (eq. 28)",
        seeds=dict(fig78_channel=SEED_CH, fig78_noise=SEED_NOISE, fig2_channel=SEED_CH2, fig2_noise=SEED_NOISE2),
        n_monte_carlo_fig78=B_MC,
        paper_values_note="digitised from the PDF rendered at 300 dpi (marker centres in each 2-dB column); "
                          "about +-5 % reading error, +-10 % where markers overlap; Fig. 2 about +-0.002",
        checks=checks, fig7=res78["fig7"], fig8=res78["fig8"], fig2=res2,
        runtime_s=round(runtime, 1), numpy_version=np.__version__,
    )
    (HERE / "morelli_results.json").write_text(json.dumps(results, indent=1))
    print(f"\nsaved figures and morelli_results.json  (runtime {runtime:.0f} s)")


if __name__ == "__main__":
    main()
