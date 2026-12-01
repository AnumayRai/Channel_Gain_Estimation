"""Reproduce Savaux & Louet (2017), Fig. 12: MSE of MIMO LMMSE with a mismatched spatial covariance.

Paper setup (Sec. 4.2, p. 132): Nt = Nr = 4, (R_t)_uv = (R_r)_uv = rho^|u-v|, true rho = 0.3,
receiver assumes rho_hat = 0.8. Orthogonal, equi-powered pilots (X X^H = P I). x-axis: P / sigma^2.
Curves: exact MSE eq. (27), lower/upper bounds eq. (29). MSE = E||h_hat - h||^2 (not normalised).

We add a Monte Carlo simulation that uses the project code in main_work/ (channel generator and
estimate_lmmse). Run from anywhere:  python reproduce_fig12.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "code" / "Part2_Spatial_Correlation_MIMO" / "main_work"))
from channel import exp_corr, joint_cov, generate_channel, stack_h   # noqa: E402
from estimators import estimate_lmmse                                  # noqa: E402

# ---------------- paper parameters ----------------
NT = NR = 4
RHO_TRUE, RHO_HAT = 0.3, 0.8
SNR_DB_CURVE = np.arange(0, 30.01, 0.5)       # for the analytic curves
SNR_DB_MC = np.arange(0, 31, 3)               # Monte Carlo points
B_MC = 20000                                  # channels per Monte Carlo point
SEED_CHANNEL, SEED_NOISE = 0, 2000
SIGMA2 = 1.0                                  # noise variance; pilot power P = SNR * sigma^2

# Values read from the published figure (page rendered at 400 dpi; one decade = 370 px; read error
# about +-5%). Used only for comparison.
PAPER_DB = np.array([0, 5, 10, 15, 20, 25, 30])
PAPER_EXACT = np.array([9.17, 5.30, 2.38, 0.774, 0.18, 0.039, 0.010])
PAPER_UPPER = np.array([14.2, 10.2, 5.86, 2.20, 0.48, 0.0755, 0.0129])

# One subcarrier, one tap: R_f = [[1]], so R_H = R_t^T kron R_r (= R_t kron R_r for real rho).
R_TRUE = joint_cov(np.ones((1, 1)), exp_corr(NT, RHO_TRUE), exp_corr(NR, RHO_TRUE))
R_HAT = joint_cov(np.ones((1, 1)), exp_corr(NT, RHO_HAT), exp_corr(NR, RHO_HAT))
N = NT * NR


def paper_exact_mse(s):
    """Savaux eq. (27), with s = P / sigma^2. Written with the eigen-decomposition of R_hat."""
    lam_hat, U = np.linalg.eigh(R_HAT)
    term1 = s * np.sum((lam_hat / (1 + s * lam_hat)) ** 2)            # (P/s2) tr((R^-1 + P/s2 I)^-2)
    D = (U / (1 + s * lam_hat)) @ U.conj().T                           # (I + s R_hat)^-1
    term2 = np.trace(D @ R_TRUE @ D).real                              # tr(D R D)
    return term1 + term2


def paper_bounds(s):
    """Savaux eq. (29): lower and upper bounds (eigenvalues in decreasing order)."""
    lam_hat = np.sort(np.linalg.eigvalsh(R_HAT))[::-1]
    lam = np.sort(np.linalg.eigvalsh(R_TRUE))[::-1]
    den = (1 + s * lam_hat) ** 2
    lower = np.sum((s * lam_hat**2 + lam) / den)
    upper = np.sum((s * lam_hat**2 + lam[::-1]) / den)
    return lower, upper


def generic_mse(A, R_assumed, R_true, sigma2):
    """Direct MSE of a (possibly mismatched) LMMSE filter W: tr((WA-I)R(WA-I)^H) + sigma2 tr(W W^H)."""
    RAh = R_assumed @ A.conj().T
    W = np.linalg.solve(A @ RAh + sigma2 * np.eye(A.shape[0]), RAh.conj().T).conj().T
    E = W @ A - np.eye(A.shape[1])
    return np.trace(E @ R_true @ E.conj().T).real + sigma2 * np.trace(W @ W.conj().T).real


def pilot_matrix(P):
    """Orthogonal equi-powered pilots, one antenna at a time: X = sqrt(P) I_Nt, so X X^H = P I.
    vec(Y) = (X^T kron I_Nr) vec(H) + vec(W)."""
    X = np.sqrt(P) * np.eye(NT)
    return np.kron(X.T, np.eye(NR))


def monte_carlo_mse(snr_db):
    cfg = dict(K=1, L=1, Ts=50e-9, tau=50e-9, Nr=NR, Nt=NT, rho_r=RHO_TRUE, rho_t=RHO_TRUE)
    h = stack_h(generate_channel(cfg, seed=SEED_CHANNEL, B=B_MC))        # (B, 16), true rho = 0.3
    rng = np.random.default_rng(SEED_NOISE)
    noise = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) * np.sqrt(SIGMA2 / 2)
    out = []
    for snr in snr_db:
        A = pilot_matrix(10 ** (snr / 10) * SIGMA2)
        y = h @ A.T + noise                                                # y = A h + n, per row
        h_hat = estimate_lmmse(y, A, R_HAT, SIGMA2)                        # receiver assumes rho = 0.8
        err = np.sum(np.abs(h_hat - h) ** 2, axis=1)
        out.append((err.mean(), err.std() / np.sqrt(B_MC)))
    return np.array(out)


def main():
    s_curve = 10 ** (SNR_DB_CURVE / 10)
    exact = np.array([paper_exact_mse(s) for s in s_curve])
    bounds = np.array([paper_bounds(s) for s in s_curve])
    generic = np.array([generic_mse(pilot_matrix(s * SIGMA2), R_HAT, R_TRUE, SIGMA2) for s in s_curve])
    matched = np.array([generic_mse(pilot_matrix(s * SIGMA2), R_TRUE, R_TRUE, SIGMA2) for s in s_curve])
    mc = monte_carlo_mse(SNR_DB_MC)

    # Explaining the published figure (TODO A3): for each published point, the SNR scaling c that makes eq. (27)
    # resp. the eq. (29) upper bound hit it is the same for both curves and grows with SNR. One parameter
    # s_eff = s^alpha (a stretched SNR axis) is fitted to all 14 published points (both curves).
    from scipy.optimize import minimize_scalar
    s_pub = 10 ** (PAPER_DB / 10)

    def log_ratio(alpha):
        se = s_pub ** alpha
        ex = np.array([paper_exact_mse(v) for v in se])
        up = np.array([paper_bounds(v)[1] for v in se])
        return np.concatenate([np.log10(ex / PAPER_EXACT), np.log10(up / PAPER_UPPER)])

    alpha = minimize_scalar(lambda a: np.sum(log_ratio(a) ** 2), bounds=(0.9, 1.3), method="bounded").x
    dev_before = float(np.max(np.abs(10 ** log_ratio(1.0) - 1)))
    dev_after = float(np.max(np.abs(10 ** log_ratio(alpha) - 1)))
    exact_stretched = np.array([paper_exact_mse(v ** alpha) for v in s_curve])
    print(f"SNR-axis stretch fitted to both published curves: alpha = {alpha:.4f} "
          f"(label 30 dB = {30 * alpha:.1f} dB); max deviation {dev_before:.0%} -> {dev_after:.1%}")

    # --- consistency checks ---
    gap_formula = np.max(np.abs(exact - generic) / generic)
    mc_exact = np.interp(SNR_DB_MC, SNR_DB_CURVE, exact)
    gap_mc = np.max(np.abs(mc[:, 0] - mc_exact) / mc_exact)
    bounds_ok = bool(np.all(bounds[:, 0] <= exact + 1e-12) and np.all(exact <= bounds[:, 1] + 1e-12))
    print(f"max rel. gap, paper eq.(27) vs direct matrix formula: {gap_formula:.2e}")
    print(f"max rel. gap, Monte Carlo vs eq.(27):                 {gap_mc:.3%}")
    print(f"lower <= exact <= upper at every SNR:                 {bounds_ok}")
    # Comparison with the published figure. The matched LMMSE (true covariance) is the MMSE,
    # i.e. the lowest MSE any estimator can reach; a mismatched curve can never lie below it.
    print(" dB | paper exact | ours eq.(27) | ratio | paper upper | ours upper | min. possible (matched)")
    comparison = []
    for d, pe, pu in zip(PAPER_DB, PAPER_EXACT, PAPER_UPPER):
        i = int(np.argmin(np.abs(SNR_DB_CURVE - d)))
        row = dict(snr_db=int(d), paper_exact=pe, ours_exact=exact[i], paper_upper=pu,
                   ours_upper=bounds[i, 1], matched_mmse=matched[i],
                   paper_below_minimum=bool(pe < matched[i]))
        comparison.append(row)
        print(f" {d:2d} | {pe:11.4f} | {exact[i]:12.4f} | {exact[i]/pe:5.2f} | {pu:11.4f} | {bounds[i,1]:10.4f} |"
              f" {matched[i]:.4f}{'   <- paper below minimum!' if pe < matched[i] else ''}")

    # --- plot (styled like the paper: log y-axis, P/sigma^2 in dB) ---
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.semilogy(SNR_DB_CURVE, exact, "-", color="#1f3b8f", lw=2, label=r"exact $\tilde\varepsilon$, eq. (27)")
    ax.semilogy(SNR_DB_CURVE, bounds[:, 0], "--", color="black", lw=1.2, label=r"lower bound $\tilde\varepsilon^l$, eq. (29)")
    ax.semilogy(SNR_DB_CURVE, bounds[:, 1], "--", color="#555555", lw=1.2, label=r"upper bound $\tilde\varepsilon^u$, eq. (29)")
    ax.semilogy(SNR_DB_MC, mc[:, 0], "o", mfc="none", mec="#c0392b", ms=7, label=f"Monte Carlo, our code ({B_MC} ch.)")
    ax.semilogy(SNR_DB_CURVE, matched, ":", color="#2e8b57", lw=1.5, label=r"matched $\hat\rho=0.3$ = minimum possible (not in paper)")
    ax.semilogy(PAPER_DB, PAPER_EXACT, "x", color="#1f3b8f", ms=8, mew=2, label="paper, exact (read from figure)")
    ax.semilogy(PAPER_DB, PAPER_UPPER, "+", color="#555555", ms=9, mew=2, label="paper, upper (read from figure)")
    ax.semilogy(SNR_DB_CURVE, exact_stretched, "-.", color="#ee7fac", lw=1.5,
                label=f"eq. (27) on stretched SNR axis (α = {alpha:.3f}), fits all paper points")
    ax.set_xlabel(r"$P/\sigma^2$ (dB)")
    ax.set_ylabel(r"MSE $E\|\hat h - h\|^2$")
    ax.set_title(r"Reproduction of Savaux & Louët Fig. 12 ($N_t=N_r=4$, $\rho=0.3$, $\hat\rho=0.8$)", fontsize=10)
    ax.grid(True, which="both", ls=":", lw=0.6)
    ax.set_xlim(0, 30)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig12_reproduced.png", dpi=150)

    results = dict(
        paper="Savaux & Louet (2017), IET Signal Processing 11(2), Fig. 12, eqs. (27) and (29)",
        config=dict(Nt=NT, Nr=NR, rho_true=RHO_TRUE, rho_assumed=RHO_HAT, sigma2=SIGMA2,
                    pilots="X = sqrt(P) I_Nt (orthogonal, equi-powered)", mse="E||h_hat-h||^2, not normalised"),
        seeds=dict(channel=SEED_CHANNEL, noise=SEED_NOISE), n_monte_carlo=B_MC,
        snr_db_curve=SNR_DB_CURVE.tolist(), exact_eq27=exact.tolist(),
        lower_eq29=bounds[:, 0].tolist(), upper_eq29=bounds[:, 1].tolist(), matched_rho=matched.tolist(),
        snr_db_mc=SNR_DB_MC.tolist(), mc_mean=mc[:, 0].tolist(), mc_stderr=mc[:, 1].tolist(),
        checks=dict(max_rel_gap_eq27_vs_direct=gap_formula, max_rel_gap_mc_vs_eq27=gap_mc,
                    bounds_hold=bounds_ok),
        comparison_with_published_figure=comparison,
        snr_axis_explanation=dict(model="s_eff = s^alpha (stretched SNR axis), one parameter fitted to 14 published points",
                                  alpha=float(alpha), label_30dB_equals_dB=float(30 * alpha),
                                  max_deviation_before=dev_before, max_deviation_after=dev_after),
        paper_values_note="read from the published figure at 400 dpi, about +-5% reading error",
        numpy_version=np.__version__,
    )
    (HERE / "fig12_results.json").write_text(json.dumps(results, indent=2))
    print("saved fig12_reproduced.png and fig12_results.json")


if __name__ == "__main__":
    main()
