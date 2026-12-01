"""Reproduce Werner & Jansson (2009), Figs. 3 and 2: estimating Kronecker MIMO covariances from training data.

Paper setup (Sec. 8.1, p. 8): m = n = 3, [A]_kl = 0.9^|k-l| e^{j(k-l)pi/4} (transmit),
[B]_kl = 0.7^|k-l| e^{j(k-l)pi/3} (receive), R_H = A kron B, tr(R_H) = mn. Training X = alpha [I_n I_n]
(p = 2n = 6, one antenna at a time), noise variance 1, SNR = ||X||_F^2 / p = alpha^2.
Metric eq. (72): normalised root-MSE  sqrt( mean_k ||R_H - R_hat(k)||_F^2 / ||R_H||_F^2 ), L = 500 trials.
Fig. 3: SNR = 5 dB, N varied.  Fig. 2: N = 100, SNR varied.

Estimators reproduced (paper numbering): (1) unstructured ML eq. (15); (2) structured = Kronecker
approximation of (1), eqs. (16)-(17); (3) unstructured high-SNR eq. (13); (4) Kronecker approximation of (3);
(5) Trans./Rec. eq. (73); (6) covariance matching (werner_cm.py, Sec. 5-6, one Gauss-Newton step eq. 44);
(7) the Cramer-Rao bound (werner_crb.py). Not reproduced: (8) the asymptotic variance of the structured estimate.

Channels are drawn with the project's generate_channel (main_work/). Run:  python reproduce_werner.py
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

M = N_TX = 3                    # m receive, n transmit antennas
P_TRAIN = 2 * N_TX              # p = 2n training symbols per block
L_TRIALS = 500
NAMES = ["1. Unstruct.", "2. Struct.", "3. Unstruct. HSNR", "4. Struct. HSNR", "5. Trans./Rec.",
         "6. Proposed (cov. matching)"]
_CM = {}                                         # one CovarianceMatching object per SNR (precomputed bases)

# Paper covariances (eq. 69). With our exp_corr(n, rho) = rho^(j-i) above the diagonal:
#   [A]_kl = 0.9^|k-l| e^{j(k-l)pi/4}  ->  A = exp_corr(n, 0.9 e^{-j pi/4}); same for B.
A0 = exp_corr(N_TX, 0.9 * np.exp(-1j * np.pi / 4))
B0 = exp_corr(M, 0.7 * np.exp(-1j * np.pi / 3))
R_H = np.kron(A0, B0)
# Notation bridge: Werner's Cov(vec H) = A kron B; ours is R_t^T kron R_r. So R_r = B and R_t = A^T,
# and A^T = exp_corr(n, conj(0.9 e^{-j pi/4})) = exp_corr(n, 0.9 e^{+j pi/4}).
CFG = dict(K=1, L=1, Ts=50e-9, tau=50e-9, Nr=M, Nt=N_TX,
           rho_r=0.7 * np.exp(-1j * np.pi / 3), rho_t=0.9 * np.exp(+1j * np.pi / 4))
assert np.allclose(joint_cov(np.ones((1, 1)), exp_corr(N_TX, CFG["rho_t"]), exp_corr(M, CFG["rho_r"])), R_H)


def kron_approx(R, n=N_TX, m=M):
    """Best Frobenius-norm approximation of R by A kron B (eq. 17, Hermitian structure only).
    Van Loan-Pitsianis: rearrange so A kron B becomes the rank-one matrix vec(A) vec(B)^T, then SVD."""
    Rr = R.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(n * n, m * m)
    U, s, Vh = np.linalg.svd(Rr)
    A = np.sqrt(s[0]) * U[:, 0].reshape(n, n)
    B = np.sqrt(s[0]) * Vh[0, :].reshape(m, m)
    return np.kron(A, B)


def one_trial(N, snr_db, seed):
    alpha = np.sqrt(10 ** (snr_db / 10))
    X = alpha * np.hstack([np.eye(N_TX), np.eye(N_TX)])                  # (n, p)
    Psi = np.kron(X.T, np.eye(M))                                         # vec(Y) = Psi vec(H) + vec(E)
    PsiH = Psi.conj().T
    Psi_pinv = np.linalg.solve(PsiH @ Psi, PsiH)                           # (Psi^H Psi)^-1 Psi^H

    h = stack_h(generate_channel(CFG, seed=seed, B=N))                     # (N, mn) = vec(H_t), Cov = A kron B
    rng = np.random.default_rng(seed + 7_000_000)
    E = (rng.standard_normal((N, M * P_TRAIN)) + 1j * rng.standard_normal((N, M * P_TRAIN))) / np.sqrt(2)
    y = h @ Psi.T + E                                                      # rows are vec(Y_t)
    R_hat = y.T @ y.conj() / N                                             # eq. (11)

    R3 = Psi_pinv @ R_hat @ Psi_pinv.conj().T                              # eq. (13): Psi^+ R Psi^+*
    Pi_perp = np.eye(M * P_TRAIN) - Psi @ Psi_pinv
    s2 = np.trace(Pi_perp @ R_hat).real / (M * P_TRAIN - M * N_TX)         # eq. (15) noise estimate
    R1 = R3 - s2 * np.linalg.solve(PsiH @ Psi, np.eye(M * N_TX))           # eq. (15)

    H_ls = (y @ Psi_pinv.T).reshape(N, N_TX, M).transpose(0, 2, 1)         # LS channel estimates, (N, m, n)
    B_t = np.mean(H_ls @ H_ls.conj().transpose(0, 2, 1), axis=0)           # eq. (73): (1/N) sum H H^*
    A_t = np.mean(H_ls.transpose(0, 2, 1) @ H_ls.conj(), axis=0)           # eq. (73): (1/N) sum H^T conj(H)
    R5 = np.kron(A_t, B_t) / np.mean(np.sum(np.abs(H_ls) ** 2, axis=(1, 2)))   # normalised: E[tr] = tr(A)tr(B)

    from werner_cm import CovarianceMatching
    if snr_db not in _CM:
        _CM[snr_db] = CovarianceMatching(Psi, N_TX, M)
    R6 = _CM[snr_db].estimate(R_hat)                                        # estimator (6), werner_cm.py

    ests = [R1, kron_approx(R1), R3, kron_approx(R3), R5, R6]
    return [np.linalg.norm(R_H - R) ** 2 / np.linalg.norm(R_H) ** 2 for R in ests]


def nrmse(N, snr_db, base_seed):
    errs = np.array([one_trial(N, snr_db, base_seed + k) for k in range(L_TRIALS)])
    return np.sqrt(errs.mean(axis=0))                                      # eq. (72)


def plot(x, y, xlabel, title, fname, logx, crb_x=None, crb_y=None):
    markers = ["s", "o", "*", "*", "<", "x"]
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    for j, name in enumerate(NAMES):
        mfc = "none" if j in (0, 1, 4) else None
        ax.plot(x, y[:, j], marker=markers[j], ls="none", mfc=mfc, ms=7, label=name)
    if crb_x is not None:
        ax.plot(crb_x, crb_y, color="#191919", lw=1.3, label="7. CRB (Slepian-Bangs, werner_crb.py)")
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalized MSE (eq. 72)")
    ax.set_title(title, fontsize=10)
    ax.grid(True, which="both", ls=":", lw=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / fname, dpi=150)


def main():
    # Fig. 3: SNR = 5 dB, N varied
    from werner_crb import crb_nrmse
    X_at = lambda snr: np.sqrt(10 ** (snr / 10)) * np.hstack([np.eye(N_TX), np.eye(N_TX)])

    Ns = np.unique(np.round(np.logspace(np.log10(6), np.log10(600), 13)).astype(int))
    fig3 = np.array([nrmse(int(N), 5.0, 100_000 * (i + 1)) for i, N in enumerate(Ns)])
    N_fine = np.unique(np.round(np.logspace(np.log10(6), np.log10(700), 40)).astype(int))
    crb3 = np.array([crb_nrmse(A0, B0, X_at(5.0), 1.0, int(N))[0] for N in N_fine])
    plot(Ns, fig3, "N (number of training blocks)",
         "Reproduction of Werner & Jansson Fig. 3 (m=n=3, p=6, SNR=5 dB)", "fig3_reproduced.png", True,
         N_fine, crb3)

    # Fig. 2: N = 100, SNR varied
    snrs = np.arange(-8, 21, 2)
    fig2 = np.array([nrmse(100, float(s), 50_000_000 + 100_000 * i) for i, s in enumerate(snrs)])
    snr_fine = np.linspace(-9, 20, 59)
    crb2 = np.array([crb_nrmse(A0, B0, X_at(s), 1.0, 100)[0] for s in snr_fine])
    plot(snrs, fig2, "SNR (dB)", "Reproduction of Werner & Jansson Fig. 2 (m=n=3, p=6, N=100)",
         "fig2_reproduced.png", False, snr_fine, crb2)

    # every estimator must lie on or above the bound (up to Monte Carlo noise, 500 trials)
    crb3_at = np.array([crb_nrmse(A0, B0, X_at(5.0), 1.0, int(N))[0] for N in Ns])
    crb2_at = np.array([crb_nrmse(A0, B0, X_at(float(s)), 1.0, 100)[0] for s in snrs])
    print("min (estimator / CRB) over all points: Fig. 3", round(float((fig3 / crb3_at[:, None]).min()), 3),
          "| Fig. 2", round(float((fig2 / crb2_at[:, None]).min()), 3))

    for label, x, y in (("Fig. 3 (vs N)", Ns, fig3), ("Fig. 2 (vs SNR)", snrs, fig2)):
        print(label)
        print("   x   " + " | ".join(f"{n:>17s}" for n in NAMES))
        for xi, row in zip(x, y):
            print(f"{xi:5}  " + " | ".join(f"{v:17.4f}" for v in row))

    results = dict(
        paper="Werner & Jansson (2009), Signal Processing 89(1), Figs. 2-3, eqs. (11)-(17), (69)-(73)",
        config=dict(m=M, n=N_TX, p=P_TRAIN, trials=L_TRIALS, noise_var=1.0,
                    A="0.9^|k-l| exp(j(k-l)pi/4)", B="0.7^|k-l| exp(j(k-l)pi/3)",
                    training="X = alpha [I I], SNR = alpha^2", metric="eq. (72) normalised root-MSE"),
        estimators=NAMES + ["7. CRB (werner_crb.py, Slepian-Bangs with pseudo-inverse)"],
        not_reproduced=["8. Struct. as. var."],
        fig3=dict(snr_db=5.0, N=Ns.tolist(), nrmse=fig3.tolist(), crb_at_N=crb3_at.tolist(),
                  crb_fine=dict(N=N_fine.tolist(), nrmse=crb3.tolist())),
        fig2=dict(N=100, snr_db=snrs.tolist(), nrmse=fig2.tolist(), crb_at_snr=crb2_at.tolist(),
                  crb_fine=dict(snr_db=snr_fine.tolist(), nrmse=crb2.tolist())),
        seeds="channel seed = base + trial; noise seed = channel seed + 7,000,000",
        numpy_version=np.__version__,
    )
    (HERE / "werner_results.json").write_text(json.dumps(results, indent=2))
    print("saved fig3_reproduced.png, fig2_reproduced.png, werner_results.json")


if __name__ == "__main__":
    main()
