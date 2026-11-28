"""Extra experiment B7 (proposal Experiment 5): when does the separable (Kronecker) covariance model fail?

Non-separable channel (derivations PDF A13): tap l has spatial correlation rho_l = 0.9 * exp(j * l * Delta) at Tx
and Rx (each delayed path arrives from its own direction). Delta = 0 is the separable model.
Estimators (all LMMSE, same y; only the assumed covariance differs):
  joint_oracle    true non-separable R_h                               (benchmark)
  sep_moment      R_f kron S_bar, S_bar = sum_l p_l S_l                (what a Kronecker learner converges to, A13)
  sep_bestfit     best Frobenius Kronecker fit kron_approx(R_h)         (best possible separable model, C10)
  lmmse_freq      R_f kron I                                           (ignores space; unaffected by Delta, A13 iv)
Exact NMSE (derivations C4) at 0 and 10 dB; Monte Carlo check at 0 dB (10 seeds x 200). 2x2, L = 4, D = 4.

Run from main_work/:  python experiments/exp_nonseparable.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CFG, SEED_TEST, SEED_NOISE                                    # noqa: E402
from channel import (exp_corr, freq_cov, pdp, stack_h, generate_channel_per_tap,  # noqa: E402
                     joint_cov_per_tap)
from pilots import generate_pilots, observe                                       # noqa: E402
from estimators import estimate_lmmse, kron_approx                                # noqa: E402
from metrics import nmse, linear_estimator_mse                                    # noqa: E402

NAME = "exp_nonseparable"
DELTAS = [0, np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
DELTA_LABELS = ["0", "π/8", "π/4", "π/2", "3π/4", "π"]
DELTA_ASCII = ["0", "pi/8", "pi/4", "pi/2", "3pi/4", "pi"]   # console-safe labels
MAG = 0.9
SNRS = [0.0, 10.0]
SNR_SIM = 0.0
EST = ["joint_oracle", "sep_moment", "sep_bestfit", "lmmse_freq"]
LABELS = {"joint_oracle": "LMMSE, true non-separable R (oracle)",
          "sep_moment": "LMMSE, separable R_f ⊗ S̄ (moment-matched)",
          "sep_bestfit": "LMMSE, best separable fit (kron_approx)",
          "lmmse_freq": "LMMSE, frequency only"}
COLORS = {"joint_oracle": "#00b894", "lmmse_freq": "#f47230", "sep_moment": "#f2a600", "sep_bestfit": "#ee7fac"}
MARKERS = {"joint_oracle": "^", "lmmse_freq": "s", "sep_moment": "D", "sep_bestfit": "v"}
SNR_SHADES = {0.0: "#257de0", 10.0: "#0f4a96"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def lmmse_matrix(R, A, s2):
    RAh = R @ A.conj().T
    return np.linalg.solve(A @ RAh + s2 * np.eye(A.shape[0]), RAh.conj().T).conj().T


def covariances(cfg, delta):
    L, K, N = cfg["L"], cfg["K"], cfg["Nt"] * cfg["Nr"]
    rho_l = [MAG * np.exp(1j * l * delta) for l in range(L)]
    R = joint_cov_per_tap(cfg, rho_l, rho_l)
    R_f, p = freq_cov(cfg), pdp(cfg)
    S_bar = sum(p[l] * np.kron(exp_corr(cfg["Nt"], rho_l[l]).T, exp_corr(cfg["Nr"], rho_l[l])) for l in range(L))
    F_b, S_b = kron_approx(R, K, N)
    covs = {"joint_oracle": R, "sep_moment": np.kron(R_f, S_bar), "sep_bestfit": np.kron(F_b, S_b),
            "lmmse_freq": np.kron(R_f, np.eye(N))}
    return covs, rho_l


def main():
    cfg = dict(CFG)
    _, _, A = generate_pilots(cfg)
    db = lambda x: 10 * np.log10(x)
    exact = {snr: {e: [] for e in EST} for snr in SNRS}
    approx_err = {"sep_moment": [], "sep_bestfit": []}
    sim = {e: np.zeros((cfg["n_seeds"], len(DELTAS))) for e in ("joint_oracle", "sep_moment")}
    for j, delta in enumerate(DELTAS):
        covs, rho_l = covariances(cfg, delta)
        R = covs["joint_oracle"]
        trR = np.trace(R).real
        for k in approx_err:
            approx_err[k].append(float(np.linalg.norm(covs[k] - R) / np.linalg.norm(R)))
        for snr in SNRS:
            s2 = 10 ** (-snr / 10)
            for e in EST:
                exact[snr][e].append(linear_estimator_mse(lmmse_matrix(covs[e], A, s2), A, R, s2) / trR)
        s2 = 10 ** (-SNR_SIM / 10)
        for s in range(cfg["n_seeds"]):
            h = stack_h(generate_channel_per_tap(cfg, SEED_TEST + s, rho_l, rho_l, B=cfg["n_test"]))
            y = observe(h, A, s2, seed=SEED_NOISE + s)
            for e in sim:
                sim[e][s, j] = nmse(h, estimate_lmmse(y, A, covs[e], s2))

    # ---------- plot: (a) NMSE vs Delta at 0 dB, (b) loss of separable models vs oracle, (c) approximation error ----------
    x = np.arange(len(DELTAS))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1, 0.85]))
    for ax in axs:
        ax.set_xticks(x, DELTA_LABELS)
        ax.set_xlabel("direction step between taps Δ  (0 = separable)", color=TEXT)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(TEXT2)
        ax.tick_params(colors=TEXT2)
    ax1, ax2, ax3 = axs
    for e in EST:
        ax1.plot(x, db(np.array(exact[SNR_SIM][e])), color=COLORS[e], lw=2, marker=MARKERS[e], ms=8, mec="white",
                 mew=1.5, label=LABELS[e])
    for e in sim:
        ax1.plot(x, db(sim[e].mean(0)), ls="none", marker="o", ms=11, mfc="none", mec=TEXT2, mew=1)
    ax1.plot([], [], ls="none", marker="o", ms=11, mfc="none", mec=TEXT2, label="simulated (10 seeds × 200)")
    ax1.set_ylabel("NMSE (dB)", color=TEXT)
    ax1.set_title(f"(a) NMSE at SNR = {SNR_SIM:.0f} dB (2×2, L = 4, |ρ| = 0.9)", color=TEXT, fontsize=10, loc="left")
    ax1.set_ylim(top=-1.0)                                              # headroom for the legend
    ax1.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="upper left")

    for snr in SNRS:
        for e, ls in (("sep_moment", "-"), ("sep_bestfit", "--")):
            loss = db(np.array(exact[snr][e]) / np.array(exact[snr]["joint_oracle"]))
            ax2.plot(x, loss, color=SNR_SHADES[snr], lw=2, ls=ls, marker=MARKERS[e], ms=7, mec="white", mew=1.2,
                     label=f"{'moment-matched' if e == 'sep_moment' else 'best fit'}, {snr:.0f} dB")
        gain = db(np.array(exact[snr]["lmmse_freq"]) / np.array(exact[snr]["joint_oracle"]))
        ax2.plot(x, gain, color=SNR_SHADES[snr], lw=1, ls=":", label=f"frequency only, {snr:.0f} dB")
    ax2.axhline(0, color=TEXT2, lw=0.8)
    ax2.set_ylabel("NMSE loss vs true-R oracle (dB)", color=TEXT)
    ax2.set_title("(b) Cost of assuming separability", color=TEXT, fontsize=10, loc="left")
    ax2.set_ylim(-0.5, 19)                                              # headroom for the legend
    ax2.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="upper left", ncol=2)

    for e, ls in (("sep_moment", "-"), ("sep_bestfit", "--")):
        ax3.plot(x, approx_err[e], color=COLORS[e], lw=2, ls=ls, marker=MARKERS[e], ms=7, mec="white", mew=1.2,
                 label="moment-matched" if e == "sep_moment" else "best fit")
    ax3.set_ylabel(r"$\|R - R_{sep}\|_F \,/\, \|R\|_F$", color=TEXT)
    ax3.set_title("(c) Covariance approximation error", color=TEXT, fontsize=10, loc="left")
    ax3.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.012, "Tap l arrives with spatial correlation ρ = 0.9·exp(j·l·Δ) (Tx and Rx). Exact NMSE from "
             "derivations C4; circles = simulation. NMSE = Σ‖e‖²/Σ‖h‖². Oracle = true covariance (benchmark).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = ROOT / "results"
    fig.savefig(out / f"{NAME}.png", dpi=160)

    print(" Delta | approx err (moment / best) | 0 dB: oracle  moment  bestfit  freq | 10 dB: oracle  moment  bestfit  freq")
    for j, lab in enumerate(DELTA_ASCII):
        r0 = [db(exact[0.0][e][j]) for e in EST]
        r1 = [db(exact[10.0][e][j]) for e in EST]
        print(f" {lab:>5} | {approx_err['sep_moment'][j]:.3f} / {approx_err['sep_bestfit'][j]:.3f} | "
              + " ".join(f"{v:7.2f}" for v in r0) + " | " + " ".join(f"{v:7.2f}" for v in r1))
    dev = {e: float(np.max(np.abs(sim[e].mean(0) / np.array(exact[SNR_SIM][e]) - 1))) for e in sim}
    print("max |simulated/exact - 1| at 0 dB:", {e: f"{v:.2%}" for e, v in dev.items()})

    record = dict(experiment=NAME, version="conventions v1.2", numpy_version=np.__version__,
                  model="per-tap spatial correlation rho_l = 0.9 exp(j l Delta), same at Tx and Rx (derivations A13)",
                  config=dict(K=64, L=CFG["L"], D=CFG["D"], Nr=2, Nt=2, mag=MAG, snr_db=SNRS),
                  seeds=dict(test_channels=[SEED_TEST + s for s in range(cfg["n_seeds"])],
                             noise=[SEED_NOISE + s for s in range(cfg["n_seeds"])]),
                  x_name="delta_rad", x=[float(d) for d in DELTAS], x_labels=DELTA_LABELS,
                  covariance_approx_error=approx_err,
                  nmse_exact={str(snr): {e: v for e, v in exact[snr].items()} for snr in SNRS},
                  nmse_sim_0dB={e: dict(mean=sim[e].mean(0).tolist(), std=sim[e].std(0).tolist()) for e in sim},
                  max_rel_dev_sim_vs_exact=dev,
                  nmse_definition="ratio of means: sum ||h_hat-h||^2 / sum ||h||^2 over the test set")
    (out / f"{NAME}.json").write_text(json.dumps(record, indent=2))
    print(f"saved results/{NAME}.png and results/{NAME}.json")


if __name__ == "__main__":
    main()
