"""Experiment M2 (CLAUDE.md Task 4): spatial gain of joint over frequency-only LMMSE vs correlation rho.

Setting: 2x2, K = 64, L = 4, D = 4, SNR = 10 dB, rho_t = rho_r = rho in {0, 0.3, 0.5, 0.7, 0.9}.
Gain (dB) = 10 log10( NMSE_freq-only / NMSE_joint-oracle ), per seed, then mean +- std over 10 seeds.
Exact values (derivations PDF C4) are overlaid on a fine rho grid. Exact checks: gain = 0 at rho = 0 (D1);
frequency-only NMSE does not depend on rho (D5).

Run from main_work/:  python experiments/exp_spatial_gain_vs_rho.py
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
from config import CFG, SEED_TEST, SEED_NOISE                                # noqa: E402
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h   # noqa: E402
from pilots import generate_pilots, observe                                   # noqa: E402
from estimators import estimate_lmmse                                         # noqa: E402
from metrics import nmse, linear_estimator_mse                                # noqa: E402

NAME = "exp_spatial_gain_vs_rho"
RHOS = [0.0, 0.3, 0.5, 0.7, 0.9]
SNR_DB = 10.0
COLORS = {"lmmse_freq": "#f47230", "lmmse_joint_oracle": "#00b894"}     # same entity colours as M1
MARKERS = {"lmmse_freq": "s", "lmmse_joint_oracle": "^"}
LABELS = {"lmmse_freq": "LMMSE, frequency only", "lmmse_joint_oracle": "LMMSE, joint (oracle)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def lmmse_matrix(R, A, s2):
    RAh = R @ A.conj().T
    return np.linalg.solve(A @ RAh + s2 * np.eye(A.shape[0]), RAh.conj().T).conj().T


def covs(cfg, rho):
    R_f = freq_cov(cfg)
    NtNr = cfg["Nt"] * cfg["Nr"]
    R = joint_cov(R_f, exp_corr(cfg["Nt"], rho), exp_corr(cfg["Nr"], rho))
    return R, np.kron(R_f, np.eye(NtNr))


def exact_nmse(cfg, rho, A, s2):
    R, R_fo = covs(cfg, rho)
    trR = np.trace(R).real
    return (linear_estimator_mse(lmmse_matrix(R_fo, A, s2), A, R, s2) / trR,
            linear_estimator_mse(lmmse_matrix(R, A, s2), A, R, s2) / trR)


def main():
    cfg = dict(CFG)
    _, _, A = generate_pilots(cfg)
    s2 = 10 ** (-SNR_DB / 10)
    seeds = list(range(cfg["n_seeds"]))

    sim = {e: np.zeros((len(seeds), len(RHOS))) for e in COLORS}
    for j, rho in enumerate(RHOS):
        c = dict(cfg, rho_t=rho, rho_r=rho)
        R, R_fo = covs(c, rho)
        for i, s in enumerate(seeds):
            h = stack_h(generate_channel(c, seed=SEED_TEST + s, B=cfg["n_test"]))   # same draws W for every rho
            y = observe(h, A, s2, seed=SEED_NOISE + s)
            sim["lmmse_freq"][i, j] = nmse(h, estimate_lmmse(y, A, R_fo, s2))
            sim["lmmse_joint_oracle"][i, j] = nmse(h, estimate_lmmse(y, A, R, s2))
    gain = 10 * np.log10(sim["lmmse_freq"] / sim["lmmse_joint_oracle"])

    ex = np.array([exact_nmse(cfg, r, A, s2) for r in RHOS])                       # (n_rho, 2)
    ex_gain = 10 * np.log10(ex[:, 0] / ex[:, 1])
    rho_fine = np.linspace(0, 0.95, 39)
    ex_fine = np.array([exact_nmse(cfg, r, A, s2) for r in rho_fine])
    ex_fine_gain = 10 * np.log10(ex_fine[:, 0] / ex_fine[:, 1])
    gain_other_snr = {snr: [float(10 * np.log10(np.divide(*exact_nmse(cfg, r, A, 10 ** (-snr / 10)))))
                            for r in RHOS] for snr in (0, 20)}

    # ---------- plot ----------
    db = lambda x: 10 * np.log10(x)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(TEXT2)
        ax.tick_params(colors=TEXT2)
        ax.set_xlabel(r"spatial correlation $\rho$ ($\rho_t = \rho_r$)", color=TEXT)
        ax.set_xticks(RHOS)
    for k, e in enumerate(COLORS):
        m = sim[e].mean(0)          # no band here: the seed spread (~0.15 dB) is shared by both estimators
        ax1.plot(RHOS, db(m), color=COLORS[e], lw=2, marker=MARKERS[e], ms=8, mec="white", mew=1.5, label=LABELS[e])
        ax1.plot(rho_fine, db(ex_fine[:, k]), color=TEXT2, lw=1, ls="--", zorder=1)
    ax1.plot([], [], color=TEXT2, lw=1, ls="--", label="exact formula (derivations C4)")
    ax1.set_ylabel("NMSE (dB)", color=TEXT)
    ax1.set_title(f"(a) NMSE vs ρ at SNR = {SNR_DB:.0f} dB (2×2, L = 4, D = 4)", color=TEXT, fontsize=10, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower left")

    c = COLORS["lmmse_joint_oracle"]
    gm, gs = gain.mean(0), gain.std(0)
    ax2.fill_between(RHOS, gm - gs, gm + gs, color=c, alpha=0.18, lw=0)
    ax2.plot(RHOS, gm, color=c, lw=2, marker="^", ms=8, mec="white", mew=1.5, label="simulated (10 seeds × 200)")
    ax2.plot(rho_fine, ex_fine_gain, color=TEXT2, lw=1, ls="--", label="exact formula")
    ax2.axhline(0, color=TEXT2, lw=0.8)
    for r, g in zip(RHOS, gm):
        ax2.annotate(f"{g:.2f} dB", (r, g), textcoords="offset points", xytext=(-14, 9), fontsize=8, color=TEXT)
    ax2.set_ylabel("gain of joint over frequency-only (dB)", color=TEXT)
    ax2.set_title("(b) Spatial gain vs ρ", color=TEXT, fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.045, "(a) mean over 10 seeds × 200 channels; the seed-to-seed spread (±0.15 dB) is common to both "
             "estimators, so (b) shows the paired difference per seed (band = ±1 std).", fontsize=7.5, color=TEXT2)
    fig.text(0.01, 0.012, "NMSE = Σ‖e‖² / Σ‖h‖² (conventions v1.1). Oracle = true covariance "
             "(benchmark, not a practical receiver).", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = ROOT / "results"
    fig.savefig(out / f"{NAME}.png", dpi=160)

    # ---------- print + save ----------
    print("  rho | freq-only NMSE | joint NMSE | gain sim (dB) | gain exact (dB) | exact gain at 0 dB / 20 dB")
    for j, r in enumerate(RHOS):
        print(f"  {r:.1f} | {db(sim['lmmse_freq'][:, j].mean()):8.2f} dB | {db(sim['lmmse_joint_oracle'][:, j].mean()):8.2f} dB |"
              f" {gm[j]:5.2f} +- {gs[j]:.2f} | {ex_gain[j]:6.3f} | {gain_other_snr[0][j]:.2f} / {gain_other_snr[20][j]:.2f}")
    print("frequency-only exact NMSE over rho (should be constant, D5):", np.round(db(ex[:, 0]), 6))

    record = dict(
        experiment=NAME, version="conventions v1.4", numpy_version=np.__version__,
        config=dict({k: v for k, v in cfg.items() if k not in ("rho_t", "rho_r", "pilot_value", "snr_db")},
                    snr_db=SNR_DB, rho_t="= rho", rho_r="= rho"),
        seeds=dict(test_channels=[SEED_TEST + s for s in seeds], noise=[SEED_NOISE + s for s in seeds],
                   note="same channel draws W for every rho (only the correlation changes)"),
        n_test_per_seed=cfg["n_test"], n_train=None, training_source=None,
        nmse_definition="ratio of means: sum ||h_hat-h||^2 / sum ||h||^2 over the test set (v1.1)",
        x_name="rho", x=RHOS,
        results={e: dict(nmse_mean=sim[e].mean(0).tolist(), nmse_std=sim[e].std(0).tolist(),
                         nmse_exact=ex[:, k].tolist(), nmse_per_seed=sim[e].tolist())
                 for k, e in enumerate(COLORS)},
        spatial_gain_db=dict(mean=gm.tolist(), std=gs.tolist(), exact=ex_gain.tolist(),
                             exact_at_0dB=gain_other_snr[0], exact_at_20dB=gain_other_snr[20]),
        notes="lmmse_joint_oracle uses the true covariance: a benchmark, not a practical receiver.",
    )
    (out / f"{NAME}.json").write_text(json.dumps(record, indent=2))
    print(f"saved results/{NAME}.png and results/{NAME}.json")


if __name__ == "__main__":
    main()
