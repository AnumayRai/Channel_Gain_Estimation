"""Extra experiment B6 (TODO.md): does the spatial gain grow when pilots are sparser?

Setting: 2x2, K = 64, L = 4, rho = 0.7, D in {2, 4, 8, 16} (the agreed Exp. 2 sweep; D <= K/L, derivations B3).
(a) NMSE vs D at 10 dB for LS + interp, frequency-only and joint oracle LMMSE (simulated, 10 seeds x 200,
    with exact values from derivations C4 as dashed lines).
(b) spatial gain (joint over frequency-only) vs D: simulated at 10 dB, exact at 0, 10 and 20 dB.

Run from main_work/:  python experiments/exp_spatial_gain_vs_D.py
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
from estimators import estimate_lmmse, estimate_ls_interp, ls_interp_matrix   # noqa: E402
from metrics import nmse, linear_estimator_mse                                # noqa: E402

NAME = "exp_spatial_gain_vs_D"
DS = [2, 4, 8, 16]
SNR_SIM = 10.0
SNR_EXACT = [0.0, 10.0, 20.0]
EST = ["ls_interp", "lmmse_freq", "lmmse_joint_oracle"]
LABELS = {"ls_interp": "LS + linear interp.", "lmmse_freq": "LMMSE, frequency only",
          "lmmse_joint_oracle": "LMMSE, joint (oracle)"}
COLORS = {"ls_interp": "#257de0", "lmmse_freq": "#f47230", "lmmse_joint_oracle": "#00b894"}   # same as M1
MARKERS = {"ls_interp": "o", "lmmse_freq": "s", "lmmse_joint_oracle": "^"}
SNR_SHADES = {0.0: "#84b9f3", 10.0: "#257de0", 20.0: "#0f4a96"}       # one blue ramp, light -> dark (ordinal)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def lmmse_matrix(R, A, s2):
    RAh = R @ A.conj().T
    return np.linalg.solve(A @ RAh + s2 * np.eye(A.shape[0]), RAh.conj().T).conj().T


def exact(cfg, s2):
    _, _, A = generate_pilots(cfg)
    NtNr = cfg["Nt"] * cfg["Nr"]
    R_f = freq_cov(cfg)
    R = joint_cov(R_f, exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))
    R_fo = np.kron(R_f, np.eye(NtNr))
    trR = np.trace(R).real
    W = {"ls_interp": np.kron(ls_interp_matrix(cfg), np.eye(NtNr)),
         "lmmse_freq": lmmse_matrix(R_fo, A, s2), "lmmse_joint_oracle": lmmse_matrix(R, A, s2)}
    return {e: linear_estimator_mse(W[e], A, R, s2) / trR for e in EST}


def main():
    db = lambda x: 10 * np.log10(x)
    s2 = 10 ** (-SNR_SIM / 10)
    seeds = list(range(CFG["n_seeds"]))
    sim = {e: np.zeros((len(seeds), len(DS))) for e in EST}
    ex_sim = {e: [] for e in EST}
    for j, D in enumerate(DS):
        cfg = dict(CFG, D=D)
        _, _, A = generate_pilots(cfg)
        R_f = freq_cov(cfg)
        R = joint_cov(R_f, exp_corr(2, cfg["rho_t"]), exp_corr(2, cfg["rho_r"]))
        R_fo = np.kron(R_f, np.eye(4))
        for i, s in enumerate(seeds):
            h = stack_h(generate_channel(cfg, seed=SEED_TEST + s, B=cfg["n_test"]))
            y = observe(h, A, s2, seed=SEED_NOISE + s)
            sim["ls_interp"][i, j] = nmse(h, estimate_ls_interp(y, cfg))
            sim["lmmse_freq"][i, j] = nmse(h, estimate_lmmse(y, A, R_fo, s2))
            sim["lmmse_joint_oracle"][i, j] = nmse(h, estimate_lmmse(y, A, R, s2))
        for e, v in exact(cfg, s2).items():
            ex_sim[e].append(v)
    gain_sim = db(sim["lmmse_freq"] / sim["lmmse_joint_oracle"])
    gain_exact = {snr: [float(db(r["lmmse_freq"] / r["lmmse_joint_oracle"]))
                        for r in (exact(dict(CFG, D=D), 10 ** (-snr / 10)) for D in DS)] for snr in SNR_EXACT}

    # ---------- plot ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks(DS, [f"{D}\n({64 // D} pilots)" for D in DS])
        ax.set_xlabel("pilot spacing D", color=TEXT)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(TEXT2)
        ax.tick_params(colors=TEXT2)
    for e in EST:
        ax1.plot(DS, db(sim[e].mean(0)), color=COLORS[e], lw=2, marker=MARKERS[e], ms=8, mec="white", mew=1.5,
                 label=LABELS[e])
        ax1.plot(DS, db(np.array(ex_sim[e])), color=TEXT2, lw=1, ls="--", zorder=1)
    ax1.plot([], [], color=TEXT2, lw=1, ls="--", label="exact formula (derivations C4)")
    ax1.set_ylabel("NMSE (dB)", color=TEXT)
    ax1.set_title(f"(a) NMSE vs pilot spacing at {SNR_SIM:.0f} dB (2×2, L = 4, ρ = 0.7)", color=TEXT,
                  fontsize=10, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")

    for snr in SNR_EXACT:
        ax2.plot(DS, gain_exact[snr], color=SNR_SHADES[snr], lw=2, ls="--" if snr != SNR_SIM else "-",
                 label=f"exact, {snr:.0f} dB")
    gm, gs = gain_sim.mean(0), gain_sim.std(0)
    ax2.errorbar(DS, gm, yerr=gs, fmt="^", color=SNR_SHADES[SNR_SIM], ms=8, mec="white", mew=1.5, capsize=3,
                 label=f"simulated, {SNR_SIM:.0f} dB (10 seeds × 200)")
    ax2.axhline(0, color=TEXT2, lw=0.8)
    ax2.set_ylim(0, 1.55)                                              # headroom so the legend clears the curves
    ax2.set_ylabel("gain of joint over frequency-only (dB)", color=TEXT)
    ax2.set_title("(b) Spatial gain vs pilot spacing", color=TEXT, fontsize=10, loc="left")
    ax2.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.012, "NMSE = Σ‖e‖² / Σ‖h‖² (conventions v1.2). D = 16 is the identifiability limit "
             "K/L (derivations B3). Oracle = true covariance (benchmark).", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = ROOT / "results"
    fig.savefig(out / f"{NAME}.png", dpi=160)

    print("  D | pilots | LS+interp | freq-only | joint | gain sim (10 dB) | exact gain 0 / 10 / 20 dB")
    for j, D in enumerate(DS):
        print(f" {D:2d} | {64 // D:6d} | {db(sim['ls_interp'][:, j].mean()):8.2f} | {db(sim['lmmse_freq'][:, j].mean()):8.2f} |"
              f" {db(sim['lmmse_joint_oracle'][:, j].mean()):6.2f} | {gm[j]:5.2f} +- {gs[j]:.2f} |"
              f" {gain_exact[0.0][j]:.2f} / {gain_exact[10.0][j]:.2f} / {gain_exact[20.0][j]:.2f}")
    record = dict(experiment=NAME, version="conventions v1.4", numpy_version=np.__version__,
                  config=dict(K=64, L=CFG["L"], Nr=2, Nt=2, rho=CFG["rho_t"], snr_db_sim=SNR_SIM, D=DS),
                  seeds=dict(test_channels=[SEED_TEST + s for s in seeds], noise=[SEED_NOISE + s for s in seeds]),
                  n_test_per_seed=CFG["n_test"],
                  nmse_definition="ratio of means: sum ||h_hat-h||^2 / sum ||h||^2 over the test set (v1.2)",
                  x_name="D", x=DS,
                  results={e: dict(nmse_mean=sim[e].mean(0).tolist(), nmse_std=sim[e].std(0).tolist(),
                                   nmse_exact=ex_sim[e], nmse_per_seed=sim[e].tolist()) for e in EST},
                  spatial_gain_db=dict(sim_mean=gm.tolist(), sim_std=gs.tolist(),
                                       exact={str(k): v for k, v in gain_exact.items()}))
    (out / f"{NAME}.json").write_text(json.dumps(record, indent=2))
    print(f"saved results/{NAME}.png and results/{NAME}.json")


if __name__ == "__main__":
    main()
