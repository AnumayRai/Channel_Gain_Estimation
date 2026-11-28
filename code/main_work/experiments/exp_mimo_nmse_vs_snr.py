"""Experiment M1 (CLAUDE.md Task 3): MIMO channel-estimation NMSE vs SNR.

Setting (conventions PDF v1.1, Section 1): 2x2, K = 64, L = 4, D = 4, rho_t = rho_r = 0.7.
Estimators (all use the same y, A, sigma^2):
  ls_interp           LS at pilots + linear interpolation per antenna pair
  lmmse_freq          LMMSE with R = R_f kron I       (frequency correlation only)
  lmmse_joint_oracle  LMMSE with R = R_f kron (R_t^T kron R_r)  (true covariance; a benchmark, not a practical receiver)
NMSE = ratio of means over the 200 test channels of each seed (v1.1); then mean +- std over 10 seeds.
The exact NMSE of each (linear) estimator is also computed (derivations PDF C4) and overlaid.

Run from main_work/:  python experiments/exp_mimo_nmse_vs_snr.py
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

NAME = "exp_mimo_nmse_vs_snr"
ESTIMATORS = ["ls_interp", "lmmse_freq", "lmmse_joint_oracle"]
LABELS = {"ls_interp": "LS + linear interp.", "lmmse_freq": "LMMSE, frequency only",
          "lmmse_joint_oracle": "LMMSE, joint (oracle)"}
# Reference palette, categorical slots 1-3 (documented to pass all CVD checks, light mode), plus
# distinct markers so identity never depends on colour alone.
COLORS = {"ls_interp": "#257de0", "lmmse_freq": "#f47230", "lmmse_joint_oracle": "#00b894"}
MARKERS = {"ls_interp": "o", "lmmse_freq": "s", "lmmse_joint_oracle": "^"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def lmmse_matrix(R, A, s2):
    RAh = R @ A.conj().T
    return np.linalg.solve(A @ RAh + s2 * np.eye(A.shape[0]), RAh.conj().T).conj().T


def run(cfg):
    snrs = cfg["snr_db"]
    seeds = list(range(cfg["n_seeds"]))
    _, _, A = generate_pilots(cfg)
    NtNr = cfg["Nt"] * cfg["Nr"]
    R_f = freq_cov(cfg)
    R = joint_cov(R_f, exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))
    R_fo = np.kron(R_f, np.eye(NtNr))
    W_ls = np.kron(ls_interp_matrix(cfg), np.eye(NtNr))

    per_seed = {e: np.zeros((len(seeds), len(snrs))) for e in ESTIMATORS}
    for i, s in enumerate(seeds):
        h = stack_h(generate_channel(cfg, seed=SEED_TEST + s, B=cfg["n_test"]))
        for j, snr in enumerate(snrs):
            s2 = 10 ** (-snr / 10)
            y = observe(h, A, s2, seed=SEED_NOISE + s)          # common noise across SNRs and estimators
            per_seed["ls_interp"][i, j] = nmse(h, estimate_ls_interp(y, cfg))
            per_seed["lmmse_freq"][i, j] = nmse(h, estimate_lmmse(y, A, R_fo, s2))
            per_seed["lmmse_joint_oracle"][i, j] = nmse(h, estimate_lmmse(y, A, R, s2))

    trR = np.trace(R).real
    exact = {"ls_interp": [], "lmmse_freq": [], "lmmse_joint_oracle": []}
    for snr in snrs:
        s2 = 10 ** (-snr / 10)
        exact["ls_interp"].append(linear_estimator_mse(W_ls, A, R, s2) / trR)
        exact["lmmse_freq"].append(linear_estimator_mse(lmmse_matrix(R_fo, A, s2), A, R, s2) / trR)
        exact["lmmse_joint_oracle"].append(linear_estimator_mse(lmmse_matrix(R, A, s2), A, R, s2) / trR)
    return snrs, seeds, per_seed, {e: np.array(v) for e, v in exact.items()}


def plot(snrs, per_seed, exact, path, L):
    db = lambda x: 10 * np.log10(x)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(TEXT2)
        ax.tick_params(colors=TEXT2)
        ax.set_xlabel("SNR (dB)", color=TEXT)
        ax.set_xticks(snrs)

    for e in ESTIMATORS:
        m, s = per_seed[e].mean(0), per_seed[e].std(0)
        ax1.fill_between(snrs, db(m - s), db(m + s), color=COLORS[e], alpha=0.18, lw=0)
        ax1.plot(snrs, db(m), color=COLORS[e], lw=2, marker=MARKERS[e], ms=8, mec="white", mew=1.5,
                 label=LABELS[e])
        ax1.plot(snrs, db(exact[e]), color=TEXT2, lw=1, ls="--", zorder=1)
    ax1.plot([], [], color=TEXT2, lw=1, ls="--", label="exact formula (derivations C4)")
    ax1.set_ylabel("NMSE (dB)", color=TEXT)
    ax1.set_title(f"(a) NMSE vs SNR: 2×2, L = {L}, D = 4, ρ = 0.7", color=TEXT, fontsize=10, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="lower left")
    ax1.annotate("interpolation error floor", xy=(30, db(per_seed["ls_interp"].mean(0)[-1])),
                 xytext=(18.5, -16.5), fontsize=8.5, color=TEXT2,
                 arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))

    gain = 10 * np.log10(per_seed["lmmse_freq"] / per_seed["lmmse_joint_oracle"])     # per seed, dB
    gm, gs = gain.mean(0), gain.std(0)
    c = COLORS["lmmse_joint_oracle"]
    ax2.fill_between(snrs, gm - gs, gm + gs, color=c, alpha=0.18, lw=0)
    ax2.plot(snrs, gm, color=c, lw=2, marker=MARKERS["lmmse_joint_oracle"], ms=8, mec="white", mew=1.5)
    ax2.plot(snrs, db(exact["lmmse_freq"] / exact["lmmse_joint_oracle"]), color=TEXT2, lw=1, ls="--")
    ax2.axhline(0, color=TEXT2, lw=0.8)
    ax2.set_ylabel("gain of joint over frequency-only (dB)", color=TEXT)
    ax2.set_title("(b) Spatial gain (same channels and noise)", color=TEXT, fontsize=10, loc="left")
    fig.text(0.01, 0.01, "10 seeds × 200 channels per point; band = ±1 std over seeds; "
             "NMSE = Σ‖e‖² / Σ‖h‖² (conventions v1.1). Oracle = true covariance (benchmark, not a practical receiver).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)


def main():
    # optional argument: number of taps L (default 4 from config; "8" gives the L = 8 repeat, CLAUDE.md Task 5)
    cfg = dict(CFG)
    if len(sys.argv) > 1:
        cfg["L"] = int(sys.argv[1])
    name = NAME if cfg["L"] == CFG["L"] else f"{NAME}_L{cfg['L']}"
    snrs, seeds, per_seed, exact = run(cfg)
    out_dir = ROOT / "results"
    plot(snrs, per_seed, exact, out_dir / f"{name}.png", cfg["L"])

    print(" SNR | " + " | ".join(f"{e:>28s}" for e in ESTIMATORS) + " | gain (dB)")
    for j, snr in enumerate(snrs):
        cells = []
        for e in ESTIMATORS:
            m, s = per_seed[e][:, j].mean(), per_seed[e][:, j].std()
            cells.append(f"{10*np.log10(m):7.2f} dB (exact {10*np.log10(exact[e][j]):7.2f})")
        g = 10 * np.log10(per_seed["lmmse_freq"][:, j] / per_seed["lmmse_joint_oracle"][:, j])
        print(f" {snr:3d} | " + " | ".join(f"{c:>28s}" for c in cells) + f" | {g.mean():.2f} +- {g.std():.2f}")
    dev = {e: float(np.max(np.abs(per_seed[e].mean(0) / exact[e] - 1))) for e in ESTIMATORS}
    print("max |simulated/exact - 1|:", {e: f"{v:.2%}" for e, v in dev.items()})

    results = {e: dict(nmse_mean=per_seed[e].mean(0).tolist(), nmse_std=per_seed[e].std(0).tolist(),
                       nmse_db_mean=(10 * np.log10(per_seed[e].mean(0))).tolist(),
                       nmse_exact=exact[e].tolist(), nmse_per_seed=per_seed[e].tolist())
               for e in ESTIMATORS}
    gain = 10 * np.log10(per_seed["lmmse_freq"] / per_seed["lmmse_joint_oracle"])
    record = dict(
        experiment=name, version="conventions v1.2", numpy_version=np.__version__,
        config={k: (v if not isinstance(v, complex) else [v.real, v.imag]) for k, v in cfg.items()},
        seeds=dict(test_channels=[SEED_TEST + s for s in seeds], noise=[SEED_NOISE + s for s in seeds]),
        n_test_per_seed=cfg["n_test"], n_train=None, training_source=None,
        nmse_definition="ratio of means: sum ||h_hat-h||^2 / sum ||h||^2 over the test set (v1.1)",
        x_name="snr_db", x=list(snrs), results=results,
        spatial_gain_db=dict(mean=gain.mean(0).tolist(), std=gain.std(0).tolist()),
        max_rel_dev_sim_vs_exact=dev,
        notes="lmmse_joint_oracle uses the true covariance: a benchmark, not a practical receiver.",
    )
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2))
    print(f"saved results/{name}.png and results/{name}.json")


if __name__ == "__main__":
    main()
