"""Proposal Experiment 1 with learned covariances (Member 3): does covariance learning improve estimation?

2x2, K = 64, L = 4, D = 4, rho = 0.7, B = 50 training blocks at the same SNR as the test.
All estimators see the same test pilots. lmmse_fixed assumes a flat delay profile over the 16-sample cyclic
prefix and no spatial correlation (what a receiver might assume without learning anything).

Run from the Member 3 folder:  python experiments/exp_learned_nmse_vs_snr.py
"""
import numpy as np

from runner import (CFG, SEEDS, STYLE, db, estimate_lmmse, estimate_ls_interp, finish, freq_cov, learn_all, line, nmse,
                    plt, save_json, sigma2_of, style_axes, summary, test_set, train_set, true_cov)
from learning import pdp_to_cov

NAME = "exp_learned_nmse_vs_snr"
B_TRAIN = 50


def run(cfg):
    snrs, N = cfg["snr_db"], cfg["Nt"] * cfg["Nr"]
    R_true = true_cov(cfg)
    R_fo = np.kron(freq_cov(cfg), np.eye(N))
    R_fixed = np.kron(pdp_to_cov(np.full(cfg["cp"], 1 / cfg["cp"]), cfg["K"]), np.eye(N))
    res = {}
    for i, s in enumerate(SEEDS):
        for j, snr in enumerate(snrs):
            s2 = sigma2_of(snr)
            h, y, A = test_set(cfg, s, s2)
            H_tr, y_tr = train_set(cfg, s, s2, B_TRAIN)
            covs = {"lmmse_freq": R_fo, "lmmse_joint_oracle": R_true, "lmmse_fixed": R_fixed}
            covs.update({k: v["R"] for k, v in learn_all(cfg, H_tr, y_tr, s2).items()})
            est = {k: estimate_lmmse(y, A, R, s2) for k, R in covs.items()}
            est["ls_interp"] = estimate_ls_interp(y, cfg)
            for k, h_hat in est.items():
                res.setdefault(k, np.zeros((len(SEEDS), len(snrs))))[i, j] = nmse(h, h_hat)
    return snrs, res


def main():
    cfg = dict(CFG)
    snrs, res = run(cfg)
    save_json(NAME, cfg, "snr_db", snrs, {k: summary(v) for k, v in res.items()},
              n_train=B_TRAIN, training_source="per estimator: *_true = true_channels, other learned = ls_estimates")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for k in ("ls_interp", "lmmse_fixed", "lmmse_freq", "lmmse_joint_oracle", "lmmse_joint_plugin",
              "lmmse_sample_ls"):
        line(axes[0], snrs, res[k], k, label="Fixed prior, nothing learned" if k == "lmmse_fixed" else None)
    style_axes(axes[0], "SNR (dB)", "NMSE (dB)", "(a) NMSE vs SNR")
    oracle = res["lmmse_joint_oracle"].mean(0)
    for k in ("lmmse_joint_plugin", "lmmse_joint_plugin_true", "lmmse_sample_ls", "lmmse_sample_true"):
        label, colour, marker, ls = STYLE[k]
        axes[1].plot(snrs, db(res[k].mean(0) / oracle), color=colour, marker=marker, ls=ls, label=label)
    style_axes(axes[1], "SNR (dB)", "loss relative to oracle (dB)", "(b) Learned covariance vs oracle")
    axes[1].legend(frameon=False, fontsize=8)
    finish(fig, axes, NAME, f"2×2, L = 4, D = 4, ρ = 0.7, B = {B_TRAIN} training blocks, 10 seeds × 200 test channels")

    print("NMSE (dB)  SNR: " + " ".join(f"{s:7d}" for s in snrs))
    for k, v in res.items():
        print(f"{k:26s} " + " ".join(f"{x:7.2f}" for x in db(v.mean(0))))


if __name__ == "__main__":
    main()
