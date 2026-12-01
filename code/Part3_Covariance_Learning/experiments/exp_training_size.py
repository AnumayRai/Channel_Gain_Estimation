"""Proposal Experiment 3 (Member 3): how many training blocks are needed?

2x2, K = 64, L = 4, D = 4. B in {5, 10, 20, 50, 100, 200} independent training blocks. Three conditions:
(0 dB, rho 0.7), (10 dB, rho 0.7), (0 dB, rho 0.9). Structured and sample covariance, each learned from true
channels and from noisy pilots. For every seed the training sets are nested (the first B of the same draw).
Metrics: NMSE on the held-out test set (std over the 10 training/test draws), relative error of the full
covariance and of each factor R_f, R_t, R_r, learning time. Also: the structured pilot learner when only L <= cyclic prefix (16) is assumed.

Run from the Member 3 folder:  python experiments/exp_training_size.py
"""
import numpy as np

from runner import (CFG, SEEDS, STYLE, db, estimate_lmmse, exp_corr, factors, finish, freq_cov, learn_all, line, nmse, plt, rel_error,
                    save_json, sigma2_of, style_axes, summary, test_set, train_set, true_cov)
from learning import learn_structured

NAME = "exp_training_size"
CONDITIONS = [(0, 0.7), (10, 0.7), (0, 0.9)]          # (SNR dB, rho)
LEARNED = ["lmmse_joint_plugin", "lmmse_joint_plugin_true", "lmmse_sample_ls", "lmmse_sample_true"]
FACTORS = ["R_f", "R_t", "R_r"]


def run_condition(cfg, snr):
    sizes = cfg["train_sizes"]
    s2 = sigma2_of(snr)
    R_true = true_cov(cfg)
    R_fo = np.kron(freq_cov(cfg), np.eye(cfg["Nt"] * cfg["Nr"]))
    keys = LEARNED + ["lmmse_joint_plugin_L16", "lmmse_joint_oracle", "lmmse_freq"]
    res = {k: np.zeros((len(SEEDS), len(sizes))) for k in keys}
    err = {k: np.zeros((len(SEEDS), len(sizes))) for k in LEARNED}
    secs = {k: np.zeros((len(SEEDS), len(sizes))) for k in LEARNED}
    ferr = {k: np.zeros((len(FACTORS), len(SEEDS), len(sizes))) for k in LEARNED}
    truth = [freq_cov(cfg), exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"])]
    rho_hat = np.zeros((len(SEEDS), len(sizes)), dtype=complex)
    for i, s in enumerate(SEEDS):
        h, y, A = test_set(cfg, s, s2)
        H_all, y_all = train_set(cfg, s, s2, max(sizes))
        res["lmmse_joint_oracle"][i] = nmse(h, estimate_lmmse(y, A, R_true, s2))
        res["lmmse_freq"][i] = nmse(h, estimate_lmmse(y, A, R_fo, s2))
        for j, B in enumerate(sizes):
            learned = learn_all(cfg, H_all[:B], y_all[:B], s2)
            for k, v in learned.items():
                res[k][i, j] = nmse(h, estimate_lmmse(y, A, v["R"], s2))
                err[k][i, j] = rel_error(v["R"], R_true)
                secs[k][i, j] = v["learn_seconds"]
                ferr[k][:, i, j] = [rel_error(a, b) for a, b in zip(factors(v, cfg), truth)]
            rho_hat[i, j] = learned["lmmse_joint_plugin"]["rho_t"]
            R16 = learn_structured(cfg, sigma2=s2, y=y_all[:B], L=cfg["cp"])["R"]
            res["lmmse_joint_plugin_L16"][i, j] = nmse(h, estimate_lmmse(y, A, R16, s2))
    return res, err, secs, rho_hat, ferr


def main():
    sizes = CFG["train_sizes"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    all_results = {}
    for c, (snr, rho) in enumerate(CONDITIONS):
        cfg = dict(CFG, rho_t=rho, rho_r=rho)
        res, err, secs, rho_hat, ferr = run_condition(cfg, snr)
        key = f"snr{snr}_rho{rho}"
        all_results[key] = dict(
            nmse={k: summary(v) for k, v in res.items()},
            cov_rel_error={k: v.mean(0).tolist() for k, v in err.items()},
            factor_rel_error={k: {n: v[m].mean(0).tolist() for m, n in enumerate(FACTORS)} for k, v in ferr.items()},
            learn_seconds_median={k: np.median(v, 0).tolist() for k, v in secs.items()},
            rho_t_hat_abs_mean=np.abs(rho_hat).mean(0).tolist(),
            rho_t_hat_abs_std=np.abs(rho_hat).std(0).tolist(),
        )
        for k in LEARNED + ["lmmse_joint_oracle", "lmmse_freq"]:
            line(axes[0, c], sizes, res[k], k)
        for k in LEARNED:
            label, colour, marker, ls = STYLE[k]
            axes[1, c].plot(sizes, err[k].mean(0), color=colour, marker=marker, ls=ls, label=label)
        style_axes(axes[0, c], "", "NMSE (dB)", f"SNR {snr} dB, ρ = {rho}")
        style_axes(axes[1, c], "training blocks B", "relative covariance error", "")
        axes[1, c].set_xscale("log")
        axes[1, c].set_yscale("log")
        axes[0, c].set_xticks(sizes, [str(b) for b in sizes])

        print(f"\n--- SNR {snr} dB, rho {rho}: NMSE (dB), B = {sizes}")
        for k, v in res.items():
            print(f"{k:26s} " + " ".join(f"{x:7.2f}" for x in db(v.mean(0))))
        print("covariance relative error:")
        for k, v in err.items():
            print(f"{k:26s} " + " ".join(f"{x:7.3f}" for x in v.mean(0)))
        print("factor relative error (columns = B):")
        for k, v in ferr.items():
            for m, n in enumerate(FACTORS):
                print(f"{k:26s} {n} " + " ".join(f"{x:7.3f}" for x in v[m].mean(0)))
    print("\nmedian learning time (ms) at B =", sizes[-1],
          {k: round(1e3 * float(np.median(v[:, -1])), 2) for k, v in secs.items()})
    save_json(NAME, CFG, "n_train", sizes, all_results, n_train=sizes,
              training_source="per estimator: *_true = true_channels, other learned = ls_estimates")
    finish(fig, axes, NAME, "2×2, L = 4, D = 4; 10 independent training draws × 200 held-out test channels; "
           "band = ±1 std", ncol=3)


if __name__ == "__main__":
    main()
