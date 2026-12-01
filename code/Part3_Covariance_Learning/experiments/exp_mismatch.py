"""Proposal Experiment 4 (Member 3): covariance mismatch and relearning.

The "fixed" covariance is learned once under the training condition (rho = 0.7, tau = 50 ns, L = 4; structured,
from noisy pilots, B = 50) and then used on other test conditions. "relearned" repeats the same learner with
B = 50 training blocks from the NEW condition (disjoint from the test channels). Mismatch is applied to:
  rho_mag    spatial correlation magnitude  rho in {0, 0.3, 0.5, 0.7, 0.9, 0.95}
  rho_phase  spatial correlation phase      rho = 0.7 exp(j theta), theta in {0, 45, 90, 135, 180} degrees
  tau        delay-profile decay            tau in {25, 50, 100, 200, 400} ns (L = 4 both times)
  taps       number of taps                 L in {4, 8, 12, 16}; the fixed learner assumed L = 4,
                                            the relearner assumes only L <= 16 (cyclic prefix)
At 0 and 10 dB; training and test SNR are equal. All 2x2, D = 4.

Run from the Member 3 folder:  python experiments/exp_mismatch.py
"""
import numpy as np

from runner import (CFG, SEEDS, db, estimate_lmmse, estimate_ls_interp, finish, freq_cov, line, nmse, plt,
                    save_json, sigma2_of, style_axes, summary, test_set, train_set, true_cov)
from learning import learn_structured

NAME = "exp_mismatch"
B_TRAIN = 50
SNRS = [0, 10]
NOMINAL = dict(CFG)
SCENARIOS = {
    "rho_mag": ("test |ρ| (trained at 0.7)", [0.0, 0.3, 0.5, 0.7, 0.9, 0.95],
                lambda v: dict(rho_t=v, rho_r=v)),
    "rho_phase": ("test phase of ρ, degrees (trained at 0)", [0, 45, 90, 135, 180],
                  lambda v: dict(rho_t=0.7 * np.exp(1j * np.deg2rad(v)), rho_r=0.7 * np.exp(1j * np.deg2rad(v)))),
    "tau": ("test delay decay τ, ns (trained at 50)", [25, 50, 100, 200, 400],
            lambda v: dict(tau=v * 1e-9)),
    "taps": ("test number of taps L (trained at 4)", [4, 8, 12, 16], lambda v: dict(L=v)),
}
KEYS = ["ls_interp", "lmmse_freq", "lmmse_joint_oracle", "lmmse_fixed", "lmmse_joint_plugin"]
LABELS = {"lmmse_joint_plugin": "Relearned under test condition", "lmmse_fixed": "Fixed (learned at nominal)",
          "lmmse_freq": "LMMSE, frequency only (true R_f of test)"}


def run_scenario(name, values, change, snr):
    s2 = sigma2_of(snr)
    res = {k: np.zeros((len(SEEDS), len(values))) for k in KEYS}
    for i, s in enumerate(SEEDS):
        _, y_nom = train_set(NOMINAL, s, s2, B_TRAIN)
        R_fixed = learn_structured(NOMINAL, sigma2=s2, y=y_nom)["R"]
        for j, v in enumerate(values):
            cfg = dict(NOMINAL, **change(v))
            h, y, A = test_set(cfg, s, s2)
            _, y_tr = train_set(cfg, s, s2, B_TRAIN)
            L_assumed = cfg["cp"] if name == "taps" else cfg["L"]
            R_new = learn_structured(cfg, sigma2=s2, y=y_tr, L=L_assumed)["R"]
            covs = {"lmmse_freq": np.kron(freq_cov(cfg), np.eye(cfg["Nt"] * cfg["Nr"])),
                    "lmmse_joint_oracle": true_cov(cfg), "lmmse_fixed": R_fixed, "lmmse_joint_plugin": R_new}
            for k, R in covs.items():
                res[k][i, j] = nmse(h, estimate_lmmse(y, A, R, s2))
            res["ls_interp"][i, j] = nmse(h, estimate_ls_interp(y, cfg))
    return res


def main():
    fig, axes = plt.subplots(len(SNRS), len(SCENARIOS), figsize=(16, 7.5))
    all_results = {}
    for c, (name, (xlabel, values, change)) in enumerate(SCENARIOS.items()):
        for r, snr in enumerate(SNRS):
            res = run_scenario(name, values, change, snr)
            oracle = res["lmmse_joint_oracle"].mean(0)
            all_results[f"{name}_snr{snr}"] = dict(
                x=values, nmse={k: summary(v) for k, v in res.items()},
                loss_vs_oracle_db={k: db(v.mean(0) / oracle).tolist() for k, v in res.items()})
            for k in KEYS:
                line(axes[r, c], values, res[k], k, label=LABELS.get(k))
            style_axes(axes[r, c], xlabel, "NMSE (dB)", f"SNR {snr} dB")
            print(f"\n--- {name}, SNR {snr} dB: NMSE (dB), x = {values}")
            for k, v in res.items():
                print(f"{k:22s} " + " ".join(f"{x:7.2f}" for x in db(v.mean(0))))
    save_json(NAME, CFG, "see results.<scenario>.x", [], all_results, n_train=B_TRAIN,
              training_source="ls_estimates")
    finish(fig, axes, NAME, f"2×2, D = 4; structured learner on noisy pilots, B = {B_TRAIN}; "
           "10 seeds × 200 test channels", ncol=5)


if __name__ == "__main__":
    main()
