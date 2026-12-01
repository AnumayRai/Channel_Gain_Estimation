"""Independent checks of the Member 3 results against exact formulas (no Monte Carlo on the reference side).

For every SNR and seed 0:
  1. simulated oracle NMSE matches the theoretical formula tr(C_e)/tr(R)            (within 5 %, 10 seeds)
  2. simulated learned-covariance NMSE matches the exact error of that linear filter (within 5 %, 10 seeds)
  3. no learned filter has a lower exact error than the oracle                       (optimality of LMMSE)

Run from member3/:  python verify.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
from runner import (CFG, SEEDS, db, estimate_lmmse, learn_all, nmse, sigma2_of, test_set, train_set,   # noqa: E402
                    true_cov)
from metrics import linear_estimator_mse, theoretical_nmse                                            # noqa: E402


def lmmse_matrix(R, A, s2):
    RAh = R @ A.conj().T
    return np.linalg.solve(A @ RAh + s2 * np.eye(A.shape[0]), RAh.conj().T).conj().T


def main():
    cfg = dict(CFG)
    R = true_cov(cfg)
    ok = True
    print("SNR | oracle sim / theory (dB) | max |sim/exact-1| over learned | learned >= oracle")
    for snr in cfg["snr_db"]:
        s2 = sigma2_of(snr)
        sim, exact = {}, {}
        for s in SEEDS:
            h, y, A = test_set(cfg, s, s2)
            H_tr, y_tr = train_set(cfg, s, s2, 50)
            covs = {k: v["R"] for k, v in learn_all(cfg, H_tr, y_tr, s2).items()}
            covs["oracle"] = R
            for k, C in covs.items():
                sim.setdefault(k, []).append(nmse(h, estimate_lmmse(y, A, C, s2)))
                exact.setdefault(k, []).append(
                    linear_estimator_mse(lmmse_matrix(C, A, s2), A, R, s2) / np.trace(R).real)
        theory = theoretical_nmse(R, generate_A(cfg), s2)
        oracle_dev = abs(np.mean(sim["oracle"]) / theory - 1)
        dev = max(abs(np.mean(sim[k]) / np.mean(exact[k]) - 1) for k in sim if k != "oracle")
        optimal = all(min(np.array(exact[k]) / theory) >= 1 - 1e-9 for k in exact)
        ok &= oracle_dev < 0.05 and dev < 0.05 and optimal
        print(f"{snr:3d} | {db(np.mean(sim['oracle'])):7.2f} / {db(theory):7.2f}        | "
              f"{max(dev, oracle_dev):6.2%}                       | {optimal}")
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


def generate_A(cfg):
    from pilots import generate_pilots
    return generate_pilots(cfg)[2]


if __name__ == "__main__":
    sys.exit(main())
