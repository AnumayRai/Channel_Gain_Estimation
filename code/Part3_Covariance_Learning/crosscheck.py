"""Cross-check of Member 3's code against Member 1's and Member 2's work.

Member 1: same SISO channel and noise through both sets of learners, and Member 1's saved results (Experiment 1
and the learning curve of 1b) reproduced with Member 3's learners and the shared estimators.
Needs ../Part1_Frequency_Correlation_SISO (Member 1's package) and ../Part2_Spatial_Correlation_MIMO/main_work (shared core).
Member 2: the reference numbers of "Handover to Member 3", Sec. 5 (true R_f, learned spatial factors, B = 50).

Run from member3/:  python crosscheck.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "experiments"))
from runner import (CFG, SEEDS, db, estimate_lmmse, freq_cov, joint_cov, nmse, sigma2_of, test_set,   # noqa: E402
                    train_set, true_cov)
from estimators import estimate_spatial_factors, ls_at_pilots                                        # noqa: E402
from learning import (learn_pdp_from_channels, learn_pdp_from_pilots, learn_sample_cov,          # noqa: E402
                      learn_structured, pdp_to_cov)
from pilots import generate_pilots                                                                  # noqa: E402

M1 = HERE.parent / "Part1_Frequency_Correlation_SISO"


def member1():
    if not M1.exists():
        print(f"Member 1: package not found at {M1}")
        return False
    sys.path.insert(0, str(M1))
    import siso_ofdm as so
    cfg = dict(CFG, Nr=1, Nt=1)
    s2, K, P = 0.1, cfg["K"], np.arange(0, cfg["K"], cfg["D"])
    H, y = train_set(cfg, 0, s2, 50)                        # H: (B, K, 1, 1)
    H1 = H[:, :, 0, 0]
    h_p = ls_at_pilots(y, cfg)[:, :, 0, 0]
    diffs = {
        "tap powers from pilots": np.abs(learn_pdp_from_pilots(y, cfg, s2)
                                         - so.learn_pdp_from_pilots(h_p, K, P, cfg["L"], s2)[1]).max(),
        "tap powers from true channels": np.abs(learn_pdp_from_channels(H, cfg["L"])
                                                - so.learn_pdp_from_channels(H1, cfg["L"])[1]).max(),
        "sample covariance, true channels": np.abs(learn_sample_cov(cfg, H=H)["R"] - so.learn_sample_cov(H1)).max(),
        "R_f from tap powers": np.abs(pdp_to_cov(so.pdp(cfg["L"]), K) - so.freq_cov(K, so.pdp(cfg["L"]))).max(),
    }
    for name, v in diffs.items():
        print(f"Member 1 | {name:34s} max abs difference {v:.1e}")
    return all(v < 1e-9 for v in diffs.values())


def member1_results():
    """Member 1's saved NMSE values, recomputed from Member 1's data with Member 3's and the shared code."""
    if not M1.exists():
        return False
    import siso_ofdm as so
    saved = {n: json.loads((M1 / "results" / (n + ".json")).read_text())["results"]
             for n in ("exp1_nmse_vs_snr", "exp1b_learning_and_pitfalls")}
    cfg, m1 = dict(CFG, Nr=1, Nt=1), dict(so.CFG)
    _, _, A = generate_pilots(cfg)
    R_true = freq_cov(cfg)

    def data(seed, noise_seed, s2, B=None):             # Member 1's channels (B, K) and LS values at pilots
        H = so.gen_channel(m1, seed, B)
        return H, so.ls_at_pilots(so.observe(H, m1, s2, noise_seed), m1)

    def values(h, y, s2, H_tr, y_tr):
        H4 = H_tr[:, :, None, None]
        covs = {"lmmse_freq": R_true,
                "lmmse_freq_pdp_ls": learn_structured(cfg, sigma2=s2, y=y_tr)["R"],
                "lmmse_freq_pdp_true": learn_structured(cfg, H=H4)["R"],
                "lmmse_freq_sample_true": learn_sample_cov(cfg, H=H4)["R"]}
        return {k: nmse(h, estimate_lmmse(y, A, R, s2)) for k, R in covs.items()}

    def compare(label, mine, theirs):
        dev = max(float(np.max(np.abs(np.mean(v, axis=0) / np.array(theirs[k]) - 1))) for k, v in mine.items())
        print(f"Member 1 | {label:34s} max relative difference {dev:.1e}")
        return dev < 1e-6

    snrs, sizes = cfg["snr_db"], cfg["train_sizes"]
    e1 = {}
    curve = {}
    for i, s in enumerate(SEEDS):
        for j, snr in enumerate(snrs):                                   # Experiment 1, B = 200
            s2 = sigma2_of(snr)
            h, y = data(s, 2000 + s, s2)
            for k, v in values(h, y, s2, *data(1000 + s, 3000 + s, s2, m1["n_train"])).items():
                e1.setdefault(k, np.zeros((len(SEEDS), len(snrs))))[i, j] = v
        s2 = sigma2_of(10)                                               # Experiment 1b, 10 dB
        h, y = data(s, 2000 + s, s2)
        for j, B in enumerate(sizes):
            for k, v in values(h, y, s2, *data(1000 + s, 3000 + s, s2, B)).items():
                if k != "lmmse_freq":
                    curve.setdefault(k, np.zeros((len(SEEDS), len(sizes))))[i, j] = v
    a = compare("saved Experiment 1 (4 x 7 values)", e1,
                {k: saved["exp1_nmse_vs_snr"][k]["nmse_mean"] for k in e1})
    b = compare("saved learning curve (3 x 6)", curve,
                {k: saved["exp1b_learning_and_pitfalls"][k]["nmse_mean_vs_B"] for k in curve})
    return a and b


def member2():
    # (SNR dB, rho): oracle, plug-in corrected, plug-in uncorrected, frequency only
    reference = {(10, 0.7): (-16.64, -16.63, -16.63, -16.24),       # one seed
                 (0, 0.7): (-8.87, -8.84, -8.49, -7.90),
                 (0, 0.9): (-10.14, -10.01, -8.95, -7.91),
                 (-5, 0.9): (-6.99, -6.66, -5.29, -4.64)}
    ok = True
    for (snr, rho), ref in reference.items():
        cfg = dict(CFG, rho_t=rho, rho_r=rho)
        s2, R_f = sigma2_of(snr), freq_cov(cfg)
        vals = []
        for s in SEEDS[:1] if snr == 10 else SEEDS:
            h, y, A = test_set(cfg, s, s2)
            _, y_tr = train_set(cfg, s, s2, 50)
            H_P = ls_at_pilots(y_tr, cfg)
            covs = [true_cov(cfg), joint_cov(R_f, *estimate_spatial_factors(H_P, sigma2=s2)),
                    joint_cov(R_f, *estimate_spatial_factors(H_P)), np.kron(R_f, np.eye(4))]
            vals.append([nmse(h, estimate_lmmse(y, A, R, s2)) for R in covs])
        got = db(np.mean(vals, axis=0))
        match = np.allclose(got, ref, atol=0.011)
        ok &= match
        print(f"Member 2 | SNR {snr:3d} dB, rho {rho}: ours {np.round(got, 2)}  handover {ref}  match={match}")
    return ok


def main():
    results = [member1(), member1_results(), member2()]
    print("CROSS-CHECK PASSED" if all(results) else "CROSS-CHECK FOUND DIFFERENCES")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
