"""Diagnostic: why the agreed NMSE differs from the theoretical NMSE formula (derivations PDF, C2.1).

Compares, for the oracle joint LMMSE:
  theory  = tr(C_e) / tr(R)                       (CLAUDE.md "theoretical oracle NMSE")
  ROM     = sum_b ||e_b||^2 / sum_b ||h_b||^2      (ratio of means)
  MOR     = mean_b ( ||e_b||^2 / ||h_b||^2 )       (mean of ratios = agreed NMSE, conventions v1.0)
Run from main_work/:  python experiments/diag_nmse_definitions.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, SEED_TEST, SEED_NOISE                       # noqa: E402
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h, pdp   # noqa: E402
from estimators import estimate_lmmse                               # noqa: E402

B_PER_SEED = 10000


def setup(cfg):
    K, Nt, Nr = cfg["K"], cfg["Nt"], cfg["Nr"]
    P = np.arange(0, K, cfg["D"])
    A = np.kron(np.eye(K)[P], np.eye(Nt * Nr))                    # derivations PDF, B2
    R_f = freq_cov(cfg)
    R_t, R_r = exp_corr(Nt, cfg["rho_t"]), exp_corr(Nr, cfg["rho_r"])
    return A, joint_cov(R_f, R_t, R_r), np.kron(R_f, np.eye(Nt * Nr))


def run(cfg, snr_db, seed, R_assumed=None):
    """Returns per-realization ||e||^2 and ||h||^2, plus the error vectors (for the covariance check)."""
    A, R, _ = setup(cfg)
    R_use = R if R_assumed is None else R_assumed
    s2 = 10 ** (-snr_db / 10)
    h = stack_h(generate_channel(cfg, seed=SEED_TEST + seed, B=B_PER_SEED))
    rng = np.random.default_rng(SEED_NOISE + seed)
    n = np.sqrt(s2 / 2) * (rng.standard_normal((B_PER_SEED, A.shape[0])) + 1j * rng.standard_normal((B_PER_SEED, A.shape[0])))
    e = estimate_lmmse(h @ A.T + n, A, R_use, s2) - h
    return np.sum(np.abs(e) ** 2, 1), np.sum(np.abs(h) ** 2, 1), e


def theory(cfg, snr_db):
    A, R, _ = setup(cfg)
    s2 = 10 ** (-snr_db / 10)
    C = A @ R @ A.conj().T + s2 * np.eye(A.shape[0])
    Ce = R - R @ A.conj().T @ np.linalg.solve(C, A @ R)
    return np.trace(Ce).real / np.trace(R).real, Ce


def effective_dof(cfg):
    """||h||^2 = K * sum_l p_l * g_l^H g_l is a weighted sum of exponentials with weights K p_l mu_i
    (mu_i = eigenvalues of R_t^T kron R_r). Effective number of independent terms = (sum w)^2 / sum w^2."""
    mu = np.linalg.eigvalsh(np.kron(exp_corr(cfg["Nt"], cfg["rho_t"]).T, exp_corr(cfg["Nr"], cfg["rho_r"])))
    w = np.outer(pdp(cfg), mu).ravel()
    return w.sum() ** 2 / np.sum(w ** 2)


def main():
    out = {}
    cfg = dict(CFG)
    print("1) Main setting (2x2, K=64, L=4, D=4, rho=0.7), 10 seeds x 10,000 channels")
    out["main"] = []
    for snr in (0, 10, 20, 30):
        th, Ce = theory(cfg, snr)
        rom, mor, cov_err = [], [], []
        for s in range(10):
            ee, hh, e = run(cfg, snr, s)
            rom.append(ee.sum() / hh.sum())
            mor.append(np.mean(ee / hh))
            if s == 0:
                Ce_hat = e.T @ e.conj() / e.shape[0]
                cov_err.append(np.linalg.norm(Ce_hat - Ce) / np.linalg.norm(Ce))
        rom, mor = np.array(rom), np.array(mor)
        row = dict(snr_db=snr, theory=th, rom_mean=rom.mean(), rom_std=rom.std(), mor_mean=mor.mean(),
                   mor_std=mor.std(), rom_gap=rom.mean() / th - 1, mor_gap=mor.mean() / th - 1,
                   error_cov_rel_err=cov_err[0])
        out["main"].append(row)
        print(f"  {snr:2d} dB  theory {th:.5f} | ROM {rom.mean():.5f} +- {rom.std():.5f} ({row['rom_gap']:+.2%})"
              f" | MOR {mor.mean():.5f} +- {mor.std():.5f} ({row['mor_gap']:+.2%})"
              f" | ||Cov(e)_sample - C_e||/||C_e|| = {cov_err[0]:.3f}")

    print("\n2) Gap vs number of effectively independent terms in ||h||^2 (SNR 10 dB, 3 seeds)")
    out["dof"] = []
    cases = [("2x2, rho=0.9, L=4", dict(CFG, rho_t=0.9, rho_r=0.9)),
             ("2x2, rho=0.7, L=4 (main)", dict(CFG)),
             ("2x2, rho=0.0, L=4", dict(CFG, rho_t=0.0, rho_r=0.0)),
             ("2x2, rho=0.7, L=8", dict(CFG, L=8)),
             ("SISO 1x1, L=4 (Member 1)", dict(CFG, Nr=1, Nt=1)),
             ("4x4, rho=0.7, L=4", dict(CFG, Nr=4, Nt=4))]
    for name, c in cases:
        th, _ = theory(c, 10)
        res = [run(c, 10, s) for s in range(3)]
        ee = np.concatenate([r[0] for r in res]); hh = np.concatenate([r[1] for r in res])
        dof = effective_dof(c)
        row = dict(case=name, eff_dof=dof, rom_gap=ee.sum() / hh.sum() / th - 1, mor_gap=np.mean(ee / hh) / th - 1)
        out["dof"].append(row)
        print(f"  {name:26s} effective dof {dof:5.2f} | ROM gap {row['rom_gap']:+.2%} | MOR gap {row['mor_gap']:+.2%}")

    print("\n3) Does the conclusion change? Spatial gain (freq-only vs joint, rho=0.7, 10 dB, 3 seeds)")
    _, _, R_fo = setup(cfg)
    res_j = [run(cfg, 10, s) for s in range(3)]
    res_f = [run(cfg, 10, s, R_assumed=R_fo) for s in range(3)]
    gain = {}
    for name, f in (("ROM", lambda r: sum(x[0].sum() for x in r) / sum(x[1].sum() for x in r)),
                    ("MOR", lambda r: np.mean(np.concatenate([x[0] / x[1] for x in r])))):
        gain[name] = 10 * np.log10(f(res_f) / f(res_j))
        print(f"  {name}: joint {10*np.log10(f(res_j)):.2f} dB, freq-only {10*np.log10(f(res_f)):.2f} dB, gain {gain[name]:.2f} dB")
    out["spatial_gain_db"] = gain

    out["note"] = "theory = tr(C_e)/tr(R); ROM = ratio of means; MOR = mean of per-realization ratios"
    path = Path(__file__).resolve().parents[1] / "results" / "diag_nmse_definitions.json"
    out["version"] = "conventions v1.4"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved {path.name}")


if __name__ == "__main__":
    main()
