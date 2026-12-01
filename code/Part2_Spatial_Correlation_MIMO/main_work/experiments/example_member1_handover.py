"""Runnable example and reference numbers for Member 1 (SISO-OFDM, LS + interpolation, frequency LMMSE, pilot spacing).

The code shown in docs/Handover_to_Member1.pdf. SISO is our MIMO code with Nt = Nr = 1 (then R_h = R_f).
Prints, and saves to results/member1_reference_numbers.json:
  1. NMSE vs SNR (D = 4): LS + linear interpolation and oracle frequency LMMSE, exact formula and simulation.
  2. NMSE vs pilot spacing D (10 and 20 dB), D from the proposal's Exp. 2 list.
  3. Band edge: exact per-subcarrier NMSE at the last subcarriers (20 dB).
Run from main_work/:  python experiments/example_member1_handover.py   (about 5 s)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CFG, SEED_TEST, SEED_NOISE                                    # noqa: E402
from channel import freq_cov, generate_channel, stack_h                          # noqa: E402
from pilots import generate_pilots, observe                                      # noqa: E402
from estimators import estimate_lmmse, estimate_ls_interp, ls_interp_matrix      # noqa: E402
from metrics import nmse, theoretical_nmse, linear_estimator_mse                 # noqa: E402

cfg = dict(CFG, Nt=1, Nr=1)                 # SISO: the only change to the shared config
SEEDS = range(cfg["n_seeds"])
D_LIST = [2, 4, 6, 8, 12, 16]               # proposal Exp. 2 (D = 6 and 12 do not divide K = 64; see the handover)


def db(x):
    return 10 * np.log10(x)


def exact(cfg_d, s2):
    """Exact NMSE of LS + interp and of the oracle LMMSE (derivations PDF C2, C4), and their per-subcarrier errors."""
    R_f = freq_cov(cfg_d)
    _, _, A = generate_pilots(cfg_d)
    M = ls_interp_matrix(cfg_d)                                       # W_LS = M (SISO), derivations PDF B4
    C = A @ R_f @ A.conj().T + s2 * np.eye(A.shape[0])
    W_mmse = np.linalg.solve(C, A @ R_f).conj().T                     # R A^H C^-1, without an explicit inverse
    out = {}
    for name, W in [("ls_interp", M), ("lmmse", W_mmse)]:
        E = W @ A - np.eye(cfg_d["K"])
        per_k = np.real(np.diag(E @ R_f @ E.conj().T) + s2 * np.diag(W @ W.conj().T))  # E|e_k|^2 (E|h_k|^2 = 1)
        out[name] = {"nmse": linear_estimator_mse(W, A, R_f, s2) / cfg_d["K"], "per_k": per_k}
    assert abs(out["lmmse"]["nmse"] - theoretical_nmse(R_f, A, s2)) < 1e-12
    return out


def simulate(cfg_d, s2):
    """Ratio-of-means NMSE per seed (10 seeds x 200 test channels), common noise across SNRs and estimators."""
    R_f = freq_cov(cfg_d)
    _, _, A = generate_pilots(cfg_d)
    res = {"ls_interp": [], "lmmse": []}
    for s in SEEDS:
        h = stack_h(generate_channel(cfg_d, seed=SEED_TEST + s))      # (200, K)
        y = observe(h, A, s2, seed=SEED_NOISE + s)
        res["ls_interp"].append(nmse(h, estimate_ls_interp(y, cfg_d)))
        res["lmmse"].append(nmse(h, estimate_lmmse(y, A, R_f, s2)))
    return {k: (float(np.mean(db(np.array(v)))), float(np.std(db(np.array(v))))) for k, v in res.items()}


out = {"experiment": "member1_reference_numbers", "version": "conventions v1.4", "config": cfg, "seeds": list(SEEDS),
       "n_test_per_seed": cfg["n_test"], "nmse_definition": "ratio of means (metrics.nmse), dB; mean and std over seeds",
       "snr_sweep_D4": [], "d_sweep": [], "band_edge_20dB": {}}

print("1. SISO, D = 4, L = 4: NMSE (dB) vs SNR   [exact | simulated mean +- std over 10 seeds]")
for snr in cfg["snr_db"]:
    s2 = 10 ** (-snr / 10)
    ex, sim = exact(cfg, s2), simulate(cfg, s2)
    row = {"snr_db": snr,
           "ls_interp_exact": db(ex["ls_interp"]["nmse"]), "ls_interp_sim": sim["ls_interp"],
           "lmmse_exact": db(ex["lmmse"]["nmse"]), "lmmse_sim": sim["lmmse"]}
    out["snr_sweep_D4"].append(row)
    print(f"  {snr:2d} dB  LS+interp {row['ls_interp_exact']:7.2f} | {sim['ls_interp'][0]:7.2f} +- {sim['ls_interp'][1]:.2f}"
          f"   LMMSE {row['lmmse_exact']:7.2f} | {sim['lmmse'][0]:7.2f} +- {sim['lmmse'][1]:.2f}")

print("\n2. NMSE (dB) vs pilot spacing D   [exact; simulated in brackets]")
for D in D_LIST:
    cfg_d = dict(cfg, D=D)
    n_p = len(generate_pilots(cfg_d)[0])
    row = {"D": D, "n_pilots": n_p, "last_pilot": int(generate_pilots(cfg_d)[0][-1]),
           "identifiable_L4": n_p >= 4, "identifiable_L8": n_p >= 8}
    for snr in (10, 20):
        s2 = 10 ** (-snr / 10)
        ex, sim = exact(cfg_d, s2), simulate(cfg_d, s2)
        row[f"{snr}dB"] = {"ls_interp_exact": db(ex["ls_interp"]["nmse"]), "ls_interp_sim": sim["ls_interp"],
                           "lmmse_exact": db(ex["lmmse"]["nmse"]), "lmmse_sim": sim["lmmse"]}
    out["d_sweep"].append(row)
    r10, r20 = row["10dB"], row["20dB"]
    print(f"  D={D:2d} ({n_p:2d} pilots, last at k={row['last_pilot']}):"
          f"  10 dB LS {r10['ls_interp_exact']:7.2f} [{r10['ls_interp_sim'][0]:7.2f}] LMMSE {r10['lmmse_exact']:7.2f} [{r10['lmmse_sim'][0]:7.2f}]"
          f"   20 dB LS {r20['ls_interp_exact']:7.2f} LMMSE {r20['lmmse_exact']:7.2f}")

print("\n3. Band edge at 20 dB: exact per-subcarrier NMSE (dB)")
for D in (4, 16):
    cfg_d = dict(cfg, D=D)
    ex = exact(cfg_d, 10 ** (-20 / 10))
    P = generate_pilots(cfg_d)[0]
    interior = [k for k in range(P[0], P[-1] + 1) if k not in set(P)]
    edge = list(range(P[-1] + 1, cfg["K"]))
    e = {}
    for name in ("ls_interp", "lmmse"):
        pk = ex[name]["per_k"]
        e[name] = {"between_pilots_mean": db(np.mean(pk[interior])), "beyond_last_pilot_mean": db(np.mean(pk[edge])),
                   "k63": db(pk[63]), "per_k_db": [db(v) for v in pk]}
    out["band_edge_20dB"][f"D{D}"] = {"last_pilot": int(P[-1]), "edge_subcarriers": edge, **e}
    print(f"  D={D:2d}: subcarriers {edge[0]}-{edge[-1]} lie beyond the last pilot (k={P[-1]})")
    for name in ("ls_interp", "lmmse"):
        print(f"     {name:9s} between pilots {e[name]['between_pilots_mean']:7.2f}   beyond last pilot "
              f"{e[name]['beyond_last_pilot_mean']:7.2f}   at k=63 {e[name]['k63']:7.2f}")

path = Path(__file__).resolve().parents[1] / "results" / "member1_reference_numbers.json"
path.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
print(f"\nsaved {path.name}")
