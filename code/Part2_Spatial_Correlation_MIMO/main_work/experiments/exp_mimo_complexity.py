"""Stretch task (CLAUDE.md Task 5; proposal Experiment 6): runtime and memory of the full-covariance LMMSE
vs the Kronecker-structured LMMSE (derivations PDF D4), for array sizes 1x1, 2x2, 4x4, 8x8.

Both estimators give identical estimates (checked for every size), so the accuracy is the same; only cost differs.
Full: build R_h = R_f kron (R_t^T kron R_r) and the observation matrix A, then estimate_lmmse.
Kronecker: build S = R_t^T kron R_r, then estimate_lmmse_kron (two small eigen-decompositions).
Timing: median of repeated runs (wall clock, this machine). Memory: tracemalloc peak of NumPy allocations.

Run from main_work/:  python experiments/exp_mimo_complexity.py
"""
import json
import platform
import sys
import time
import tracemalloc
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
from estimators import estimate_lmmse, estimate_lmmse_kron                    # noqa: E402
from metrics import nmse                                                      # noqa: E402

NAME = "exp_mimo_complexity"
SIZES = [1, 2, 4, 8]
SNR_DB = 10.0
REPEATS = {1: 7, 2: 7, 4: 5, 8: 3}
COLORS = {"full": "#257de0", "kron": "#f47230"}            # reference palette slots 1-2
MARKERS = {"full": "o", "kron": "s"}
LABELS = {"full": "full-covariance LMMSE", "kron": "Kronecker-structured LMMSE (D4)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e7e7e7"


def run_full(cfg, y, s2):
    R = joint_cov(freq_cov(cfg), exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))
    _, _, A = generate_pilots(cfg)
    return estimate_lmmse(y, A, R, s2)


def run_kron(cfg, y, s2):
    S = np.kron(exp_corr(cfg["Nt"], cfg["rho_t"]).T, exp_corr(cfg["Nr"], cfg["rho_r"]))
    return estimate_lmmse_kron(y, cfg, freq_cov(cfg), S, s2)


def measure(fn, cfg, y, s2, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn(cfg, y, s2)
        times.append(time.perf_counter() - t0)
    tracemalloc.start()
    fn(cfg, y, s2)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, float(np.median(times)), peak


def main():
    s2 = 10 ** (-SNR_DB / 10)
    rows = []
    for n in SIZES:
        cfg = dict(CFG, Nr=n, Nt=n)
        _, _, A = generate_pilots(cfg)
        h = stack_h(generate_channel(cfg, seed=SEED_TEST, B=cfg["n_test"]))
        y = observe(h, A, s2, seed=SEED_NOISE)
        del A
        hf, tf, mf = measure(run_full, cfg, y, s2, REPEATS[n])
        hk, tk, mk = measure(run_kron, cfg, y, s2, REPEATS[n])
        N, nP = n * n, len(range(0, cfg["K"], cfg["D"]))
        row = dict(array=f"{n}x{n}", N=N, unknowns=cfg["K"] * N, observations=nP * N,
                   full_time_s=tf, kron_time_s=tk, speedup=tf / tk,
                   full_peak_MB=mf / 1e6, kron_peak_MB=mk / 1e6, memory_ratio=mf / mk,
                   max_rel_diff=float(np.max(np.abs(hf - hk)) / np.max(np.abs(hf))),
                   nmse_full_db=10 * np.log10(nmse(h, hf)), nmse_kron_db=10 * np.log10(nmse(h, hk)),
                   full_system_size=nP * N, full_cov_size=cfg["K"] * N, kron_eig_sizes=[nP, N])
        rows.append(row)
        print(f"{row['array']:>4} | unknowns {row['unknowns']:5d} | full {tf*1e3:9.2f} ms, {mf/1e6:8.1f} MB | "
              f"kron {tk*1e3:7.2f} ms, {mk/1e6:6.2f} MB | speed-up {tf/tk:7.1f}x, memory {mf/mk:6.1f}x | "
              f"max rel diff {row['max_rel_diff']:.1e} | NMSE {row['nmse_full_db']:.2f} / {row['nmse_kron_db']:.2f} dB")

    # ---------- plot ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [r["array"] for r in rows]
    x = np.arange(len(rows))
    for ax, key, ylab, title in ((ax1, "time_s", "runtime per batch of 200 channels (s)", "(a) Runtime"),
                                 (ax2, "peak_MB", "peak memory (MB)", "(b) Peak memory")):
        for m in ("full", "kron"):
            ax.plot(x, [r[f"{m}_{key}"] for r in rows], color=COLORS[m], lw=2, marker=MARKERS[m], ms=8,
                    mec="white", mew=1.5, label=LABELS[m])
        ax.set_yscale("log")
        ax.set_xticks(x, labels)
        ax.set_xlabel("antenna array (Nr × Nt)", color=TEXT)
        ax.set_ylabel(ylab, color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.grid(True, which="both", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(TEXT2)
        ax.tick_params(colors=TEXT2)
    for i, r in enumerate(rows):
        if r["speedup"] < 1.5:
            continue
        ax1.annotate(f"×{r['speedup']:.0f}", (i, r["kron_time_s"]), textcoords="offset points", xytext=(0, -16),
                     ha="center", fontsize=8, color=TEXT)
    ax1.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.012, f"K = 64, L = 4, D = 4, ρ = 0.7, SNR = {SNR_DB:.0f} dB. Both methods give identical "
             "estimates (max relative difference ≤ 1e-10), so accuracy is equal; ×n = speed-up. "
             "Median wall-clock time on one machine.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = ROOT / "results"
    fig.savefig(out / f"{NAME}.png", dpi=160)

    record = dict(experiment=NAME, version="conventions v1.4", numpy_version=np.__version__,
                  machine=dict(platform=platform.platform(), processor=platform.processor(),
                               python=platform.python_version()),
                  config=dict(K=CFG["K"], L=CFG["L"], D=CFG["D"], rho=CFG["rho_t"], snr_db=SNR_DB,
                              n_test=CFG["n_test"]),
                  seeds=dict(test_channels=SEED_TEST, noise=SEED_NOISE), repeats=REPEATS,
                  timing="median wall-clock of repeated runs; includes building the covariance and A",
                  memory="tracemalloc peak of Python/NumPy allocations during one run", results=rows)
    (out / f"{NAME}.json").write_text(json.dumps(record, indent=2))
    print(f"saved results/{NAME}.png and results/{NAME}.json")


if __name__ == "__main__":
    main()
