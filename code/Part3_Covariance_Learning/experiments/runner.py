"""Common experiment framework (Member 3): data splits, estimators, metrics, result files, plot style.

Splits (conventions PDF Sec. 6): training channels seed 1000+s, training noise 3000+s; test channels seed s,
test noise 2000+s. Test data are never used for learning. No validation set is needed: the learners have no
tuned settings.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "Part2_Spatial_Correlation_MIMO" / "main_work"))   # the one shared core (Member 2)
sys.path.insert(0, str(ROOT))                                      # learning.py
from config import CFG, SEED_TEST, SEED_TRAIN, SEED_NOISE, SEED_TRAIN_NOISE      # noqa: E402,F401
from channel import exp_corr, freq_cov, joint_cov, generate_channel, stack_h     # noqa: E402
from pilots import generate_pilots, observe                                     # noqa: E402
from estimators import estimate_lmmse, estimate_ls_interp                        # noqa: E402
from learning import factors, learn_structured, learn_sample_cov, rel_error               # noqa: E402,F401
from metrics import nmse                                                         # noqa: E402,F401

OUT = ROOT / "results"
SEEDS = list(range(CFG["n_seeds"]))

# label, colour, marker, line style: the same in every plot
STYLE = {
    "ls_interp": ("LS + linear interp.", "#257de0", "o", "-"),
    "lmmse_freq": ("LMMSE, frequency only (true R_f)", "#f47230", "s", "-"),
    "lmmse_joint_oracle": ("LMMSE, joint oracle (benchmark)", "#00b894", "^", "-"),
    "lmmse_joint_plugin": ("Structured, learned from pilots", "#8a5cf6", "D", "-"),
    "lmmse_joint_plugin_true": ("Structured, learned from true channels", "#8a5cf6", "d", ":"),
    "lmmse_sample_ls": ("Sample covariance, from pilots", "#d63384", "v", "-"),
    "lmmse_sample_true": ("Sample covariance, from true channels", "#d63384", "P", ":"),
    "lmmse_fixed": ("Fixed (not relearned)", "#7a7a7a", "X", "--"),
}


def sigma2_of(snr_db):
    return 10 ** (-snr_db / 10)


def db(x):
    return 10 * np.log10(x)


def true_cov(cfg):
    return joint_cov(freq_cov(cfg), exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))


def test_set(cfg, s, s2):
    """(h, y, A) of the test set of seed s."""
    _, _, A = generate_pilots(cfg)
    h = stack_h(generate_channel(cfg, seed=SEED_TEST + s, B=cfg["n_test"]))
    return h, observe(h, A, s2, seed=SEED_NOISE + s), A


def train_set(cfg, s, s2, B):
    """(H, y) of B training blocks of seed s. Blocks are drawn from separate training seed families."""
    _, _, A = generate_pilots(cfg)
    H = generate_channel(cfg, seed=SEED_TRAIN + s, B=B)
    return H, observe(stack_h(H), A, s2, seed=SEED_TRAIN_NOISE + s)


def learn_all(cfg, H, y, s2, L=None):
    """The four learned covariances from one training set, with the learning wall-clock time of each."""
    jobs = {
        "lmmse_joint_plugin": lambda: learn_structured(cfg, sigma2=s2, y=y, L=L),
        "lmmse_joint_plugin_true": lambda: learn_structured(cfg, H=H, L=L),
        "lmmse_sample_ls": lambda: learn_sample_cov(cfg, sigma2=s2, y=y, L=L),
        "lmmse_sample_true": lambda: learn_sample_cov(cfg, H=H),
    }
    out = {}
    for name, job in jobs.items():
        t0 = time.perf_counter()
        out[name] = job()
        out[name]["learn_seconds"] = time.perf_counter() - t0
    return out


def summary(per_seed):
    """per_seed: array (n_seeds, ...) of linear NMSE -> dict in the agreed JSON form."""
    a = np.asarray(per_seed)
    return dict(nmse_mean=a.mean(0).tolist(), nmse_std=a.std(0).tolist(), nmse_db_mean=db(a.mean(0)).tolist(),
                nmse_per_seed=a.tolist())


def _label_sources(node):
    """Conventions Sec. 6: every learned covariance states its training source."""
    for key, value in node.items():
        if not isinstance(value, dict):
            continue
        if "nmse_mean" in value and key.startswith(("lmmse_joint_plugin", "lmmse_sample")):
            value["training_source"] = "true_channels" if key.endswith("_true") else "ls_estimates"
        else:
            _label_sources(value)


def save_json(name, cfg, x_name, x, results, **extra):
    OUT.mkdir(exist_ok=True)
    record = dict(
        experiment=name, version="conventions v1.4", numpy_version=np.__version__,
        python_version=platform.python_version(), machine=platform.processor(),
        config={k: ([v.real, v.imag] if isinstance(v, complex) else v) for k, v in cfg.items()},
        seeds=SEEDS, seed_offsets=dict(test=SEED_TEST, train=SEED_TRAIN, noise=SEED_NOISE,
                                       train_noise=SEED_TRAIN_NOISE),
        n_test_per_seed=cfg["n_test"],
        nmse_definition="ratio of means: sum ||h_hat-h||^2 / sum ||h||^2 over the test set (v1.1)",
        x_name=x_name, x=list(x), results=results,
    )
    record.update(extra)
    _label_sources(record["results"])
    (OUT / f"{name}.json").write_text(json.dumps(record, indent=2))


def style_axes(ax, xlabel, ylabel, title):
    ax.grid(True, color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")


def line(ax, x, per_seed, key, label=None):
    """Mean over seeds in dB with a +-1 std band."""
    a = np.asarray(per_seed)
    m, s = a.mean(0), a.std(0)
    lab, colour, marker, ls = STYLE[key]
    ax.plot(x, db(m), color=colour, marker=marker, ls=ls, lw=1.8, ms=6, label=label or lab)
    ax.fill_between(x, db(np.clip(m - s, 1e-12, None)), db(m + s), color=colour, alpha=0.10, lw=0)


def finish(fig, axes, name, note, ncol=3):
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8.5)
    fig.text(0.01, 0.995, note, fontsize=8, color="#666666", va="top")
    fig.tight_layout(rect=(0, 0.12 if fig.get_figheight() < 6 else 0.08, 1, 0.97))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)
