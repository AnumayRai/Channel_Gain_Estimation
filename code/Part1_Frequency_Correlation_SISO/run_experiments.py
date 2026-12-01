"""run_experiments.py: all of Member 1's experiments on the self-contained toolkit (siso_ofdm.py).

  python run_experiments.py            # everything (about a minute)
  python run_experiments.py exp1 exp2  # a subset: exp1 (NMSE vs SNR + BER), exp1b (learning of R_f, pitfalls), exp2 (pilot spacing), band

Writes results/<experiment>.png and .json (agreed JSON format + extra keys) and results/tables.md (tables used in REPORT.md).
Oracle = true R_f (a benchmark, not a practical receiver). NMSE = ratio of means (conventions v1.1).
"""
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import siso_ofdm as so
from siso_ofdm import CFG, SEED, pilot_idx, nmse

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
K = CFG["K"]
SNRS = CFG["snr_db"]
SEEDS = list(range(CFG["n_seeds"]))
DB = lambda x: 10 * np.log10(x)
TXT, TXT2, GRID = "#191919", "#666666", "#e7e7e7"
ST = {"ls_interp": ("#257de0", "o", "LS + linear interp. (hold at band edge)"),
      "ls_interp_periodic": ("#8a5cf6", "v", "LS + periodic interp. (variant)"),
      "lmmse_freq": ("#f47230", "s", "LMMSE, true R_f (oracle, benchmark)"),
      "lmmse_freq_pdp_ls": ("#00b894", "^", "LMMSE, R_f learned from pilots (practical)"),
      "lmmse_freq_pdp_true": ("#d63384", "D", "LMMSE, tap powers learned from true channels"),
      "lmmse_freq_sample_true": ("#7a7a7a", "P", "LMMSE, sample cov. of true channels"),
      "lmmse_freq_sample_ls_naive": ("#c0392b", "X", "LMMSE, naive: sample cov. of LS+interp."),
      "perfect_csi": ("#222222", "*", "perfect CSI")}
TABLES = []


def axes_style(ax):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2)


def band(ax, x, a, key, ms=7, show_band=True, **kw):
    c, m, lab = ST[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(a, 0), np.nanstd(a, 0)
        if show_band:
            ax.fill_between(x, DB(np.maximum(mu - sd, 1e-12)), DB(mu + sd), color=c, alpha=.16, lw=0)
        ax.plot(x, DB(mu), color=c, marker=m, ms=ms, lw=2, mec="white", mew=1.2, label=lab, **kw)


def jl(a):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, dtype=float).ravel()]


def save(name, cfg, x_name, x, results, **extra):
    src = hashlib.sha256((Path(__file__).parent / "siso_ofdm.py").read_bytes()).hexdigest()[:16]
    rec = dict(experiment=name, version="conventions v1.4", code_version=so.CODE_VERSION, source_sha256_siso_ofdm=src,
               numpy_version=np.__version__, scipy_version=scipy.__version__,
               config={k: (v if not isinstance(v, complex) else [v.real, v.imag]) for k, v in cfg.items()},
               seeds=dict(test_channels=[SEED["test"] + s for s in SEEDS], train_channels=[SEED["train"] + s for s in SEEDS],
                          test_noise=[SEED["noise"] + s for s in SEEDS], train_noise=[SEED["train_noise"] + s for s in SEEDS],
                          ber_data_and_noise=[SEED["data"] + s for s in SEEDS]),
               n_test_per_seed=cfg["n_test"], n_train=extra.pop("n_train", None), training_source=extra.pop("training_source", None),
               nmse_definition="ratio of means: sum ||h_hat-h||^2 / sum ||h||^2 over the test set (v1.1)",
               x_name=x_name, x=[float(v) for v in x], results=results)
    rec.update(extra)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2))


def table(title, header, rows):
    TABLES.append(f"**{title}**\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" +
                  "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n")


def setup(cfg, s, snr):
    p = so.pdp(cfg["L"], cfg["Ts"], cfg["tau"])
    return p, so.freq_cov(K, p), pilot_idx(K, cfg["D"]), 10 ** (-snr / 10)


# ============================================================================================ Experiment 1 (+ BER)
def exp1():
    cfg = dict(CFG)
    p, R, P, _ = setup(cfg, 0, 0)
    Mh, Mp = so.interp_matrix(K, P, "hold"), so.interp_matrix(K, P, "periodic")
    names = ["ls_interp", "ls_interp_periodic", "lmmse_freq", "lmmse_freq_pdp_ls", "lmmse_freq_pdp_true", "lmmse_freq_sample_true"]
    N = {e: np.zeros((len(SEEDS), len(SNRS))) for e in names}
    BER = {e: np.zeros((len(SEEDS), len(SNRS))) for e in ["perfect_csi", "ls_interp", "lmmse_freq", "lmmse_freq_pdp_ls"]}
    for i, s in enumerate(SEEDS):
        H = so.gen_channel(cfg, SEED["test"] + s)
        Htr = so.gen_channel(cfg, SEED["train"] + s, cfg["n_train"])
        R_samp, (R_pdp_true, _) = so.learn_sample_cov(Htr), so.learn_pdp_from_channels(Htr, cfg["L"])
        for j, snr in enumerate(SNRS):
            s2 = 10 ** (-snr / 10)
            hp = so.ls_at_pilots(so.observe(H, cfg, s2, SEED["noise"] + s), cfg)
            hp_tr = so.ls_at_pilots(so.observe(Htr, cfg, s2, SEED["train_noise"] + s), cfg)
            R_pil, _ = so.learn_pdp_from_pilots(hp_tr, K, P, cfg["L"], s2)
            est = {"ls_interp": hp @ Mh.T, "ls_interp_periodic": hp @ Mp.T, "lmmse_freq": so.lmmse(hp, R, P, s2),
                   "lmmse_freq_pdp_ls": so.lmmse(hp, R_pil, P, s2), "lmmse_freq_pdp_true": so.lmmse(hp, R_pdp_true, P, s2),
                   "lmmse_freq_sample_true": so.lmmse(hp, R_samp, P, s2)}
            for e in names:
                N[e][i, j] = nmse(H, est[e])
            for e in BER:
                BER[e][i, j] = so.ber_qpsk(H, H if e == "perfect_csi" else est[e], s2, SEED["data"] + s, cfg["n_sym_ber"])
    ex = {"ls_interp": [], "ls_interp_periodic": [], "lmmse_freq": []}
    for snr in SNRS:
        s2 = 10 ** (-snr / 10)
        for e, W in (("ls_interp", Mh), ("ls_interp_periodic", Mp), ("lmmse_freq", so.lmmse_filter(R, P, s2))):
            ex[e].append(so.nmse_exact(W, K, P, R, s2))
    ex = {k: np.array(v) for k, v in ex.items()}
    # figure: NMSE, gap to the oracle, BER
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.9))
    for a in axs: axes_style(a)
    sz = {"ls_interp": 7, "lmmse_freq": 12, "lmmse_freq_pdp_ls": 8, "lmmse_freq_sample_true": 4}
    for e in sz: band(axs[0], SNRS, N[e], e, ms=sz[e])
    for e in ("ls_interp", "lmmse_freq"): axs[0].plot(SNRS, DB(ex[e]), color=TXT2, lw=1, ls="--", zorder=1)
    axs[0].plot([], [], color=TXT2, lw=1, ls="--", label="exact formula")
    axs[0].set_title("(a) NMSE vs SNR: L = 4, D = 4 (16 pilots), B = 200", loc="left", fontsize=10, color=TXT)
    axs[0].set_ylabel("NMSE (dB)", color=TXT); axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    for e in ("lmmse_freq_pdp_ls", "lmmse_freq_pdp_true", "lmmse_freq_sample_true"):
        g = DB(N[e] / N["lmmse_freq"]); c, m, lab = ST[e]
        axs[1].fill_between(SNRS, g.mean(0) - g.std(0), g.mean(0) + g.std(0), color=c, alpha=.16, lw=0)
        axs[1].plot(SNRS, g.mean(0), color=c, marker=m, ms=6, lw=1.8, mec="white", label=lab)
    axs[1].axhline(0, color=TXT2, lw=.8); axs[1].set_ylabel("NMSE minus oracle NMSE (dB)", color=TXT)
    axs[1].set_title("(b) gap to the oracle", loc="left", fontsize=10, color=TXT); axs[1].legend(frameon=False, fontsize=7)
    for e in BER:
        c, m, lab = ST[e]
        axs[2].semilogy(SNRS, BER[e].mean(0), color=c, marker=m, ms=6, lw=1.8, mec="white", label=lab)
    axs[2].semilogy(SNRS, so.ber_rayleigh_theory(10 ** (np.array(SNRS) / 10)), color=TXT2, ls="--", lw=1, label="theory, perfect CSI")
    axs[2].set_ylabel("BER (QPSK, zero-forcing)", color=TXT); axs[2].set_ylim(1e-5, 0.6)
    axs[2].set_title("(c) BER after equalisation (secondary check)", loc="left", fontsize=10, color=TXT)
    axs[2].legend(frameon=False, fontsize=7.5, loc="lower left")
    for a in axs: a.set_xlabel("SNR (dB)", color=TXT); a.set_xticks(SNRS)
    fig.text(.01, .01, "10 seeds x 200 test channels; band = +-1 std over seeds; NMSE = sum||e||^2/sum||h||^2 (v1.1). Oracle = true R_f (benchmark).",
             fontsize=7, color=TXT2)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(OUT / "exp1_nmse_vs_snr.png", dpi=150); plt.close(fig)
    # tables
    rows = []
    for j, snr in enumerate(SNRS):
        rows.append([str(snr), f"{DB(N['ls_interp'][:, j].mean()):.2f} ({DB(ex['ls_interp'][j]):.2f})",
                     f"{DB(N['lmmse_freq'][:, j].mean()):.2f} ({DB(ex['lmmse_freq'][j]):.2f})",
                     f"{DB(N['lmmse_freq_pdp_ls'][:, j].mean()):.2f}", f"{DB(N['ls_interp_periodic'][:, j].mean()):.2f}"])
    table("Experiment 1: NMSE in dB, simulated mean (exact in brackets)", ["SNR (dB)", "LS + interp.", "Oracle LMMSE", "LMMSE, R_f learned from pilots", "LS, periodic variant"], rows)
    rows = [[str(snr)] + [f"{BER[e][:, j].mean():.2e}" for e in BER] + [f"{so.ber_rayleigh_theory(10**(snr/10)):.2e}"] for j, snr in enumerate(SNRS)]
    table("BER (QPSK, zero-forcing equalisation, mean over seeds)", ["SNR (dB)", "perfect CSI", "LS + interp.", "oracle LMMSE", "learned LMMSE", "theory (perfect CSI)"], rows)
    dev = {e: float(np.max(np.abs(N[e].mean(0) / ex[e] - 1))) for e in ex}
    res = {e: dict(nmse_mean=N[e].mean(0).tolist(), nmse_std=N[e].std(0).tolist(), nmse_db_mean=DB(N[e].mean(0)).tolist(),
                   **({"nmse_exact": ex[e].tolist()} if e in ex else {}),
                   training_source={"lmmse_freq_pdp_ls": "ls_estimates", "lmmse_freq_pdp_true": "true_channels", "lmmse_freq_sample_true": "true_channels"}.get(e)) for e in names}
    res.update({f"ber/{e}": dict(ber_mean=BER[e].mean(0).tolist(), ber_std=BER[e].std(0).tolist()) for e in BER})
    save("exp1_nmse_vs_snr", cfg, "snr_db", SNRS, res, n_train=cfg["n_train"], training_source="see per-estimator training_source",
         max_rel_dev_sim_vs_exact=dev, notes="lmmse_freq is the oracle benchmark. SISO.")
    print("exp1: max |sim/exact-1| =", {k: f"{v:.2%}" for k, v in dev.items()},
          " | learned(pilots)-oracle (dB):", np.round(DB(N["lmmse_freq_pdp_ls"].mean(0) / N["lmmse_freq"].mean(0)), 3))
    return N, ex


# ============================================================================================ Experiment 1b
def exp1b():
    cfg = dict(CFG)
    p, R, P, _ = setup(cfg, 0, 0)
    sizes = cfg["train_sizes"]
    en = ["lmmse_freq_sample_ls_naive", "lmmse_freq_pdp_ls", "lmmse_freq_pdp_true", "lmmse_freq_sample_true"]

    def covs(Htr, s2, s):
        hp_tr = so.ls_at_pilots(so.observe(Htr, cfg, s2, SEED["train_noise"] + s), cfg)
        return {"lmmse_freq_sample_ls_naive": so.learn_naive(hp_tr, K, P), "lmmse_freq_pdp_ls": so.learn_pdp_from_pilots(hp_tr, K, P, cfg["L"], s2)[0],
                "lmmse_freq_pdp_true": so.learn_pdp_from_channels(Htr, cfg["L"])[0], "lmmse_freq_sample_true": so.learn_sample_cov(Htr)}
    a = {e: np.zeros((len(SEEDS), len(sizes))) for e in en}; a_or, a_ls = np.zeros(len(SEEDS)), np.zeros(len(SEEDS))
    s2 = 10 ** (-10 / 10)
    for i, s in enumerate(SEEDS):
        H = so.gen_channel(cfg, SEED["test"] + s); hp = so.ls_at_pilots(so.observe(H, cfg, s2, SEED["noise"] + s), cfg)
        a_or[i], a_ls[i] = nmse(H, so.lmmse(hp, R, P, s2)), nmse(H, so.ls_interp(hp, K, P))
        for j, B in enumerate(sizes):
            for e, Rh in covs(so.gen_channel(cfg, SEED["train"] + s, B), s2, s).items():
                a[e][i, j] = nmse(H, so.lmmse(hp, Rh, P, s2))
    b = {e: np.zeros((len(SEEDS), len(SNRS))) for e in en}; cerr = {e: np.zeros((len(SEEDS), len(SNRS))) for e in en}
    c = {k: np.zeros((len(SEEDS), len(SNRS))) for k in ("lmmse_rom", "lmmse_mor", "ls_rom", "ls_mor")}
    for i, s in enumerate(SEEDS):
        H = so.gen_channel(cfg, SEED["test"] + s); Htr = so.gen_channel(cfg, SEED["train"] + s, 200)
        for j, snr in enumerate(SNRS):
            s2 = 10 ** (-snr / 10)
            hp = so.ls_at_pilots(so.observe(H, cfg, s2, SEED["noise"] + s), cfg)
            for e, Rh in covs(Htr, s2, s).items():
                b[e][i, j] = nmse(H, so.lmmse(hp, Rh, P, s2)); cerr[e][i, j] = np.linalg.norm(Rh - R) / np.linalg.norm(R)
            hm, hl = so.lmmse(hp, R, P, s2), so.ls_interp(hp, K, P)
            c["lmmse_rom"][i, j], c["lmmse_mor"][i, j] = nmse(H, hm), so.nmse_mean_of_ratios(H, hm)
            c["ls_rom"][i, j], c["ls_mor"][i, j] = nmse(H, hl), so.nmse_mean_of_ratios(H, hl)
    ex_or = np.array([so.nmse_exact(so.lmmse_filter(R, P, 10 ** (-x / 10)), K, P, R, 10 ** (-x / 10)) for x in SNRS])
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.9))
    for ax in axs: axes_style(ax)
    for e in en: band(axs[0], np.arange(len(sizes)), a[e], e, ms=6)
    axs[0].axhline(DB(a_or.mean()), color=ST["lmmse_freq"][0], ls="--", lw=1.4, label="oracle R_f"); axs[0].axhline(DB(a_ls.mean()), color=ST["ls_interp"][0], ls="--", lw=1.4, label="LS + interp.")
    axs[0].set_xticks(range(len(sizes))); axs[0].set_xticklabels(sizes); axs[0].set_xlabel("training size B (channels)", color=TXT)
    axs[0].set_title("(a) learning curve, SNR = 10 dB", loc="left", fontsize=10, color=TXT); axs[0].legend(frameon=False, fontsize=7)
    for e in en: band(axs[1], SNRS, b[e], e, ms=6, show_band=False)
    axs[1].plot(SNRS, DB(ex_or), color=TXT2, ls="--", lw=1, label="oracle (exact)"); axs[1].set_xlabel("SNR (dB)", color=TXT)
    axs[1].set_title("(b) B = 200: the naive learner has an error floor", loc="left", fontsize=10, color=TXT); axs[1].legend(frameon=False, fontsize=7, loc="lower left")
    axs[2].plot(SNRS, DB(ex_or), color=TXT2, ls="--", lw=1.2, label="theory (oracle LMMSE)")
    for k, col, mk, lab in (("lmmse_rom", "#00b894", "^", "oracle LMMSE, ratio of means (agreed)"), ("lmmse_mor", "#c0392b", "X", "oracle LMMSE, mean of ratios (v1.0)"),
                            ("ls_rom", "#257de0", "o", "LS + interp., ratio of means"), ("ls_mor", "#8a5cf6", "v", "LS + interp., mean of ratios")):
        axs[2].plot(SNRS, DB(c[k].mean(0)), color=col, marker=mk, ms=6, lw=1.6, mec="white", label=lab)
    axs[2].set_xlabel("SNR (dB)", color=TXT); axs[2].set_title("(c) the two NMSE definitions (SISO)", loc="left", fontsize=10, color=TXT); axs[2].legend(frameon=False, fontsize=7, loc="lower left")
    for ax in axs: ax.set_ylabel("NMSE (dB)", color=TXT)
    fig.text(.01, .01, "SISO, L = 4, D = 4; 10 seeds x 200 test channels. ls_estimates = learned from noisy pilots only; true_channels = learned from noise-free channels.", fontsize=7, color=TXT2)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(OUT / "exp1b_learning_and_pitfalls.png", dpi=150); plt.close(fig)
    lab = {"lmmse_freq_sample_ls_naive": "naive", "lmmse_freq_pdp_ls": "pilots, corrected", "lmmse_freq_pdp_true": "tap powers, true ch.", "lmmse_freq_sample_true": "sample cov., true ch."}
    table("Experiment 1b: NMSE (dB) vs training size B at 10 dB SNR (oracle %.2f dB, LS + interp. %.2f dB)" % (DB(a_or.mean()), DB(a_ls.mean())),
          ["B"] + [lab[e] for e in en], [[str(B)] + [f"{DB(a[e][:, j].mean()):.2f}" for e in en] for j, B in enumerate(sizes)])
    table("Experiment 1b: B = 200, relative covariance error ||R_hat - R_f|| / ||R_f|| and NMSE (dB)", ["SNR (dB)"] + [f"{lab[e]} (err / NMSE)" for e in en],
          [[str(snr)] + [f"{cerr[e][:, j].mean():.3f} / {DB(b[e][:, j].mean()):.2f}" for e in en] for j, snr in enumerate(SNRS)])
    ex_pct = lambda k: [f"{100 * (c[k + '_mor'].mean(0)[j] / c[k + '_rom'].mean(0)[j] - 1):+.0f} %" for j in range(len(SNRS))]
    table("NMSE definitions: mean of ratios above ratio of means", ["SNR (dB)"] + [str(x) for x in SNRS], [["oracle LMMSE"] + ex_pct("lmmse"), ["LS + interp."] + ex_pct("ls")])
    res = {e: dict(nmse_mean_vs_B=a[e].mean(0).tolist(), nmse_std_vs_B=a[e].std(0).tolist(), nmse_mean_vs_snr=b[e].mean(0).tolist(), rel_cov_error_vs_snr=cerr[e].mean(0).tolist(),
                   training_source="ls_estimates" if e in ("lmmse_freq_sample_ls_naive", "lmmse_freq_pdp_ls") else "true_channels") for e in en}
    res["lmmse_freq"] = dict(nmse_mean_at_10dB=float(a_or.mean()), nmse_exact_vs_snr=ex_or.tolist()); res["ls_interp"] = dict(nmse_mean_at_10dB=float(a_ls.mean()))
    save("exp1b_learning_and_pitfalls", cfg, "train_size_B (panel a); snr_db grid in snr_grid", sizes, res, n_train=sizes, snr_grid=SNRS, snr_db_panel_a=10,
         nmse_definitions={k: dict(mean=v.mean(0).tolist(), std=v.std(0).tolist()) for k, v in c.items()}, training_source="see per-estimator training_source")
    print("exp1b: naive vs corrected at B=200,10 dB:", f"{DB(b['lmmse_freq_sample_ls_naive'][:, 2].mean()):.2f} vs {DB(b['lmmse_freq_pdp_ls'][:, 2].mean()):.2f} dB; cov err {cerr['lmmse_freq_sample_ls_naive'][:, 2].mean():.3f} vs {cerr['lmmse_freq_pdp_ls'][:, 2].mean():.3f}")


# ============================================================================================ Experiment 2
D_LIST, L_LIST, SNR2 = [2, 4, 6, 8, 12, 16], [4, 8], [10, 20]
TARGET_DB, TARGET_SNR = -20.0, 20


def nm(a):
    n = np.isfinite(a).sum(0); return np.where(n > 0, np.nansum(a, 0) / np.maximum(n, 1), np.nan)


def ns(a):
    n = np.isfinite(a).sum(0); m = nm(a); return np.where(n > 0, np.sqrt(np.nansum((a - m) ** 2, 0) / np.maximum(n, 1)), np.nan)


def exp2():
    base = dict(CFG)
    en = ["ls_interp", "ls_interp_periodic", "lmmse_freq", "lmmse_freq_pdp_ls"]
    out = {}
    for L in L_LIST:
        for snr in SNR2:
            s2 = 10 ** (-snr / 10); sim = {e: np.full((len(SEEDS), len(D_LIST)), np.nan) for e in en}
            ex = {e: np.full(len(D_LIST), np.nan) for e in en[:3]}; cf = np.full(len(D_LIST), np.nan); info = []
            for jd, D in enumerate(D_LIST):
                cfg = dict(base, L=L, D=D); p = so.pdp(L); R = so.freq_cov(K, p); P = pilot_idx(K, D); ident = so.identifiable(K, D, L)
                info.append(dict(D=D, n_pilots=len(P), last_pilot=int(P[-1]), overhead=len(P) / K, identifiable=bool(ident), divides_K=K % D == 0))
                Mh, Mp = so.interp_matrix(K, P, "hold"), so.interp_matrix(K, P, "periodic")
                ex["ls_interp"][jd], ex["ls_interp_periodic"][jd] = so.nmse_exact(Mh, K, P, R, s2), so.nmse_exact(Mp, K, P, R, s2)
                ex["lmmse_freq"][jd] = so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)
                if K % D == 0 and ident: cf[jd] = so.nmse_closed_form(p, len(P), 1 / s2)
                for i, s in enumerate(SEEDS):
                    H = so.gen_channel(cfg, SEED["test"] + s); hp = so.ls_at_pilots(so.observe(H, cfg, s2, SEED["noise"] + s), cfg)
                    sim["ls_interp"][i, jd], sim["ls_interp_periodic"][i, jd] = nmse(H, hp @ Mh.T), nmse(H, hp @ Mp.T)
                    sim["lmmse_freq"][i, jd] = nmse(H, so.lmmse(hp, R, P, s2))
                    if ident:
                        Htr = so.gen_channel(cfg, SEED["train"] + s, cfg["n_train"]); hpt = so.ls_at_pilots(so.observe(Htr, cfg, s2, SEED["train_noise"] + s), cfg)
                        sim["lmmse_freq_pdp_ls"][i, jd] = nmse(H, so.lmmse(hp, so.learn_pdp_from_pilots(hpt, K, P, L, s2)[0], P, s2))
            out[(L, snr)] = dict(sim=sim, exact=ex, closed=cf, info=info)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True); x = np.arange(len(D_LIST))
    for r, snr in enumerate(SNR2):
        for ci, L in enumerate(L_LIST):
            ax = axs[r, ci]; axes_style(ax); o = out[(L, snr)]
            for e in en: band(ax, x, o["sim"][e], e, ms=6, show_band=(e != "ls_interp_periodic"))
            ax.plot(x, DB(o["exact"]["lmmse_freq"]), color=TXT2, lw=1, ls="--", zorder=1, label="exact formulas"); ax.plot(x, DB(o["exact"]["ls_interp"]), color=TXT2, lw=1, ls="--", zorder=1)
            ax.plot(x, DB(o["closed"]), color="black", lw=0, marker="+", ms=11, label="closed form, D | K")
            for jd, inf in enumerate(o["info"]):
                if not inf["identifiable"]: ax.axvspan(jd - .5, jd + .5, color="#f2d7d5", alpha=.6, lw=0)
            if snr == TARGET_SNR:
                ax.axhline(TARGET_DB, color="#c0392b", lw=1, ls=":"); ax.text(len(D_LIST) - .6, TARGET_DB + .4, "target", color="#c0392b", fontsize=8, ha="right")
            ax.set_xticks(x); ax.set_xticklabels([f"{i['n_pilots']}\n(D={i['D']}{'*' if not i['divides_K'] else ''})" for i in o["info"]], fontsize=8)
            ax.set_ylabel("NMSE (dB)", color=TXT); ax.set_title(f"L = {L}, SNR = {snr} dB", loc="left", fontsize=10, color=TXT)
    for ax in axs[1]: ax.set_xlabel("number of pilots |P| (spacing D;  * = D does not divide K)", color=TXT)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, .025))
    fig.text(.01, .005, "SISO, K = 64. Pink = |P| < L, taps not identifiable (no learned curve). 10 seeds x 200 test channels; band = +-1 std. Oracle = true R_f (benchmark).", fontsize=7, color=TXT2)
    fig.tight_layout(rect=(0, .075, 1, 1)); fig.savefig(OUT / "exp2_pilot_spacing.png", dpi=150); plt.close(fig)
    lf = {}
    for L in L_LIST:
        for e in en:
            m = nm(out[(L, TARGET_SNR)]["sim"][e]); ok = [D for D, v in zip(D_LIST, m) if np.isfinite(v) and DB(v) <= TARGET_DB]; lf[f"L={L}/{e}"] = max(ok) if ok else None
    f = lambda v: f"{DB(v):.2f}" if np.isfinite(v) else "n/a"
    for L in L_LIST:
        for snr in SNR2:
            o = out[(L, snr)]
            table(f"Experiment 2: L = {L}, SNR = {snr} dB, NMSE in dB (simulated mean; closed form where D divides K)", ["D", "pilots (overhead)", "LS + interp.", "LS periodic", "oracle LMMSE", "learned (pilots)", "closed form"],
                  [[str(D), f"{o['info'][jd]['n_pilots']} ({100 * o['info'][jd]['overhead']:.1f} %)" + ("" if o["info"][jd]["identifiable"] else ", < L")] + [f(nm(o["sim"][e])[jd]) for e in en] + [f(o["closed"][jd])] for jd, D in enumerate(D_LIST)])
    table("Largest feasible D for the pre-declared target (NMSE <= -20 dB at 20 dB SNR)", ["case"] + en, [[f"L = {L}"] + [str(lf[f"L={L}/{e}"]) for e in en] for L in L_LIST])
    res = {}
    for (L, snr), o in out.items():
        for e in en: res[f"L{L}_snr{snr}/{e}"] = dict(nmse_mean=jl(nm(o["sim"][e])), nmse_std=jl(ns(o["sim"][e])), **({"nmse_exact": jl(o["exact"][e])} if e in o["exact"] else {}), **({"training_source": "ls_estimates"} if e == "lmmse_freq_pdp_ls" else {}))
        res[f"L{L}_snr{snr}/closed_form"] = jl(o["closed"]); res[f"L{L}_snr{snr}/pilot_info"] = o["info"]
    save("exp2_pilot_spacing", base, "comb_spacing_D", D_LIST, res, n_train=base["n_train"], training_source="ls_estimates (lmmse_freq_pdp_ls only)", taps_L=L_LIST, snr_db=SNR2,
         target=dict(nmse_db=TARGET_DB, snr_db=TARGET_SNR, declared="before running the sweep"), largest_feasible_D=lf, notes="Pink region = |P| < L, not identifiable.")
    print("exp2: largest feasible D:", lf)


# ============================================================================================ band-edge analysis
USED = np.r_[38:64, 0:27]


def band_exp():
    cfg = dict(CFG); k = np.arange(K); SNR = 20; s2 = 10 ** (-SNR / 10); res, summ = {}, {}
    p = so.pdp(4); R = so.freq_cov(K, p)
    fig, axs = plt.subplots(2, 2, figsize=(13, 9)); axs = axs.ravel()
    for a in axs: axes_style(a)
    for ax, D, ttl in ((axs[0], 4, "(a) D = 4 (16 pilots), all 64 subcarriers used"), (axs[1], 16, "(b) D = 16 (4 pilots)")):
        P = pilot_idx(K, D); W = {"ls_interp": so.interp_matrix(K, P, "hold"), "ls_interp_periodic": so.interp_matrix(K, P, "periodic"), "lmmse_freq": so.lmmse_filter(R, P, s2)}
        for e, M in W.items():
            exv = so.nmse_per_subcarrier_exact(M, K, P, R, s2); ax.plot(k, DB(exv), color=ST[e][0], lw=1.8, label=ST[e][2]); res[f"D{D}/{e}/exact"] = exv.tolist()
        last = P[-1]; ax.axvline(last, color=TXT2, lw=.8, ls="--"); ax.text(last - .8, .45, "last pilot", fontsize=8, color=TXT2, rotation=90, va="center", ha="right", transform=ax.get_xaxis_transform())
        if D == 4:
            c4 = dict(cfg, D=4); num = {"ls_interp": np.zeros(K), "lmmse_freq": np.zeros(K)}; den = np.zeros(K)
            for s in SEEDS:
                H = so.gen_channel(c4, SEED["test"] + s); hp = so.ls_at_pilots(so.observe(H, c4, s2, SEED["noise"] + s), c4)
                for e, hh in (("ls_interp", hp @ W["ls_interp"].T), ("lmmse_freq", hp @ W["lmmse_freq"].T)): num[e] += np.sum(np.abs(hh - H) ** 2, 0)
                den += np.sum(np.abs(H) ** 2, 0)
            for e in num:
                ax.plot(k, DB(num[e] / den), color=ST[e][0], lw=0, marker=ST[e][1], ms=3.5, alpha=.7); res[f"D{D}/{e}/sim"] = (num[e] / den).tolist()
            ax.plot([], [], color=TXT2, lw=0, marker="o", ms=3.5, label="simulation (markers)"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        e_ls = so.nmse_per_subcarrier_exact(W["ls_interp"], K, P, R, s2); between = np.array([i for i in range(1, last) if i % D])
        summ[f"D{D}"] = dict(ls_between_pilots_db=float(DB(e_ls[between].mean())), ls_beyond_last_pilot_db=float(DB(e_ls[last + 1:].mean())), ls_k63_db=float(DB(e_ls[-1])), n_beyond=int(K - 1 - last),
                             lmmse_db=float(DB(so.nmse_per_subcarrier_exact(W["lmmse_freq"], K, P, R, s2).mean())))
        ax.set_xlabel("subcarrier k", color=TXT); ax.set_ylabel(f"NMSE per subcarrier (dB), SNR = {SNR} dB", color=TXT); ax.set_title(ttl, loc="left", fontsize=10, color=TXT)
    ax = axs[2]
    for D, col in ((4, "#7a7a7a"), (6, "#f47230"), (12, "#d63384")):
        P = pilot_idx(K, D); e = so.nmse_per_subcarrier_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)
        ax.plot(k, DB(e), color=col, lw=1.8, label=f"D = {D}  (spread {DB(e.max()) - DB(e.min()):.2f} dB)"); summ[f"lmmse_spread_db_D{D}"] = float(DB(e.max()) - DB(e.min())); res[f"D{D}/lmmse_nonuniform/exact"] = e.tolist()
    ax.set_xlabel("subcarrier k", color=TXT); ax.set_ylabel("oracle LMMSE NMSE per subcarrier (dB)", color=TXT); ax.set_title("(c) non-uniform combs (D does not divide 64)", loc="left", fontsize=10, color=TXT); ax.legend(frameon=False, fontsize=8)
    ax = axs[3]; RU = R[np.ix_(USED, USED)]; ppos = np.array([i for i, kk in enumerate(USED) if kk % 4 == 0]); A = np.eye(len(USED))[ppos]
    M = np.column_stack([np.interp(np.arange(len(USED)), ppos, e) for e in np.eye(len(ppos))])
    Wl = np.linalg.solve(A @ RU @ A.T + s2 * np.eye(len(ppos)), A @ RU).conj().T
    e_ls = so.nmse_per_subcarrier_exact(M, len(USED), ppos, RU, s2); e_ml = so.nmse_per_subcarrier_exact(Wl, len(USED), ppos, RU, s2)
    ax.plot(e_ls.size and np.arange(len(USED)), DB(e_ls), color=ST["ls_interp"][0], lw=1.8, label="LS + hold (used band)"); ax.plot(np.arange(len(USED)), DB(e_ml), color=ST["lmmse_freq"][0], lw=1.8, label="LMMSE, true R_f (used band)")
    ax.set_xticks([0, 13, 26, 39, 52]); ax.set_xticklabels(["k=38", "k=51", "k=0 (DC)", "k=13", "k=26"], fontsize=8); ax.set_xlabel("used subcarrier (circular order)", color=TXT); ax.set_ylabel("NMSE per subcarrier (dB)", color=TXT)
    ax.set_title("(d) VARIANT: 53 used subcarriers (guard bands), D = 4", loc="left", fontsize=10, color=TXT); ax.legend(frameon=False, fontsize=8)
    summ["guard_band_variant"] = dict(lmmse_center_db=float(DB(e_ml[20:33].mean())), lmmse_worst_edge_db=float(DB(e_ml.max())), ls_worst_edge_db=float(DB(e_ls.max())), used=len(USED), pilots=USED[ppos].tolist())
    res["variant_guard_band/ls_interp/exact"], res["variant_guard_band/lmmse_freq/exact"] = e_ls.tolist(), e_ml.tolist()
    fig.text(.01, .01, "SISO, L = 4. Lines = exact formulas; markers in (a) = simulation (10 seeds x 200 channels). Oracle = true R_f (benchmark). Panel (d) is a labelled variant, not the agreed main model.", fontsize=7, color=TXT2)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(OUT / "band_edge.png", dpi=150); plt.close(fig)
    table("Band edge at 20 dB SNR, L = 4 (NMSE in dB, exact)", ["D", "LS between pilots", "LS beyond last pilot (mean)", "LS at k = 63", "LMMSE (every k)"],
          [[f"{D} (last pilot {pilot_idx(K, D)[-1]}, {summ[f'D{D}']['n_beyond']} beyond)", f"{summ[f'D{D}']['ls_between_pilots_db']:.2f}", f"{summ[f'D{D}']['ls_beyond_last_pilot_db']:.2f}", f"{summ[f'D{D}']['ls_k63_db']:.2f}", f"{summ[f'D{D}']['lmmse_db']:.2f}"] for D in (4, 16)])
    save("band_edge", cfg, "subcarrier_k", k, res, snr_db=SNR, summary=summ, notes="Per-subcarrier NMSE: exact formulas (and simulation for D = 4). The guard-band panel is a variant, not the agreed model.")
    print("band:", {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in summ.items() if "spread" in kk}, summ["guard_band_variant"]["lmmse_worst_edge_db"])


if __name__ == "__main__":
    todo = sys.argv[1:] or ["exp1", "exp1b", "exp2", "band"]
    for t in todo: {"exp1": exp1, "exp1b": exp1b, "exp2": exp2, "band": band_exp}[t]()
    (OUT / "tables.md").write_text("\n".join(TABLES)); print("saved results/ (png, json, tables.md)")
