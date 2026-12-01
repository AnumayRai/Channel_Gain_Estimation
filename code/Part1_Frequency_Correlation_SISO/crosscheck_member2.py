"""Optional cross-check against Member 2's shared code (this package does not need it to run).

  python crosscheck_member2.py [path to code/Part2_Spatial_Correlation_MIMO/main_work; this is the default]

Feeds the SAME channel and noise realizations through both implementations (SISO = Nt = Nr = 1) and compares
R_f, the LS + interpolation matrix, the LMMSE filter, the LS and LMMSE estimates and the exact NMSE formulas."""
import sys
import numpy as np
import siso_ofdm as so

from pathlib import Path
path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "Part2_Spatial_Correlation_MIMO" / "main_work")
sys.path.insert(0, path)
from config import CFG as C2                                   # noqa: E402  (Member 2's modules)
from channel import freq_cov as fc2                            # noqa: E402
from pilots import generate_pilots                             # noqa: E402
from estimators import estimate_ls_interp, estimate_lmmse, ls_interp_matrix   # noqa: E402
from metrics import theoretical_nmse, nmse as nmse2            # noqa: E402

K = so.CFG["K"]
rows = []
for D in (4, 8):
    cfg2 = dict(C2, Nt=1, Nr=1, D=D)
    p = so.pdp(4); R = so.freq_cov(K, p); P = so.pilot_idx(K, D)
    _, _, A2 = generate_pilots(cfg2)
    H = so.gen_channel(dict(so.CFG, D=D), 0, 50); s2 = 0.05
    hp = so.ls_at_pilots(so.observe(H, dict(so.CFG, D=D), s2, 2000), so.CFG | dict(D=D))
    rows += [
        ("R_f", np.max(np.abs(R - fc2(cfg2)))),
        ("A (pilot selection)", np.max(np.abs(np.eye(K)[P] - A2))),
        ("LS interp matrix", np.max(np.abs(so.interp_matrix(K, P, "hold") - ls_interp_matrix(cfg2)))),
        ("LS interp estimate", np.max(np.abs(so.ls_interp(hp, K, P) - estimate_ls_interp(hp, cfg2)))),
        ("LMMSE estimate", np.max(np.abs(so.lmmse(hp, R, P, s2) - estimate_lmmse(hp, A2, R, s2)))),
        ("exact oracle NMSE", abs(so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2) - theoretical_nmse(R, A2, s2))),
        ("NMSE (ratio of means)", abs(so.nmse(H, so.ls_interp(hp, K, P)) - nmse2(H, estimate_ls_interp(hp, cfg2)))),
    ]
    print(f"D = {D}: max abs difference per quantity")
    for n, v in rows[-7:]:
        print(f"  {n:24s} {v:.2e}")
bad = [n for n, v in rows if v > 1e-8]
print("AGREE" if not bad else f"DIFFERENCES in: {bad}")
