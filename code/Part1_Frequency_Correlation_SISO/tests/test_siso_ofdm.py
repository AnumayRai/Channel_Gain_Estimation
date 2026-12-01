"""Tests for siso_ofdm.py. Run with `pytest -q` or `python test_siso_ofdm.py` (no pytest needed).
Each test says which item of proposal Sec. 8.4 ("Implementation checks") or which claim of REPORT.md it covers."""
import inspect
import numpy as np
import siso_ofdm as so
from siso_ofdm import CFG

K = CFG["K"]


def _cfg(**kw):
    return dict(CFG, **kw)


def _setup(L=4, D=4, B=200, seed=0, snr=10):
    cfg = _cfg(L=L, D=D)
    p = so.pdp(L)
    R = so.freq_cov(K, p)
    P = so.pilot_idx(K, D)
    H = so.gen_channel(cfg, seed, B)
    s2 = 10 ** (-snr / 10)
    hp = so.ls_at_pilots(so.observe(H, cfg, s2, 2000 + seed), cfg)
    return cfg, p, R, P, H, s2, hp


# ---- 8.2 / check 2: taps vs the DFT formula --------------------------------------------------------------------------
def test_cfr_equals_explicit_dft_sum():
    g = so.gen_taps(so.pdp(4), 5, 1)
    H = so.taps_to_cfr(g, K)
    for k in (0, 1, 17, 63):
        explicit = sum(g[:, l] * np.exp(-2j * np.pi * k * l / K) for l in range(4))
        assert np.allclose(H[:, k], explicit, atol=1e-12)


def test_pdp_sums_to_one_and_rms_delay_spread():
    for L, rms in ((4, 39.3), (8, 47.4)):
        p = so.pdp(L)
        assert np.isclose(p.sum(), 1) and abs(so.rms_delay_spread(p) * 1e9 - rms) < 0.05


# ---- check 4: covariance Hermitian, eigenvalues ----------------------------------------------------------------------
def test_freq_cov_hermitian_unit_diagonal_psd_and_eigenvalues():
    p = so.pdp(4)
    R = so.freq_cov(K, p)
    assert np.allclose(R, R.conj().T) and np.allclose(np.diag(R), 1)
    ev = np.sort(np.linalg.eigvalsh(R))[::-1]
    assert np.allclose(ev[:4], np.sort(K * p)[::-1], atol=1e-9) and np.all(np.abs(ev[4:]) < 1e-9)


def test_generated_channels_have_covariance_R_f_and_unit_power():
    H = so.gen_channel(_cfg(), 7, 20000)
    Rs = H.T @ H.conj() / H.shape[0]
    R = so.freq_cov(K, so.pdp(4))
    assert np.linalg.norm(Rs - R) / np.linalg.norm(R) < 0.03
    assert abs(np.mean(np.abs(H) ** 2) - 1) < 0.02                      # E|H|^2 = 1 so SNR = 1/sigma^2


# ---- check 1 and 3: LS against a known channel, values at the pilots, interpolation -----------------------------------
def test_ls_noiseless_equals_true_channel_at_pilots():
    cfg, p, R, P, H, s2, _ = _setup()
    hp = so.ls_at_pilots(so.observe(H, cfg, 0.0, 5), cfg)
    assert np.allclose(hp, H[:, P], atol=1e-12)


def test_ls_known_channel_by_hand():
    cfg = _cfg(K=8, D=2, L=2)
    H = np.array([[1 + 1j, 0, 2, 0, 3j, 0, -1, 0]])                      # known channel, pilots at 0, 2, 4, 6
    Y = H[:, [0, 2, 4, 6]] * cfg["pilot_value"]
    assert np.allclose(so.ls_at_pilots(Y, cfg), H[:, [0, 2, 4, 6]])


def test_interpolation_exact_at_pilots_affine_and_hold_beyond_last():
    P = so.pilot_idx(K, 4)
    k = np.arange(K)
    h = (2 - 1j) + (0.3 + 0.1j) * k                                       # affine in k
    est = so.ls_interp(h[None, P], K, P)[0]
    assert np.allclose(est[P], h[P])
    assert np.allclose(est[: P[-1] + 1], h[: P[-1] + 1])                   # exact for affine channels up to the last pilot
    assert np.allclose(est[P[-1] + 1:], h[P[-1]])                          # held at the band edge (np.interp rule)


def test_interp_matrix_equals_loop_version():
    cfg, p, R, P, H, s2, hp = _setup()
    assert np.allclose(hp @ so.interp_matrix(K, P, "hold").T, so.ls_interp(hp, K, P), atol=1e-12)


# ---- LMMSE: no explicit inverse, correct formula, limits (checks 5, 7, 8) ------------------------------------------------
def test_lmmse_uses_solve_not_inverse():
    src = inspect.getsource(so.lmmse_filter)
    assert "np.linalg.solve" in src and "inv(" not in src


def test_lmmse_equals_textbook_formula():
    cfg, p, R, P, H, s2, hp = _setup()
    A = np.eye(K)[P]
    W_ref = R @ A.T @ np.linalg.inv(A @ R @ A.T + s2 * np.eye(len(P)))      # inverse allowed in a test only
    assert np.allclose(so.lmmse_filter(R, P, s2), W_ref, atol=1e-9)


def test_lmmse_noiseless_full_observation_returns_observation():
    cfg = _cfg(D=1)
    R = so.freq_cov(K, so.pdp(4))
    P = so.pilot_idx(K, 1)
    H = so.gen_channel(cfg, 3, 10)
    assert np.allclose(so.lmmse(H[:, P], R, P, 1e-12), H, atol=1e-6)


def test_low_snr_limit_lmmse_tends_to_prior_mean_ls_blows_up():
    cfg, p, R, P, H, s2, hp = _setup(snr=-30)
    n_l = so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)
    n_ls = so.nmse_exact(so.interp_matrix(K, P, "hold"), K, P, R, s2)
    assert 0.95 < n_l <= 1.0 and n_ls > 100


def test_oracle_uses_covariance_of_the_actual_test_channels():
    # check 5: LMMSE with the true R_f beats LMMSE with a wrong delay profile, on the same data
    cfg, p, R, P, H, s2, hp = _setup(snr=20, B=2000)
    R_wrong = so.freq_cov(K, so.pdp(4, tau=200e-9))
    assert so.nmse(H, so.lmmse(hp, R, P, s2)) < so.nmse(H, so.lmmse(hp, R_wrong, P, s2))


# ---- theory vs simulation (matches REPORT.md sections 3 and 8) -------------------------------------------------------------
def test_simulated_oracle_matches_exact_formula_ratio_of_means_but_not_mean_of_ratios():
    cfg, p, R, P, H, s2, hp = _setup(snr=10, B=20000)
    h_hat = so.lmmse(hp, R, P, s2)
    exact = so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)
    assert abs(so.nmse(H, h_hat) / exact - 1) < 0.05
    assert so.nmse_mean_of_ratios(H, h_hat) / exact > 1.15                  # the old definition is far above the theory


def test_closed_form_equals_matrix_formula_when_D_divides_K():
    for L, Ds in ((4, (2, 4, 8, 16)), (8, (2, 4, 8))):
        p = so.pdp(L)
        R = so.freq_cov(K, p)
        for D in Ds:
            P = so.pilot_idx(K, D)
            for snr in (0, 10, 20, 30):
                s2 = 10 ** (-snr / 10)
                ex = so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)
                assert np.isclose(ex, so.nmse_closed_form(p, len(P), 1 / s2), rtol=1e-8)


def test_closed_form_does_not_hold_for_nonuniform_comb_and_high_snr_limit():
    p = so.pdp(4)
    R = so.freq_cov(K, p)
    P = so.pilot_idx(K, 12)
    ex = so.nmse_exact(so.lmmse_filter(R, P, 0.01), K, P, R, 0.01)
    assert not np.isclose(ex, so.nmse_closed_form(p, len(P), 100), rtol=1e-3)
    assert np.isclose(so.nmse_closed_form(p, 16, 1e6) * 16 * 1e6 / 4, 1, rtol=1e-3)     # -> L / (|P| SNR)


def test_lmmse_error_flat_over_subcarriers_when_D_divides_K():
    p = so.pdp(4)
    R = so.freq_cov(K, p)
    P = so.pilot_idx(K, 4)
    e = so.nmse_per_subcarrier_exact(so.lmmse_filter(R, P, 0.01), K, P, R, 0.01)
    assert np.ptp(e) < 1e-10 * e.mean()


def test_ls_hold_error_beyond_last_pilot_is_2_minus_2ReR_plus_sigma2():
    p = so.pdp(4)
    R = so.freq_cov(K, p)
    for D in (4, 16):
        P = so.pilot_idx(K, D)
        e = so.nmse_per_subcarrier_exact(so.interp_matrix(K, P, "hold"), K, P, R, 0.01)
        for k in range(P[-1] + 1, K):
            assert np.isclose(e[k], 2 * (1 - R[k, P[-1]].real) + 0.01, rtol=1e-9)


def test_periodic_interp_better_than_hold_at_the_band_edge():
    p = so.pdp(4)
    R = so.freq_cov(K, p)
    P = so.pilot_idx(K, 4)
    eh = so.nmse_per_subcarrier_exact(so.interp_matrix(K, P, "hold"), K, P, R, 0.01)
    ep = so.nmse_per_subcarrier_exact(so.interp_matrix(K, P, "periodic"), K, P, R, 0.01)
    assert ep[-1] < eh[-1] / 5 and np.allclose(so.interp_matrix(K, P, "periodic")[P], np.eye(len(P)))


def test_oracle_never_worse_than_ls_variants():
    for D in (2, 4, 8, 16):
        p = so.pdp(4)
        R = so.freq_cov(K, p)
        P = so.pilot_idx(K, D)
        for snr in (0, 10, 20, 30):
            s2 = 10 ** (-snr / 10)
            o = so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)
            for mode in ("hold", "periodic"):
                assert o <= so.nmse_exact(so.interp_matrix(K, P, mode), K, P, R, s2) + 1e-12


def test_identifiability_matches_vandermonde_rank():
    for L in (4, 8):
        for D in (2, 4, 6, 8, 12, 16, 21, 32):
            P = so.pilot_idx(K, D)
            rank = np.linalg.matrix_rank(so.dft_matrix(K, L)[P])
            assert (rank == L) == so.identifiable(K, D, L)


# ---- pilots and noise ---------------------------------------------------------------------------------------------------------
def test_noise_statistics_and_common_noise_across_snr():
    cfg = _cfg()
    H = np.zeros((20000, K))
    n1 = so.observe(H, cfg, 0.1, 9)
    n2 = so.observe(H, cfg, 0.4, 9)
    assert abs(np.mean(np.abs(n1) ** 2) / (0.1 * 1) - 1) < 0.02 and abs(np.mean(n1 ** 2)) < 0.01
    assert np.allclose(n2, n1 * 2)                                           # same draw, scaled by sqrt(sigma2 ratio)


def test_seed_reproducibility_and_train_test_disjoint():
    cfg = _cfg()
    assert np.array_equal(so.gen_channel(cfg, 3), so.gen_channel(cfg, 3))
    assert not np.allclose(so.gen_channel(cfg, 3), so.gen_channel(cfg, 1003))


# ---- learners --------------------------------------------------------------------------------------------------------------------
def test_pdp_learners_recover_taps_and_naive_learner_is_biased():
    cfg, p, R, P, _, _, _ = _setup()
    s2 = 10 ** (-5 / 10)
    Htr = so.gen_channel(cfg, 1000, 4000)
    _, p_true = so.learn_pdp_from_channels(Htr, 4)
    hp = so.ls_at_pilots(so.observe(Htr, cfg, s2, 3000), cfg)
    Rc, p_pil = so.learn_pdp_from_pilots(hp, K, P, 4, s2)
    assert np.allclose(p_true, p, atol=0.01) and np.allclose(p_pil, p, atol=0.02)
    e_c = np.linalg.norm(Rc - R) / np.linalg.norm(R)
    e_n = np.linalg.norm(so.learn_naive(hp, K, P) - R) / np.linalg.norm(R)
    assert e_n > 5 * e_c
    Rs = so.learn_sample_cov(Htr)
    assert np.allclose(Rs, Rs.conj().T) and np.isclose(np.trace(Rs).real, K)


# ---- BER ---------------------------------------------------------------------------------------------------------------------------
def test_ber_with_perfect_csi_matches_rayleigh_theory():
    cfg = _cfg(n_test=400)
    H = so.gen_channel(cfg, 11, 400)
    for snr in (5, 10):
        b = so.ber_qpsk(H, H, 10 ** (-snr / 10), 4011, n_sym=20)
        assert abs(b / so.ber_rayleigh_theory(10 ** (snr / 10)) - 1) < 0.1


# ---- external cross-check: numbers published in Handover_to_Member1 (typed in, Member 2's code is NOT imported) ---------------
def test_reproduces_handover_reference_numbers():
    p = so.pdp(4)
    R = so.freq_cov(K, p)
    P = so.pilot_idx(K, 4)
    ls_ref = [-1.49, -6.46, -11.35, -16.04, -20.17, -23.21, -24.88]
    lm_ref = [-7.85, -11.82, -16.32, -21.12, -26.05, -31.03, -36.02]
    for snr, a, b in zip(CFG["snr_db"], ls_ref, lm_ref):
        s2 = 10 ** (-snr / 10)
        assert abs(10 * np.log10(so.nmse_exact(so.interp_matrix(K, P, "hold"), K, P, R, s2)) - a) < 0.006
        assert abs(10 * np.log10(so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)) - b) < 0.006
    # pilot spacing, 10 dB: oracle LMMSE and LS for D = 2, 4, 6, 8, 12, 16
    s2 = 0.1
    for D, ls, lm in ((2, -11.19, -19.19), (4, -11.35, -16.32), (6, -11.25, -14.80), (8, -10.12, -13.56), (12, -9.47, -12.33), (16, -5.98, -10.96)):
        P = so.pilot_idx(K, D)
        assert abs(10 * np.log10(so.nmse_exact(so.interp_matrix(K, P, "hold"), K, P, R, s2)) - ls) < 0.006
        assert abs(10 * np.log10(so.nmse_exact(so.lmmse_filter(R, P, s2), K, P, R, s2)) - lm) < 0.006
    # band edge at 20 dB, D = 4: LS at k = 63 is -10.80 dB and the LMMSE error is -26.05 dB on every subcarrier
    P = so.pilot_idx(K, 4)
    e = so.nmse_per_subcarrier_exact(so.interp_matrix(K, P, "hold"), K, P, R, 0.01)
    assert abs(10 * np.log10(e[-1]) + 10.80) < 0.006


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:                         # noqa: BLE001
                bad += 1; print("FAIL", name, repr(e))
    print("failures:", bad)
    raise SystemExit(bad > 0)
