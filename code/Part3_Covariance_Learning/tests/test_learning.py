"""Tests for Member 3's covariance learners (learning.py). Complex rho throughout, so transpose bugs show up."""
import numpy as np
import pytest

from config import CFG
from channel import exp_corr, freq_cov, joint_cov, generate_channel, pdp, stack_h
from pilots import generate_pilots, observe
from estimators import estimate_lmmse
from metrics import nmse
from learning import (RHO_MAX, factors, fit_exp_rho, learn_pdp_from_channels, learn_pdp_from_pilots,
                      learn_sample_cov, learn_structured, pdp_to_cov, rel_error)

C = dict(CFG, rho_t=0.7 * np.exp(0.6j), rho_r=0.6 * np.exp(-0.9j))


def true_cov(cfg):
    return joint_cov(freq_cov(cfg), exp_corr(cfg["Nt"], cfg["rho_t"]), exp_corr(cfg["Nr"], cfg["rho_r"]))


def train(cfg, B, s2, seed=1000):
    H = generate_channel(cfg, seed=seed, B=B)
    _, _, A = generate_pilots(cfg)
    return H, observe(stack_h(H), A, s2, seed=seed + 2000), A


def test_pdp_to_cov_matches_freq_cov():
    assert np.allclose(pdp_to_cov(pdp(C), C["K"]), freq_cov(C))


def test_fit_exp_rho_recovers_exact_complex_rho_and_clips():
    assert np.isclose(fit_exp_rho(exp_corr(4, C["rho_t"])), C["rho_t"])
    assert abs(fit_exp_rho(exp_corr(3, 1.0))) <= RHO_MAX + 1e-12
    assert fit_exp_rho(np.eye(1)) == 0


def test_pdp_learners_converge():
    H, y, _ = train(C, 4000, 0.3)
    assert np.max(np.abs(learn_pdp_from_channels(H, C["L"]) - pdp(C))) < 0.01
    assert np.max(np.abs(learn_pdp_from_pilots(y, C, 0.3) - pdp(C))) < 0.01


def test_pdp_from_pilots_exact_without_noise_for_one_block_shape():
    H, y, _ = train(C, 1, 0.0)
    p = learn_pdp_from_pilots(y, C, 0.0)
    assert p.shape == (C["L"],) and np.isclose(p.sum(), 1) and np.all(p >= 0)


@pytest.mark.parametrize("learner", [learn_structured, learn_sample_cov])
@pytest.mark.parametrize("source", ["true_channels", "ls_estimates"])
def test_learners_converge_to_true_covariance(learner, source):
    s2 = 0.5
    H, y, _ = train(C, 6000, s2)
    out = learner(C, H=H) if source == "true_channels" else learner(C, sigma2=s2, y=y)
    assert out["training_source"] == source
    assert rel_error(out["R"], true_cov(C)) < 0.08


@pytest.mark.parametrize("learner", [learn_structured, learn_sample_cov])
def test_learned_covariance_is_hermitian_psd_with_few_blocks(learner):
    s2 = 1.0
    _, y, _ = train(C, 5, s2)
    R = learner(C, sigma2=s2, y=y)["R"]
    assert np.allclose(R, R.conj().T)
    assert np.linalg.eigvalsh(R).min() > -1e-8
    assert np.isclose(np.trace(R).real / R.shape[0], 1.0)


def test_plugin_is_close_to_oracle():
    s2 = 0.1
    _, y_tr, A = train(C, 200, s2)
    R_hat = learn_structured(C, sigma2=s2, y=y_tr)["R"]
    h = stack_h(generate_channel(C, seed=0, B=200))
    y = observe(h, A, s2, seed=2000)
    oracle = nmse(h, estimate_lmmse(y, A, true_cov(C), s2))
    plugin = nmse(h, estimate_lmmse(y, A, R_hat, s2))
    assert oracle <= plugin * 1.02
    assert 10 * np.log10(plugin / oracle) < 0.1


def test_argument_errors():
    H, y, _ = train(C, 3, 0.1)
    for learner in (learn_structured, learn_sample_cov):
        with pytest.raises(ValueError):
            learner(C)
        with pytest.raises(ValueError):
            learner(C, sigma2=0.1, H=H, y=y)
        with pytest.raises(ValueError):
            learner(C, y=y)
    with pytest.raises(ValueError):
        learn_pdp_from_pilots(y, C, 0.1, L=17)


def test_factors_of_exact_covariance_are_recovered_with_complex_rho():
    R_f, R_t, R_r = factors(dict(R=true_cov(C)), C)
    assert np.allclose(R_f, freq_cov(C))
    assert np.allclose(R_t, exp_corr(C["Nt"], C["rho_t"]))          # not its transpose
    assert np.allclose(R_r, exp_corr(C["Nr"], C["rho_r"]))


def test_sample_cov_from_true_channels_has_unit_average_power():
    H, _, _ = train(C, 7, 0.1)
    R = learn_sample_cov(C, H=H)["R"]
    assert np.isclose(np.trace(R).real / R.shape[0], 1.0)
