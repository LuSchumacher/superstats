import warnings

import numpy as np
import pytest
from numba import njit
from scipy import stats

from superstats.prior import Prior
from superstats.transition.stochastic import LevyFlight
from superstats.transition.stochastic.levy_flight import _sample_alpha_stable


@njit
def _seed(seed: int) -> None:
    np.random.seed(seed)


@njit
def _sample_seeded(seed: int, n: int, alpha: float, beta: float, scale: float, s0: bool = False) -> np.ndarray:
    np.random.seed(seed)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _sample_alpha_stable(alpha, beta, scale, s0)
    return out


def _scipy_cdf(x: np.ndarray, alpha: float, beta: float, scale: float, parameterization: str) -> np.ndarray:
    previous = stats.levy_stable.parameterization
    try:
        stats.levy_stable.parameterization = parameterization
        return stats.levy_stable.cdf(x, alpha, beta, loc=0.0, scale=scale)
    finally:
        stats.levy_stable.parameterization = previous


@pytest.mark.parametrize("parameterization", ["S1", "S0"])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5])
def test_levy_sampler_matches_scipy_cdf(parameterization, alpha):
    beta, scale = 0.8, 3.0
    probs = np.array([0.25, 0.5, 0.75])
    draws = _sample_seeded(0, 100_000, alpha, beta, scale, parameterization == "S0")
    observed_quantiles = np.quantile(draws, probs)

    cdf_at_quantiles = _scipy_cdf(observed_quantiles, alpha, beta, scale, parameterization)

    np.testing.assert_allclose(cdf_at_quantiles, probs, atol=0.01)


def test_levy_s0_is_continuous_at_alpha_one_and_s1_is_not():
    beta, scale = 0.8, 3.0
    s0_medians = [np.median(_sample_seeded(0, 100_000, alpha, beta, scale, True)) for alpha in (0.99, 1.0, 1.01)]
    s1_medians = [np.median(_sample_seeded(0, 100_000, alpha, beta, scale, False)) for alpha in (0.99, 1.0, 1.01)]

    np.testing.assert_allclose(s0_medians, s0_medians[1], atol=0.05)
    # S1 shifts by beta * scale * tan(pi * alpha / 2), about +/-153 at alpha = 1 -/+ 0.01.
    assert s1_medians[0] - s1_medians[1] > 100
    assert s1_medians[1] - s1_medians[2] > 100


def test_levy_alpha_one_satisfies_s1_stability_additivity():
    alpha, beta = 1.0, 0.8
    y1 = _sample_seeded(1, 100_000, alpha, beta, 1.0)
    y2 = _sample_seeded(2, 100_000, alpha, beta, 1.0)
    z2 = _sample_seeded(3, 100_000, alpha, beta, 2.0)

    np.testing.assert_allclose(np.median(y1 + y2), np.median(z2), atol=0.05)


def test_levy_alpha_one_zero_scale_is_deterministic_and_finite():
    with pytest.warns(UserWarning, match="parameterization='S0'"):
        transition = LevyFlight(
            initial_prior=Prior("normal", loc=1.0, scale=0.0),
            sigma=0.0,
            delta=2.0,
            alpha=1.0,
            beta=0.8,
        )

    trajectory = transition.sample(batch_size=2, num_steps=4)["local_params"]
    expected = np.broadcast_to(1.0 + 2.0 * np.arange(4, dtype=np.float32), (2, 4))
    np.testing.assert_allclose(trajectory, expected, rtol=1e-6)


def test_levy_flight_defaults_to_s1():
    assert LevyFlight().parameterization == "S1"


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("parameterization", ["S1", "S0"])
def test_levy_flight_sample_uses_parameterization(parameterization):
    alpha, beta, scale = 1.5, 0.8, 3.0
    transition = LevyFlight(
        initial_prior=Prior("normal", loc=0.0, scale=0.0),
        sigma=scale,
        delta=0.0,
        alpha=alpha,
        beta=beta,
        parameterization=parameterization,
    )
    increments = transition.sample(batch_size=50_000, num_steps=2)["local_params"][:, 1].astype(np.float64)

    probs = np.array([0.25, 0.5, 0.75])
    cdf_at_quantiles = _scipy_cdf(np.quantile(increments, probs), alpha, beta, scale, parameterization)
    np.testing.assert_allclose(cdf_at_quantiles, probs, atol=0.015)


def test_levy_flight_sample_one_step_s0_shift():
    params = {"sigma": 2.0, "delta": 0.0, "alpha": 1.5, "beta": 0.8}

    _seed(0)
    x_s1 = LevyFlight(parameterization="S1").sample_one_step(0.0, params)
    _seed(0)
    x_s0 = LevyFlight(parameterization="S0").sample_one_step(0.0, params)

    # Same uniform draws: S0 = S1 - sigma * beta * tan(pi * alpha / 2) = S1 + 2 * 0.8 * 1.
    assert x_s0 - x_s1 == pytest.approx(1.6)


@pytest.mark.parametrize("beta", [0.5, Prior("uniform", low=-1.0, high=1.0)], ids=["fixed", "prior"])
def test_levy_s1_warns_for_nonzero_or_random_beta(beta):
    with pytest.warns(UserWarning, match="discontinuous at alpha = 1"):
        LevyFlight(alpha=1.5, beta=beta)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"beta": 0.0},
        {"beta": 0.5, "parameterization": "S0"},
        {"beta": Prior("uniform", low=-1.0, high=1.0), "parameterization": "S0"},
    ],
    ids=["default-beta", "zero-beta", "s0-fixed-beta", "s0-prior-beta"],
)
def test_levy_no_warning_for_zero_beta_or_s0(kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LevyFlight(**kwargs)


def test_levy_invalid_parameterization_raises():
    with pytest.raises(ValueError, match="'S0' or 'S1'"):
        LevyFlight(parameterization="S2")
