"""Closed-form outage under lognormal scintillation and Gaussian-beam TX jitter."""

import numpy as np
import pytest

from link_budget.link.channel.fading import outage_probability


@pytest.mark.parametrize('variance,beta,ratio', [
    (.1, 1.44, .5), (.5, 1.44, .2), (1.5, 3., 1.), (.3, np.inf, .7), (0., 1.44, .3), (.2, 1.44, 3.)])
def test_outage_matches_independent_monte_carlo(variance, beta, ratio):
    rng = np.random.default_rng(1)
    n = 1_000_000
    scintillation = np.exp(rng.normal(-variance/2, np.sqrt(variance), n))
    pointing = np.exp(-rng.exponential(1., n)/beta) if np.isfinite(beta) else 1.
    expected = np.mean(pointing*scintillation < ratio)
    assert outage_probability(ratio, variance, beta) == pytest.approx(expected, abs=2e-3)


def test_degenerate_fades_reduce_to_threshold_and_power_law():
    np.testing.assert_array_equal(outage_probability([.5, 1., 2.], 0.), [0., 0., 1.])
    np.testing.assert_allclose(outage_probability([.1, .5, 2.], 0., 2.), [.01, .25, 1.])
    np.testing.assert_array_equal(outage_probability([0., np.inf], .2, 1.44), [0., 1.])


@pytest.mark.parametrize('args', [(-1., .1), (np.nan, .1), (.5, -.1), (.5, np.inf), (.5, .1, 0.)])
def test_invalid_outage_inputs_are_rejected(args):
    with pytest.raises(ValueError):
        outage_probability(*args)
