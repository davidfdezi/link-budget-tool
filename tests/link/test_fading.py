"""Closed-form outage under lognormal scintillation and Gaussian-beam TX jitter."""

import numpy as np
import pandas as pd
import pytest

from link_budget.link.budget import LinkBudget
from link_budget.link.channel.fading import outage_probability
from support import default_config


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


def jitter_config():
    config = default_config()
    config['transmitter'].update(tx_pointing_bias_rad=0., tx_pointing_error_radial_rms_rad=500e-6)
    return config


def test_pointing_fade_mean_equals_reported_mean_pointing_loss():
    transmitter = LinkBudget(jitter_config(), 'vgo').configuration.transmitter
    beta = transmitter.pointing_fade_exponent
    assert 10*np.log10((beta+1)/beta) == pytest.approx(transmitter.mean_pointing_loss_db)


@pytest.mark.parametrize('args', [(-1., .1), (np.nan, .1), (.5, -.1), (.5, np.inf), (.5, .1, 0.)])
def test_invalid_outage_inputs_are_rejected(args):
    with pytest.raises(ValueError):
        outage_probability(*args)


def frame(elevation, distance=500.):
    return pd.DataFrame(dict(
        timestamp=pd.date_range('2024-01-01', periods=len(elevation), freq='s', tz='UTC'),
        sample_duration_s=1., range_km=distance, elevation_deg=elevation, azimuth_deg=0.,
        visibility=50., wind_speed_10m=5., cloud_cover=0.))


def test_capacity_uses_on_axis_power_and_both_fades():
    config = jitter_config()
    config['link']['acquisition_time_s'] = 0.
    budget = LinkBudget(config, 'vgo')
    result = budget.evaluate(frame([80., 30., 15.], distance=[500., 800., 1200.]))
    transmitter = budget.configuration.transmitter
    peak_w = 10**((result['Prx_real_dBm']-result['L_tx_pointing_dB']-30)/10)
    threshold_w = 9.6e-9*10**(result['Penalty_background_dB']/10)
    expected = outage_probability(threshold_w/peak_w, result['Scintillation_log_variance'],
                                  transmitter.pointing_fade_exponent)
    np.testing.assert_allclose(result['Outage_real'], expected)
    np.testing.assert_allclose(result['Data_real_Mbps'], 125.*(1-expected))
    assert result['Outage_real'].is_monotonic_increasing
    # Friis has no fades; atmosphere has scintillation but no pointing jitter.
    assert set(result['Outage_ideal']) <= {0., 1.}
    assert (result['Outage_atmosphere'] <= result['Outage_real']).all()


def test_mean_power_fade_model_keeps_deterministic_qualification():
    config = default_config()
    config['link'].update(fade_model='mean_power', acquisition_time_s=0.)
    result = LinkBudget(config, 'vgo').evaluate(frame([80., 15.], distance=[500., 1500.]))
    np.testing.assert_array_equal(result['Data_real_Mbps'], 125.*(result['Margin_real_dB'] >= 0))
    np.testing.assert_array_equal(result['Outage_real'], 1.*(result['Margin_real_dB'] < 0))


def test_outage_lowers_capacity_near_threshold():
    config = default_config()
    config['link']['acquisition_time_s'] = 0.
    outage = LinkBudget(config, 'vgo').evaluate(frame([30.], distance=[800.]))
    config['link']['fade_model'] = 'mean_power'
    mean = LinkBudget(config, 'vgo').evaluate(frame([30.], distance=[800.]))
    assert mean['Margin_real_dB'].iloc[0] > 0
    assert outage['Data_real_Mbps'].iloc[0] < mean['Data_real_Mbps'].iloc[0]


def test_static_bias_keeps_its_loss_and_adds_no_pointing_fade():
    config = default_config()
    config['link']['acquisition_time_s'] = 0.
    result = LinkBudget(config, 'vgo').evaluate(frame([80., 30.], distance=[500., 800.]))
    np.testing.assert_allclose(result['L_tx_pointing_dB'], -10*np.log10(2))
    assert set(result['Outage_pointing']) <= {0., 1.}
    threshold_w = 9.6e-9*10**(result['Penalty_background_dB']/10)
    total_w = 10**((result['Prx_real_dBm']-30)/10)
    np.testing.assert_allclose(result['Outage_real'], outage_probability(
        threshold_w/total_w, result['Scintillation_log_variance']))


def test_outage_rejects_combined_bias_and_jitter():
    config = default_config()
    config['transmitter']['tx_pointing_error_radial_rms_rad'] = 100e-6
    with pytest.raises(ValueError, match='bias or jitter'):
        LinkBudget(config, 'vgo')
    config['link']['fade_model'] = 'mean_power'
    LinkBudget(config, 'vgo')


@pytest.mark.parametrize('change,match', [
    (lambda c: c['link'].pop('fade_model'), 'fade_model'),
    (lambda c: c['link'].update(fade_model='unknown'), 'fade_model'),
])
def test_fade_model_requires_explicit_consistent_configuration(change, match):
    config = default_config()
    change(config)
    with pytest.raises(ValueError, match=match):
        LinkBudget(config, 'vgo')
