"""Independent terminal references and explicitly bounded measurement conditions."""

import numpy as np
import pytest

from link_budget.link.terminals.receiver import MeasuredSensitivityReceiver
from link_budget.link.terminals.transmission import FixedPowerThreshold
from link_budget.link.terminals.transmitter import build_transmitter, GaussianFarFieldTransmitter


def transmitter(**changes):
    # Giggenbach et al., v20241015, equation 10 / table V (scenario example).
    config = dict(model='gaussian_far_field', wavelength_m=1550e-9,
                  tx_power_dbm=30., tx_internal_loss_db=1.,
                  tx_divergence_fwhm_rad=1e-3, tx_pointing_error_radial_rms_rad=500e-6,
                  tx_pointing_bias_rad=0.)
    config.update(changes)
    return GaussianFarFieldTransmitter(1550e-9, config)


def measurement():
    # Same reference, table IV APD-RFE100M (measured without background).
    return dict(wavelength_m=1550e-9, test_data_rate_bps=125e6,
                sensitivity_w=9.6e-9, target_uncoded_ber=1e-3,
                modulation='ook', background_condition='no_background')


def link():
    return dict(wavelength_m=1550e-9, data_rate_bps=125e6, modulation='ook')


def test_full_angle_fwhm_gain_matches_published_rounded_example():
    tx = transmitter()
    assert tx.gain_db == pytest.approx(70.4, abs=.06)
    assert tx.eirp_dbm == pytest.approx(30-1+tx.gain_db)


def test_doubling_full_angle_reduces_gain_by_six_db():
    assert transmitter(tx_divergence_fwhm_rad=2e-3).gain_db-transmitter().gain_db == pytest.approx(-6.02059991328)


def test_source_power_and_internal_attenuation_are_applied_once():
    baseline = transmitter()
    assert transmitter(tx_power_dbm=33.).eirp_dbm-baseline.eirp_dbm == pytest.approx(3.)
    assert transmitter(tx_internal_loss_db=2.).eirp_dbm-baseline.eirp_dbm == pytest.approx(-1.)
    assert transmitter(tx_pointing_error_radial_rms_rad=1e-3).eirp_dbm == baseline.eirp_dbm


@pytest.mark.parametrize('field,value', [
    ('tx_internal_loss_db', -1), ('tx_divergence_fwhm_rad', 0),
    ('tx_power_dbm', np.nan), ('wavelength_m', 1545e-9),
    ('tx_pointing_error_radial_rms_rad', -1),
    ('tx_pointing_error_radial_rms_rad', np.nan),
    ('tx_pointing_error_radial_rms_rad', np.inf),
])
def test_invalid_transmitter_parameters_are_rejected(field, value):
    with pytest.raises(ValueError):
        transmitter(**{field: value})


def test_zero_radial_rms_has_no_pointing_attenuation():
    tx = transmitter(tx_pointing_error_radial_rms_rad=0.)
    assert tx.mean_pointing_loss_db == 0.


def test_radial_rms_mean_power_matches_rayleigh_integration():
    # For unbiased isotropic jitter, r² / E[r²] is unit exponential.
    # Independently integrate the Gaussian intensity over that distribution.
    nodes, weights = np.polynomial.laguerre.laggauss(32)
    mean_fraction = np.dot(weights, np.exp(-4*np.log(2)*(.5**2)*nodes))
    # Applied to linear power directly: no random draws or mean-of-dB substitution.
    assert 10**(-transmitter().mean_pointing_loss_db/10) == pytest.approx(mean_fraction, rel=1e-12)


def test_radial_rms_equal_to_half_fwhm_is_not_a_fixed_half_power_offset():
    assert transmitter().mean_pointing_loss_db == pytest.approx(10*np.log10(1+np.log(2)))


def test_pointing_depends_on_ratio_of_radial_rms_to_divergence():
    doubled_error = transmitter(tx_pointing_error_radial_rms_rad=1e-3)
    halved_beam = transmitter(tx_divergence_fwhm_rad=.5e-3)
    assert doubled_error.mean_pointing_loss_db == halved_beam.mean_pointing_loss_db
    assert doubled_error.mean_pointing_loss_db > transmitter().mean_pointing_loss_db


def test_bias_at_half_fwhm_is_a_constant_half_power_loss():
    tx = transmitter(tx_pointing_error_radial_rms_rad=0., tx_pointing_bias_rad=500e-6)
    assert tx.mean_pointing_loss_db == pytest.approx(10*np.log10(2))
    assert tx.static_pointing_loss_db == tx.mean_pointing_loss_db
    assert np.isinf(tx.pointing_fade_exponent)


def test_bias_with_jitter_mean_power_matches_independent_quadrature():
    tx = transmitter(tx_pointing_error_radial_rms_rad=300e-6, tx_pointing_bias_rad=400e-6)
    # Per-axis Gaussian jitter (sigma = rho/sqrt(2)) around the bias, Gauss-Hermite in 2D.
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights/weights.sum()
    x, y = np.meshgrid(nodes*300e-6/np.sqrt(2) + 400e-6, nodes*300e-6/np.sqrt(2))
    fraction = np.sum(np.outer(weights, weights)*np.exp(-4*np.log(2)*(x**2+y**2)/1e-6))
    assert tx.mean_pointing_loss_db == pytest.approx(-10*np.log10(fraction), rel=1e-10)
    assert tx.jitter_and_bias


def test_pointing_bias_must_be_explicit():
    config = dict(model='gaussian_far_field', wavelength_m=1550e-9, tx_power_dbm=30.,
                  tx_internal_loss_db=1., tx_divergence_fwhm_rad=1e-3,
                  tx_pointing_error_radial_rms_rad=0.)
    with pytest.raises(ValueError, match='tx_pointing_bias_rad'):
        GaussianFarFieldTransmitter(1550e-9, config)


def test_unknown_transmitter_model_is_rejected():
    with pytest.raises(ValueError, match='model'):
        build_transmitter(1550e-9, dict(model='unknown'))


def test_measured_threshold_margin_and_qualification():
    rx = MeasuredSensitivityReceiver(link(), measurement())
    powers = np.array([0., 9.6e-9*.999, 9.6e-9, 19.2e-9])
    margin = rx.margin_db(powers)
    assert np.isneginf(margin[0])
    assert margin[1] < 0
    assert margin[2] == pytest.approx(0)
    assert margin[3] == pytest.approx(3.01029995664)
    policy = FixedPowerThreshold(125e6, rx.sensitivity_w)
    np.testing.assert_array_equal(policy.rates_mbps(powers), [0., 0., 125., 125.])
    assert rx.target_ber == 1e-3


@pytest.mark.parametrize('field,value', [('data_rate_bps', 100e6), ('wavelength_m', 1545e-9), ('modulation', 'ppm')])
def test_sensitivity_is_not_extrapolated_to_other_operating_points(field, value):
    changed = link()
    changed[field] = value
    with pytest.raises(ValueError):
        MeasuredSensitivityReceiver(changed, measurement())


def test_background_condition_is_explicit_and_not_corrected_by_guessing():
    changed = measurement()
    changed['background_condition'] = 'daylight'
    with pytest.raises(ValueError, match='background'):
        MeasuredSensitivityReceiver(link(), changed)


@pytest.mark.parametrize('power', [-1., np.nan, np.inf])
def test_invalid_detector_power_is_rejected(power):
    rx = MeasuredSensitivityReceiver(link(), measurement())
    with pytest.raises(ValueError):
        rx.margin_db([power])
    with pytest.raises(ValueError):
        FixedPowerThreshold(125e6, rx.sensitivity_w).rates_mbps([power])
