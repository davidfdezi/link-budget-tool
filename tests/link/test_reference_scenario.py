"""The default generic link combines independent terminal and ground-optics profiles."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from link_budget.link.budget import LinkBudget
from support import default_config


def samples():
    return pd.DataFrame(dict(
        timestamp=pd.date_range('2024-01-01', periods=2, freq='s', tz='UTC'),
        pass_id=0, sample_duration_s=1., range_km=500., elevation_deg=80., azimuth_deg=0.,
        visibility=50., wind_speed_10m=5., cloud_cover=[0., 100.],
    ))


def test_default_reference_uses_measured_power_margin_and_line_volume():
    result = LinkBudget(default_config(), 'vgo').evaluate(samples())
    assert len(result.filter(regex='^Margin_').columns) == 5
    # Default fade_model outage: expected line volume is the time above sensitivity.
    assert 0 < result['Outage_real'].iloc[0] < 1
    # The real scenario also removes the configured acquisition time at the start of the pass.
    assert result['Acquisition_fraction'].tolist() == [0., 0.]
    np.testing.assert_allclose(result['Data_atmosphere_Mbit'], 125.*(1-result['Outage_atmosphere']))
    np.testing.assert_allclose(result['Data_real_Mbit'], [0., 0.])
    np.testing.assert_allclose(result['Margin_real_dB'],
                               result['Prx_real_dBm']-10*np.log10(9.6e-9*1000))
    # Cloud weighting changes expected volume, not the conditional optical power.
    assert result['Prx_real_dBm'].nunique() == 1
    np.testing.assert_allclose(result['L_tx_pointing_dB'], -10*np.log10(2))  # Bias at FWHM/2
    np.testing.assert_allclose(result['L_pointing_dB'],
                               result['L_tx_pointing_dB']+result['L_rx_pointing_dB'])
    np.testing.assert_allclose(result['Prx_pointing_dBm']-result['Prx_ideal_dBm'],
                               result['L_pointing_dB'])
    np.testing.assert_allclose(result['Prx_real_dBm']-result['Prx_atmosphere_dBm'],
                               result['L_pointing_dB'])


def test_receiver_changes_do_not_change_transmitter_or_collected_power():
    config = default_config()
    first = LinkBudget(config, 'vgo').evaluate(samples())
    config['receiver']['sensitivity_w'] *= 2
    second = LinkBudget(config, 'vgo').evaluate(samples())
    np.testing.assert_array_equal(first['Prx_real_dBm'], second['Prx_real_dBm'])
    np.testing.assert_allclose(second['Margin_real_dB']-first['Margin_real_dB'], -3.01029995664)


def test_ground_optics_are_independent_of_receiver_electronics():
    config = default_config()
    first = LinkBudget(config, 'vgo').evaluate(samples())
    kind = config['locations']['vgo']['gs_type']
    config['ground_optics'][kind]['rx_optics_diameter_m'] *= 2
    second = LinkBudget(config, 'vgo').evaluate(samples())
    np.testing.assert_allclose(second['Prx_collected_dBm']-first['Prx_collected_dBm'], 6.02059991328)


def test_mean_power_matches_independent_gaussian_radiometry():
    config = default_config()
    frame = samples()
    result = LinkBudget(config, 'vgo').evaluate(frame)
    optics = config['ground_optics'][config['locations']['vgo']['gs_type']]
    # Independent intensity times collecting area; no truncation term is inferred.
    gain = 16*np.log(2)/(1e-3)**2
    intensity_w_m2 = 10**(-1/10) * gain / (4*np.pi*(500e3)**2)
    effective_area = np.pi*(optics['rx_optics_diameter_m']/2)**2 * (1-optics['rx_obscuration_ratio']**2)
    expected_w = intensity_w_m2 * effective_area * optics['rx_optical_efficiency']
    np.testing.assert_allclose(10**((result['Prx_collected_dBm']-30)/10), expected_w, rtol=1e-12)
    np.testing.assert_allclose(result['Prx_ideal_dBm']-result['Prx_collected_dBm'],
                               result['L_rx_collection_dB'], atol=1e-12)


@pytest.mark.parametrize('station', ['vgo', 'iac_esa'])
def test_detector_power_contains_mean_rx_capture_exactly_once(station):
    config = default_config()
    optics = config['ground_optics'][config['locations'][station]['gs_type']]
    # Fixed Gaussian image: independent chi-square reference for the composition.
    optics['focal_plane'].update(image_model='gaussian', spot_radius_1e2_m=15e-6)
    result = LinkBudget(config, station).evaluate(samples())
    optics = config['ground_optics'][config['locations'][station]['gs_type']]
    # Per-axis Gaussian variances add. Integrate the broadened distribution
    # over the disk using the independent chi-square CDF.
    radius = config['receiver']['detector_geometry']['active_diameter_m']/2
    variance = (optics['focal_plane']['spot_radius_1e2_m']/2)**2
    variance += (optics['focal_plane']['effective_focal_length_m']*optics['pointing']['radial_rms_rad'])**2/2
    expected_fraction = chi2.cdf(radius**2/variance, df=2)
    np.testing.assert_allclose(10**((result['L_rx_collection_dB']+result['L_rx_pointing_dB'])/10),
                               expected_fraction)
    atmosphere = result['L_extinction_dB']
    np.testing.assert_allclose(result['Prx_real_dBm'], result['Prx_collected_dBm']
                               +result['L_tx_pointing_dB']+atmosphere+10*np.log10(expected_fraction))


def test_rx_pointing_changes_detector_margin_and_qualified_gross_rate():
    config = default_config()
    config['link']['fade_model'] = 'mean_power'  # Deterministic mean-power qualification
    config['link']['acquisition_time_s'] = 0.
    config['ground_optics']['small_aperture']['pointing']['radial_rms_rad'] = 0.
    baseline = LinkBudget(config, 'vgo').evaluate(samples())
    config['transmitter']['tx_power_dbm'] += 1-baseline['Margin_real_dB'].iloc[0]
    aligned = LinkBudget(config, 'vgo').evaluate(samples())
    config['ground_optics']['small_aperture']['pointing']['radial_rms_rad'] = 1e-3
    displaced = LinkBudget(config, 'vgo').evaluate(samples())
    np.testing.assert_array_equal(displaced['Prx_collected_dBm'], aligned['Prx_collected_dBm'])
    np.testing.assert_array_equal(displaced['Prx_ideal_dBm'], aligned['Prx_ideal_dBm'])
    np.testing.assert_array_equal(displaced['L_tx_pointing_dB'], aligned['L_tx_pointing_dB'])
    np.testing.assert_allclose(displaced['Margin_real_dB']-aligned['Margin_real_dB'],
                               displaced['L_rx_pointing_dB'])
    assert aligned['Data_real_Mbps'].iloc[0] == 125.
    assert displaced['Data_real_Mbps'].iloc[0] == 0.


def test_sensitivity_is_not_applied_at_another_data_rate():
    config = default_config()
    config['link']['data_rate_bps'] = 100e6
    with pytest.raises(ValueError):
        LinkBudget(config, 'vgo')


def test_reference_supports_empty_results_without_fabricating_noise():
    result = LinkBudget(default_config(), 'vgo').evaluate(samples().iloc[:0])
    assert result.empty
    assert {'Margin_real_dB', 'Data_real_Mbit'} <= set(result)
