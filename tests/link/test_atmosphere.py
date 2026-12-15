"""Reference coefficients, transition limits and atmospheric capacity effects."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from link_budget.link.budget import LinkBudget
from link_budget.link.channel.atmosphere import kim_extinction_db_per_km
from link_budget.link.channel.turbulence import aperture_averaging_factor
from support import default_config


def evaluate(visibility, elevation=90., layer_depth=1., station_alt=500., wind=5., range_km=500.,
             atmosphere_changes=None, cloud=0., tx_power_dbm=20.):
    config = default_config()
    # Deterministic qualification at night, from the start of the pass.
    config['link'].update(fade_model='mean_power', acquisition_time_s=0.)
    if layer_depth is None:  # The layer top is then given in atmosphere_changes
        del config['atmosphere']['extinction']['layer_depth_km']
    else:
        config['atmosphere']['extinction']['layer_depth_km'] = layer_depth
    for section, changes in (atmosphere_changes or {}).items():
        config['atmosphere'][section].update(changes)
    config['locations']['vgo']['alt'] = station_alt
    config['transmitter']['tx_power_dbm'] = tx_power_dbm
    frame = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=len(visibility), freq='s', tz='UTC'),
        'pass_id': 0, 'sample_duration_s': 1., 'range_km': range_km, 'elevation_deg': elevation, 'azimuth_deg': 0.,
        'visibility': visibility, 'cloud_cover': cloud, 'wind_speed_10m': wind,
    })
    return LinkBudget(config, 'vgo').evaluate(frame)


@pytest.mark.parametrize('visibility, expected', [(.05, 340.), (.2, 85.), (.5, 34.)])
@pytest.mark.parametrize('wavelength', [785e-9, 1550e-9])
def test_dense_fog_matches_kim_table_4(visibility, expected, wavelength):
    assert kim_extinction_db_per_km(visibility, wavelength) == pytest.approx(expected, rel=.002)


@pytest.mark.parametrize('boundary', [.5, 1., 6.])
def test_low_visibility_transitions_are_continuous(boundary):
    values = kim_extinction_db_per_km([boundary-1e-8, boundary, boundary+1e-8], 1550e-9)
    assert values == pytest.approx([values[1]] * 3, rel=1e-6)


def test_high_visibility_regimes_preserve_published_step():
    # q=1.3 at 50 km, q=1.6 above it: the published empirical model jumps here.
    scale = (10 / np.log(10)) * 3.91
    assert kim_extinction_db_per_km([10., 50., 100.], 1550e-9) == pytest.approx([
        scale/10 * (1550/550)**(-1.3),
        scale/50 * (1550/550)**(-1.3),
        scale/100 * (1550/550)**(-1.6),
    ])


def test_dense_fog_is_not_clipped_to_point_one_km():
    result = evaluate([.05, .1, .5, .500001])
    assert result['L_extinction_dB'].tolist() == pytest.approx([-340., -170., -34., -34.], rel=.002)
    assert (result['L_extinction_dB'] <= 0).all()
    assert (result['Data_real_Mbit'] == 0).all()


def test_extinction_loss_scales_with_path_length_and_elevation():
    zenith = evaluate([10.])['L_extinction_dB'].iloc[0]
    assert evaluate([10.], elevation=30.)['L_extinction_dB'].iloc[0] == pytest.approx(2*zenith)
    assert evaluate([10.], layer_depth=2.)['L_extinction_dB'].iloc[0] == pytest.approx(2*zenith)
    # The local layer follows the station; its depth is not an altitude ASL.
    assert evaluate([10.], station_alt=2400.)['L_extinction_dB'].iloc[0] == pytest.approx(zenith)


def test_layer_with_a_fixed_top_spares_higher_stations():
    zenith = evaluate([10.])['L_extinction_dB'].iloc[0]  # 1 km above a station at 500 m

    def top(station_alt):
        return evaluate([10.], layer_depth=None, station_alt=station_alt,
                        atmosphere_changes={'extinction': {'layer_top_km_asl': 1.5}})['L_extinction_dB'].iloc[0]
    assert top(500.) == pytest.approx(zenith)
    assert top(1000.) == pytest.approx(zenith/2)
    assert top(2400.) == 0


@pytest.mark.parametrize('layer', [{}, {'layer_depth_km': 1., 'layer_top_km_asl': 1.5}])
def test_extinction_layer_needs_exactly_one_extent(layer):
    config = default_config()
    config['atmosphere']['extinction'] = {'model': 'kim', **layer}
    with pytest.raises(ValueError, match='exactly one'):
        LinkBudget(config, 'vgo')


def test_zero_visibility_blocks_transmission_without_nan():
    result = evaluate([0.])
    assert np.isneginf(result['L_extinction_dB'].iloc[0])
    assert result['Data_real_Mbit'].iloc[0] == 0
    assert not result.isna().any().any()


def test_disabled_extinction_layer_has_no_loss_even_at_zero_visibility():
    result = evaluate([0.], layer_depth=0.)
    assert result['L_extinction_dB'].iloc[0] == 0
    assert not result.isna().any().any()


@pytest.mark.parametrize('depth', [-1, np.nan, np.inf])
def test_invalid_layer_depth_is_rejected(depth):
    with pytest.raises(ValueError, match='layer_depth_km'):
        evaluate([1.], layer_depth=depth)


@pytest.mark.parametrize('visibility', [-1., np.nan, np.inf])
def test_invalid_visibility_is_rejected(visibility):
    with pytest.raises(ValueError, match='visibility'):
        kim_extinction_db_per_km(visibility, 1550e-9)


@pytest.mark.parametrize('elevation', [30., 90.])
def test_scintillation_matches_independent_hufnagel_valley_integral(elevation):
    # Integrate the complete profile independently of the split cached terms.
    wind_rms_squared = 5**2 + 33.11*5 + 360.31

    def integrand(height):
        cn2 = (.00594 * wind_rms_squared / 27**2 * (1e-5*height)**10 * np.exp(-height/1000)
               + 2.7e-16 * np.exp(-height/1500) + 1.7e-14 * np.exp(-height/100))
        return cn2 * height**(5/6)

    # ITU heights are above ground: a 500 m ASL station still integrates from 0 m AGL.
    integral = quad(integrand, 0, 20000, epsabs=1e-20, epsrel=1e-10)[0]
    expected = 2.253 * (2*np.pi/1550e-9)**(7/6) * integral / np.sin(np.radians(elevation))**(11/6)
    result = evaluate([50.], elevation=elevation)
    assert result['Scintillation_rytov_variance'].iloc[0] == pytest.approx(expected, rel=1e-8)


def test_wind_increases_the_scintillation_variance():
    variance = [evaluate([50.], wind=wind)['Scintillation_rytov_variance'].iloc[0] for wind in (0., 20.)]
    assert 0 < variance[0] < variance[1]


@pytest.mark.parametrize('elevation', [0., -1., 90.1])
def test_invalid_elevation_is_rejected(elevation):
    with pytest.raises(ValueError, match='elevation_deg'):
        evaluate([50.], elevation=elevation)


def test_negative_wind_and_nonpositive_range_are_rejected():
    with pytest.raises(ValueError, match='wind_speed_10m'):
        evaluate([50.], wind=-1.)
    with pytest.raises(ValueError, match='range_km'):
        evaluate([50.], range_km=0.)


def test_extinction_can_be_omitted_without_changing_turbulence():
    baseline = evaluate([50.])
    changed = evaluate([50.], atmosphere_changes={'extinction': {'model': 'none'}})
    assert changed['L_extinction_dB'].iloc[0] == 0.
    change = changed['Prx_real_dBm'].iloc[0]-baseline['Prx_real_dBm'].iloc[0]
    assert change == pytest.approx(-baseline['L_extinction_dB'].iloc[0])
    assert changed['Scintillation_log_variance'].iloc[0] == baseline['Scintillation_log_variance'].iloc[0]


def test_disabling_extinction_avoids_infinite_extinction_at_zero_visibility():
    result = evaluate([0.], atmosphere_changes={'extinction': {'model': 'none'}})
    assert result['L_extinction_dB'].iloc[0] == 0.
    assert not result.isna().any().any()


def test_cloud_weighting_selection_changes_only_expected_volume():
    weighted = evaluate([50.], cloud=40., tx_power_dbm=60.)
    clear = evaluate([50.], cloud=40., tx_power_dbm=60.,
                     atmosphere_changes={'clouds': {'model': 'none'}})
    assert clear['Data_real_Mbit'].iloc[0] == 125.
    assert weighted['clear_sky_fraction'].iloc[0] == .6
    assert clear['clear_sky_fraction'].iloc[0] == 1.
    assert weighted['Prx_real_dBm'].iloc[0] == clear['Prx_real_dBm'].iloc[0]
    assert weighted['Data_real_Mbit'].iloc[0] == pytest.approx(.6*clear['Data_real_Mbit'].iloc[0])


@pytest.mark.parametrize('cloud,fraction', [(40., 1.), (50., 0.), (60., 0.)])
def test_cloud_threshold_opens_or_blocks_the_whole_sample(cloud, fraction):
    clear = evaluate([50.], tx_power_dbm=60., atmosphere_changes={'clouds': {'model': 'none'}})
    result = evaluate([50.], cloud=cloud, tx_power_dbm=60., atmosphere_changes={
        'clouds': {'model': 'cloud_cover_threshold', 'clear_below_percent': 50.}})
    assert result['clear_sky_fraction'].iloc[0] == fraction
    assert result['Data_real_Mbit'].iloc[0] == pytest.approx(fraction*clear['Data_real_Mbit'].iloc[0])


@pytest.mark.parametrize('threshold', [0., 101., np.nan])
def test_invalid_cloud_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match='clear_below_percent'):
        evaluate([50.], atmosphere_changes={
            'clouds': {'model': 'cloud_cover_threshold', 'clear_below_percent': threshold}})


def test_configured_turbulence_profile_and_height_change_scintillation_only():
    baseline = evaluate([50.])
    for changes in ({'cn2_reference_m_neg_two_thirds': 0.}, {'integration_top_m_agl': 1000.}):
        changed = evaluate([50.], atmosphere_changes={'scintillation': changes})
        assert changed['Scintillation_rytov_variance'].iloc[0] < baseline['Scintillation_rytov_variance'].iloc[0]
        assert changed['L_extinction_dB'].iloc[0] == baseline['L_extinction_dB'].iloc[0]


@pytest.mark.parametrize('field,value', [('cn2_reference_m_neg_two_thirds', -1.),
    ('cn2_reference_m_neg_two_thirds', np.nan), ('integration_top_m_agl', 0.),
    ('integration_top_m_agl', np.inf), ('terminal_height_agl_m', -1.),
    ('wind_model', 'unknown'), ('model', 'unknown')])
def test_invalid_scintillation_configuration_is_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        evaluate([50.], atmosphere_changes={'scintillation': {field: value}})


@pytest.mark.parametrize('section', ['extinction', 'clouds'])
def test_unknown_atmospheric_models_are_rejected(section):
    with pytest.raises(ValueError, match=section):
        evaluate([50.], atmosphere_changes={section: {'model': 'unknown'}})


def test_missing_atmospheric_parameters_are_not_silently_defaulted():
    config = default_config()
    del config['atmosphere']['scintillation']['cn2_reference_m_neg_two_thirds']
    with pytest.raises(ValueError, match='cn2_reference_m_neg_two_thirds'):
        LinkBudget(config, 'vgo')


def test_default_extinction_follows_visibility():
    result = LinkBudget(default_config(), 'vgo').evaluate(pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=1, freq='s', tz='UTC'),
        'pass_id': 0, 'sample_duration_s': 1., 'range_km': 500., 'elevation_deg': 90., 'azimuth_deg': 0.,
        'visibility': 10., 'cloud_cover': 0., 'wind_speed_10m': 5.,
    }))
    assert result['L_extinction_dB'].iloc[0] == pytest.approx(-kim_extinction_db_per_km(10., 1550e-9))


def test_aperture_averaging_matches_itu_formula_in_micrometres():
    ratio = .3**2*np.sin(np.radians(30))/(2000*1.55)
    expected = 1/(1+1.1e7*ratio**(7/6))
    assert aperture_averaging_factor(.3, 1550e-9, np.radians(30), 2000) == pytest.approx(expected)


def test_aperture_scale_height_matches_independent_full_profile_moments():
    wind_sq = 5**2+33.11*5+360.31

    def profile(height):
        return (.00594*wind_sq/27**2*(1e-5*height)**10*np.exp(-height/1000)
                +2.7e-16*np.exp(-height/1500)+1.7e-14*np.exp(-height/100))

    moment56 = quad(lambda h: profile(h)*h**(5/6), 0, 20000,
                    epsabs=1e-20, epsrel=1e-10)[0]
    moment2 = quad(lambda h: profile(h)*h**2, 0, 20000,
                   epsabs=1e-20, epsrel=1e-10)[0]
    z0 = (moment2/moment56)**(6/7)
    expected_a = 1/(1+1.1e7*(.279**2*.5/(z0*1.55))**(7/6))
    expected_rytov = 2.253*(2*np.pi/1550e-9)**(7/6)*moment56/.5**(11/6)
    result = evaluate([50.], elevation=30.)
    assert result['Scintillation_rytov_variance'].iloc[0] == pytest.approx(expected_rytov, rel=1e-8)
    assert result['Scintillation_aperture_factor'].iloc[0] == pytest.approx(expected_a, rel=1e-8)
    assert result['Scintillation_log_variance'].iloc[0] == pytest.approx(expected_a*expected_rytov, rel=1e-8)


def test_larger_aperture_reduces_variance_without_creating_a_mean_power_loss():
    config = default_config()
    frame = pd.DataFrame(dict(timestamp=pd.date_range('2024-01-01', periods=1, tz='UTC'),
        pass_id=0, sample_duration_s=1., range_km=500., elevation_deg=30., azimuth_deg=0., visibility=50.,
        wind_speed_10m=5., cloud_cover=0.))
    small = LinkBudget(config, 'vgo').evaluate(frame)
    config['locations']['vgo']['gs_type'] = 'large_aperture'
    large = LinkBudget(config, 'vgo').evaluate(frame)
    assert small['Scintillation_rytov_variance'].iloc[0] == large['Scintillation_rytov_variance'].iloc[0]
    assert 0 < large['Scintillation_aperture_factor'].iloc[0] < small['Scintillation_aperture_factor'].iloc[0] < 1
    assert large['Scintillation_log_variance'].iloc[0] < small['Scintillation_log_variance'].iloc[0]
    for r in (small, large):  # Unit mean: no loss beyond the extinction
        assert r['Prx_atmosphere_dBm'].iloc[0] == r['Prx_ideal_dBm'].iloc[0] + r['L_extinction_dB'].iloc[0]


def test_scintillation_is_not_a_constant_attenuation():
    result = evaluate([50.], wind=100., elevation=1.)
    assert result['Scintillation_rytov_variance'].iloc[0] > 1
    assert result['Scintillation_rytov_above_one'].iloc[0]
    assert result['Scintillation_log_variance'].iloc[0] > 1  # no silent clipping
    # Turbulence reaches the mean power only through the capture of its image.
    assert result['Prx_atmosphere_dBm'].iloc[0] == result['Prx_ideal_dBm'].iloc[0] + result['L_extinction_dB'].iloc[0]


def test_unknown_aperture_averaging_is_rejected():
    with pytest.raises(ValueError, match='aperture_averaging'):
        evaluate([50.], atmosphere_changes={'scintillation': {'aperture_averaging': 'unknown'}})


def test_turbulence_profile_uses_height_above_ground_not_station_altitude():
    sea_level = evaluate([50.], station_alt=0.)
    mountain = evaluate([50.], station_alt=2400.)
    assert mountain['Scintillation_rytov_variance'].iloc[0] == sea_level['Scintillation_rytov_variance'].iloc[0]


def test_raised_terminal_starts_integration_above_ground():
    ground = evaluate([50.])['Scintillation_rytov_variance'].iloc[0]
    raised = evaluate([50.], atmosphere_changes={'scintillation': {'terminal_height_agl_m': 20.}})
    assert raised['Scintillation_rytov_variance'].iloc[0] < ground


def test_zenith_variance_matches_itu_p1622_table_2():
    # Table 2: sigma²_lnN = 0.10 at 1550 nm for C0 = 1.7e-14 and v_rms = 30 m/s.
    wind = (-33.11 + np.sqrt(33.11**2 - 4*(360.31 - 30**2)))/2
    result = evaluate([50.], wind=wind)
    assert result['Scintillation_rytov_variance'].iloc[0] == pytest.approx(.10, abs=.005)


def test_terminal_height_must_be_below_integration_top():
    with pytest.raises(ValueError, match='integration_top_m_agl must exceed'):
        evaluate([50.], atmosphere_changes={'scintillation': {'terminal_height_agl_m': 20000.}})
