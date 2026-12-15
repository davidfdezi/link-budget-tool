"""Sun geometry, daytime sky background and Sun exclusion."""

import numpy as np
import pandas as pd
import pytest

from link_budget.link.budget import LinkBudget
from link_budget.link.channel.background import (
    angular_separation_deg,
    ApdBackgroundPenalty,
    field_of_view_sr,
    sky_radiance,
    sun_elevation_azimuth_deg,
)
from support import default_config


@pytest.mark.parametrize('stamp,elevation,azimuth', [
    ('2024-06-20T12:00:00Z', 69.791, 155.119), ('2024-12-21T09:30:00Z', 11.973, 137.795),
    ('2024-03-20T18:00:00Z', 7.923, 263.092)])
def test_sun_position_matches_jpl_de421_reference(stamp, elevation, azimuth):
    # Reference: Skyfield 1.49 apparent position from DE421 at Vigo campus.
    el, az = sun_elevation_azimuth_deg(pd.Series([pd.Timestamp(stamp)]), 42.16996, -8.68781)
    assert el[0] == pytest.approx(elevation, abs=.05)
    assert az[0] == pytest.approx(azimuth, abs=.05)


def test_background_geometry_follows_table_and_detector_cone():
    assert sky_radiance([0., 30., 90.]) == pytest.approx([25e-3, 2e-3, 1.2e-3])
    assert 2e-3 < sky_radiance(10.) < 25e-3
    assert field_of_view_sr(200e-6, 1.) == pytest.approx(np.pi*(100e-6)**2, rel=1e-6)
    assert angular_separation_deg(90., 0., 0., 123.) == pytest.approx(90.)


def test_background_penalty_is_zero_without_light_and_grows_with_it():
    penalty = ApdBackgroundPenalty(125e6, 1e-3)
    values = penalty.penalty_db([0., 1e-10, 1e-9, 1e-8, 5e-8])
    assert values[0] == 0. and np.all(np.diff(values) > 0)
    assert 2.5 < values[-1] < 5  # Order of the published ~3 dB at 50 nW


def samples(stamp, azimuth=0., elevation=60.):
    return pd.DataFrame(dict(
        timestamp=pd.date_range(stamp, periods=1, freq='s', tz='UTC'), pass_id=0,
        sample_duration_s=1., range_km=480., elevation_deg=elevation, azimuth_deg=azimuth,
        visibility=50., wind_speed_10m=3., cloud_cover=0.))


def test_daytime_penalty_raises_threshold_only_for_sky_scenarios():
    config = default_config()
    config['link']['acquisition_time_s'] = 0.
    budget = LinkBudget(config, 'vgo')
    night = budget.evaluate(samples('2024-06-20T23:00:00'))
    day = budget.evaluate(samples('2024-06-20T12:00:00', elevation=10.))
    assert not night['Daylight'].iloc[0] and night['Penalty_background_dB'].iloc[0] == 0.
    assert day['Daylight'].iloc[0] and day['Penalty_background_dB'].iloc[0] > 0.
    penalty = day['Penalty_background_dB'].iloc[0]
    for scenario in ('atmosphere', 'real'):
        assert day[f'Margin_{scenario}_dB'].iloc[0] == pytest.approx(
            day[f'Prx_{scenario}_dBm'].iloc[0]-10*np.log10(9.6e-6)-penalty)
    assert day['Margin_ideal_dB'].iloc[0] == pytest.approx(day['Prx_ideal_dBm'].iloc[0]-10*np.log10(9.6e-6))


def test_sun_exclusion_removes_only_real_volume_near_the_sun():
    config = default_config()
    config['link']['acquisition_time_s'] = 0.
    config['receiver']['background']['sun_exclusion_deg'] = 10.
    budget = LinkBudget(config, 'vgo')
    # Look 5° above the Sun's position at local noon of the summer solstice.
    near = budget.evaluate(samples('2024-06-20T12:00:00', azimuth=155.119, elevation=74.8))
    assert near['Sun_separation_deg'].iloc[0] < 10 and near['Sun_excluded'].iloc[0]
    assert near['Data_real_Mbps'].iloc[0] == 0. and near['Data_atmosphere_Mbps'].iloc[0] > 0.
    far = budget.evaluate(samples('2024-06-20T12:00:00', azimuth=335., elevation=60.))
    assert not far['Sun_excluded'].iloc[0] and far['Data_real_Mbps'].iloc[0] > 0.


@pytest.mark.parametrize('change,match', [
    (lambda c: c['receiver'].pop('background'), 'background'),
    (lambda c: c['receiver']['background'].update(model='unknown'), 'background'),
    (lambda c: c['receiver']['background'].update(filter_bandwidth_nm=0.), 'filter_bandwidth_nm'),
    (lambda c: c['receiver']['background'].pop('sun_exclusion_deg'), 'sun_exclusion_deg'),
])
def test_background_settings_are_explicit(change, match):
    config = default_config()
    change(config)
    with pytest.raises(ValueError, match=match):
        LinkBudget(config, 'vgo')
