"""Sun geometry, daytime sky background and Sun exclusion."""

import numpy as np
import pandas as pd
import pytest

from link_budget.link.channel.background import (
    angular_separation_deg,
    ApdBackgroundPenalty,
    field_of_view_sr,
    sky_radiance,
    sun_elevation_azimuth_deg,
)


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
