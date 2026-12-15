"""Orbit summary from the element sets of a satellite."""

import numpy as np
import pandas as pd
import pytest

from link_budget.reporting.orbits import element_set_orbits, mean_sun_right_ascension_deg, orbit_summary


def element_set(epoch, raan_deg, mean_motion=15.0, inclination=97.5):
    return {'EPOCH': epoch, 'RA_OF_ASC_NODE': raan_deg, 'MEAN_MOTION': mean_motion, 'INCLINATION': inclination}


def test_node_at_the_mean_sun_is_at_noon():
    epoch = '2024-03-20T00:00:00'
    sun = float(mean_sun_right_ascension_deg(pd.Timestamp(epoch, tz='UTC').to_julian_date()))
    table = element_set_orbits([element_set(epoch, sun), element_set(epoch, (sun + 90) % 360)])
    assert table['ltan_h'].tolist() == pytest.approx([12., 18.])
    # 15 revolutions per day: semi-major axis of about 6945 km, some 567 km above the equator.
    assert table['altitude_km'][0] == pytest.approx(566.9, abs=.5)


def test_the_ltan_range_wraps_around_midnight():
    sun = float(mean_sun_right_ascension_deg(pd.Timestamp('2024-01-01', tz='UTC').to_julian_date()))
    records = [element_set('2024-01-01T00:00:00', (sun + 180 + offset) % 360) for offset in (-7.5, 0., 7.5)]
    records.append(element_set('2025-06-01T00:00:00', sun))  # Outside the period
    summary = orbit_summary(records, pd.Timestamp('2024-01-01', tz='UTC'), pd.Timestamp('2025-01-01', tz='UTC'))
    assert summary['element_sets'] == 3
    assert (summary['ltan_from_h'], summary['ltan_to_h']) == pytest.approx((23.5, .5))
    assert summary['ltan_span_h'] == pytest.approx(1.)
    assert np.isfinite(summary['altitude_min_km'])


def test_a_period_without_element_sets_has_no_summary():
    with pytest.raises(ValueError, match='No element sets'):
        orbit_summary([element_set('2020-01-01T00:00:00', 0.)], pd.Timestamp('2024-01-01', tz='UTC'),
                      pd.Timestamp('2025-01-01', tz='UTC'))
