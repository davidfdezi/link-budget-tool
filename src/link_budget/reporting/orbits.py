"""Orbit of each satellite of a study, from the element sets it propagates.

The local time of the ascending node (LTAN) is the hour angle of the node from
the mean Sun plus 12 h. It stays nearly fixed for a sun-synchronous orbit and
sweeps the whole day for one that is not, so its range over the period tells
which passes each orbit offers at which local times.
"""

import numpy as np
import pandas as pd

from link_budget.link.channel.background import mean_sun_longitude_deg

ORBITS_TABLE = 'orbits'
EARTH_MU_KM3_S2 = 398600.4418  # WGS 84
EARTH_RADIUS_KM = 6378.137  # WGS 84 equatorial radius
J2000_JD = 2451545.0


def mean_sun_right_ascension_deg(julian_date):
    """Right ascension of the mean Sun (its mean longitude), degrees in [0, 360)."""
    return mean_sun_longitude_deg(np.asarray(julian_date) - J2000_JD)


def element_set_orbits(records):
    """Per element set (OMM fields): epoch, inclination, mean altitude above the equatorial
    radius and LTAN in hours."""
    frame = pd.DataFrame(records)
    epoch = pd.to_datetime(frame['EPOCH'], utc=True)
    julian_date = epoch.map(pd.Timestamp.to_julian_date).to_numpy()
    motion_rad_s = frame['MEAN_MOTION'].to_numpy(dtype=float) * 2 * np.pi / 86400
    semi_major_km = (EARTH_MU_KM3_S2 / motion_rad_s**2) ** (1 / 3)
    node_angle = (frame['RA_OF_ASC_NODE'].to_numpy(dtype=float) - mean_sun_right_ascension_deg(julian_date)) % 360
    return pd.DataFrame({'epoch': epoch, 'inclination_deg': frame['INCLINATION'].to_numpy(dtype=float),
                         'altitude_km': semi_major_km - EARTH_RADIUS_KM, 'ltan_h': (12 + node_angle / 15) % 24})


def orbit_summary(records, start, end):
    """Inclination, mean altitude and LTAN of the element sets with epochs in [start, end].
    The LTAN range is the smallest arc of the 24 h clock that holds every value."""
    sets = element_set_orbits(records)
    sets = sets[(sets['epoch'] >= start) & (sets['epoch'] <= end)]
    if sets.empty:
        raise ValueError('No element sets in the period')
    hours = np.sort(sets['ltan_h'].to_numpy())
    gaps = np.diff(np.append(hours, hours[0] + 24))
    widest = int(np.argmax(gaps))  # The arc outside the values starts after this one
    first, last = hours[(widest + 1) % len(hours)], hours[widest]
    return {'element_sets': len(sets), 'inclination_deg': sets['inclination_deg'].mean(),
            'altitude_min_km': sets['altitude_km'].min(), 'altitude_max_km': sets['altitude_km'].max(),
            'ltan_from_h': first, 'ltan_to_h': last, 'ltan_span_h': (last - first) % 24}
