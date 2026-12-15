"""Sun geometry and daytime sky-background sensitivity penalty at 1550 nm.

Sky radiance and the APD receiver model follow D. Giggenbach, "Free-Space
Optical Data Receivers with Avalanche Detectors for Satellite Downlinks
Regarding Background Light", Sensors 22(18), 6773 (2022),
https://doi.org/10.3390/s22186773: table 1 (blue-sky radiance at 1550 nm),
equation 22 (background power), equation 18 (OOK Q factor with background)
and table A1 (APD front-end parameters).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erfcinv

ELEMENTARY_CHARGE = 1.602176634e-19

# Table 1: blue-sky spectral radiance at 1550 nm, W/(m²·nm·sr), versus LOS elevation.
SKY_ELEVATION_DEG = np.array([0., 30., 90.])
SKY_RADIANCE = np.array([25e-3, 2.0e-3, 1.2e-3])

# Table A1: InGaAs APD front end (responsivity, multiplied dark current,
# ionization ratio, input noise current density). Bandwidth is half the bit rate.
APD_RESPONSIVITY_A_W = 1.0
APD_DARK_CURRENT_A = 2.5e-9
APD_IONIZATION_RATIO = .2
APD_NOISE_A_SQRT_HZ = 2.1e-12


def mean_sun_longitude_deg(days_since_j2000):
    """Mean longitude of the Sun (degrees in [0, 360)), which is also the right ascension of the mean Sun
    (Astronomical Almanac, low-precision formulae)."""
    return (280.460 + 0.9856474*days_since_j2000) % 360


def sun_elevation_azimuth_deg(timestamps, lat_deg, lon_deg):
    """Low-precision apparent Sun position (Astronomical Almanac, about 0.01°).

    Azimuth is measured from north towards east. Refraction is not applied.
    """
    times = pd.to_datetime(pd.Series(timestamps), utc=True)
    # Days since J2000.0 (2000-01-01 12:00 UTC); the UTC/TT offset is negligible here.
    n = ((times - pd.Timestamp('2000-01-01 12:00', tz='UTC'))/pd.Timedelta(days=1)).to_numpy(dtype=float)
    mean_longitude = np.radians(mean_sun_longitude_deg(n))
    anomaly = np.radians((357.528 + 0.9856003*n) % 360)
    ecliptic = mean_longitude + np.radians(1.915*np.sin(anomaly) + .020*np.sin(2*anomaly))
    obliquity = np.radians(23.439 - 4e-7*n)
    right_ascension = np.arctan2(np.cos(obliquity)*np.sin(ecliptic), np.cos(ecliptic))
    declination = np.arcsin(np.sin(obliquity)*np.sin(ecliptic))
    sidereal = np.radians((280.46061837 + 360.98564736629*n + lon_deg) % 360)
    hour_angle = sidereal - right_ascension
    lat = np.radians(lat_deg)
    elevation = np.arcsin(np.sin(lat)*np.sin(declination)
                          + np.cos(lat)*np.cos(declination)*np.cos(hour_angle))
    azimuth = np.arctan2(-np.sin(hour_angle),
                         np.tan(declination)*np.cos(lat) - np.sin(lat)*np.cos(hour_angle))
    return np.degrees(elevation), np.degrees(azimuth) % 360


def angular_separation_deg(el1, az1, el2, az2):
    el1, az1, el2, az2 = (np.radians(np.asarray(v, dtype=float)) for v in (el1, az1, el2, az2))
    cosine = np.sin(el1)*np.sin(el2) + np.cos(el1)*np.cos(el2)*np.cos(az1-az2)
    return np.degrees(np.arccos(np.clip(cosine, -1., 1.)))


def sky_radiance(elevation_deg):
    """Blue-sky radiance, log-interpolated in LOS elevation between table 1 points."""
    return np.exp(np.interp(elevation_deg, SKY_ELEVATION_DEG, np.log(SKY_RADIANCE)))


def field_of_view_sr(detector_diameter_m, focal_length_m):
    """Solid angle of the cone subtended by the circular detector."""
    half_angle = detector_diameter_m/focal_length_m/2
    return 2*np.pi*(1-np.cos(half_angle))


class ApdBackgroundPenalty:
    """Required-power ratio with/without background, at optimal APD gain.

    Equation 18 with table A1 parameters gives only a relative penalty; it is
    applied to the separately measured no-background sensitivity anchor.
    """

    def __init__(self, data_rate_bps, target_ber):
        self.bandwidth_hz = data_rate_bps/2
        self.q_target = np.sqrt(2)*erfcinv(2*target_ber)
        self._grid_w = np.logspace(-14, -6, 81)
        reference = self._required_power_w(0.)
        self._penalty_db = 10*np.log10([self._required_power_w(p)/reference for p in self._grid_w])

    def _q_factor(self, signal_w, background_w, gain):
        k, b, q = APD_IONIZATION_RATIO, self.bandwidth_hz, ELEMENTARY_CHARGE
        excess = k*gain + (1-k)*(2-1/gain)
        thermal = APD_NOISE_A_SQRT_HZ**2*b
        shot = 2*q*gain**2*excess*b
        zero = np.sqrt(shot*(APD_RESPONSIVITY_A_W*background_w + APD_DARK_CURRENT_A) + thermal)
        one = np.sqrt(shot*(APD_RESPONSIVITY_A_W*(2*signal_w + background_w)
                            + APD_DARK_CURRENT_A) + thermal)
        return gain*APD_RESPONSIVITY_A_W*2*signal_w/(zero+one)

    def _required_power_w(self, background_w):
        def best_q(signal_w):
            return -minimize_scalar(lambda m: -self._q_factor(signal_w, background_w, m),
                                    bounds=(1., 200.), method='bounded').fun
        return brentq(lambda p: best_q(p)-self.q_target, 1e-15, 1e-3, xtol=1e-18, rtol=1e-10)

    def penalty_db(self, background_w):
        power = np.asarray(background_w, dtype=float)
        if np.isnan(power).any() or np.any(power < 0):
            raise ValueError('Background power must be nonnegative')
        if np.any(power > self._grid_w[-1]):
            raise ValueError('Background power exceeds the tabulated APD model range')
        log_power = np.log10(np.maximum(power, self._grid_w[0]))
        penalty = np.interp(log_power, np.log10(self._grid_w), self._penalty_db)
        return np.where(power > 0, np.maximum(penalty, 0.), 0.)


def background_throughput_m2_sr(diameter_m, obscuration_ratio, optical_efficiency, detector_diameter_m,
                                focal_length_m):
    """Equation 22 without radiance and filter bandwidth: collecting area, detector field of view and
    receive-optics transmission (m²·sr)."""
    area_m2 = np.pi*(diameter_m/2)**2*(1-obscuration_ratio**2)
    return area_m2*field_of_view_sr(detector_diameter_m, focal_length_m)*optical_efficiency


class SkyBackground:
    """Daytime blue-sky background at the detector and the sensitivity penalty it causes.

    The background is a sensitivity penalty, not a power loss; samples closer to
    the Sun than the exclusion angle are flagged for removal from the real scenario.
    """

    def __init__(self, settings, throughput_m2_sr, data_rate_bps, target_ber):
        self.filter_bandwidth_nm = settings.filter_bandwidth_nm
        self.sun_exclusion_deg = settings.sun_exclusion_deg
        self.throughput_m2_sr = throughput_m2_sr
        self.penalty = ApdBackgroundPenalty(data_rate_bps, target_ber)

    def evaluate(self, elevation_deg, azimuth_deg, sun_elevation_deg, sun_azimuth_deg):
        """Sun separation (deg), background power (W), penalty (dB) and Sun exclusion of each sample."""
        daylight = np.asarray(sun_elevation_deg) > 0
        separation = angular_separation_deg(elevation_deg, azimuth_deg, sun_elevation_deg, sun_azimuth_deg)
        power_w = np.where(daylight, sky_radiance(np.asarray(elevation_deg, dtype=float))
                           * self.filter_bandwidth_nm*self.throughput_m2_sr, 0.)
        excluded = daylight & (separation < self.sun_exclusion_deg)
        return separation, power_w, self.penalty.penalty_db(power_w), excluded
