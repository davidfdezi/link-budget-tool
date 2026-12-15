"""Turbulence of the downlink: Hufnagel-Valley moments, Rytov variance and aperture averaging.

The refractive-index structure parameter follows the Hufnagel-Valley profile of
ITU-R P.1621-2 (07/2015), eq. 6, with heights above local ground, so the profile
is the same at every station:

  Cn²(h) = 0.00594*(v/27)²*(1e-5*h)**10*exp(-h/1000) + 2.7e-16*exp(-h/1500) + C0*exp(-h/100)

where v is the RMS wind along the path from the 10 m ground wind v_g (eq. 5),
v² = v_g² + 33.11*v_g + 360.31. The profile is linear in v², so each height
moment integral (h-h0)**n * Cn²(h) dh from the terminal height h0 splits into a
part that scales with v² and a static part, integrated once per configuration.

The downlink log-irradiance variance and its aperture averaging follow ITU-R
P.1622-1 (08/2022), eqs. 4b and 6-8 (moment 5/6 for the Rytov variance, moment
2 for the scale height); moment 0 gives the Fried parameter (seeing.py).
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import pi
from scipy.integrate import quad

from link_budget.core.config import number

# ITU-R P.1621-2, eq. 6: Hufnagel-Valley terms (heights in metres above ground).
HV_WIND_COEFFICIENT = .00594  # High-altitude wind term, scaled by (v/HV_REFERENCE_WIND_M_S)²
HV_REFERENCE_WIND_M_S = 27
HV_WIND_HEIGHT_SCALE_PER_M = 1e-5  # The wind term grows as (1e-5*h)**10
HV_WIND_DECAY_M = 1000
HV_TROPOSPHERE_CN2 = 2.7e-16  # m^(-2/3)
HV_TROPOSPHERE_DECAY_M = 1500
HV_GROUND_DECAY_M = 100  # Decay of the ground term C0
# ITU-R P.1621-2, eq. 5: RMS wind squared from the 10 m ground wind v_g, v_g² + 33.11*v_g + 360.31.
WIND_RMS_LINEAR_M_S = 33.11
WIND_RMS_CONSTANT_M2_S2 = 360.31
# ITU-R P.1622-1, eq. 4b: downlink Rytov variance 2.253*k**(7/6)*moment(5/6)/sin(elevation)**(11/6).
RYTOV_COEFFICIENT = 2.253
# ITU-R P.1622-1, eq. 7: 1.1e7 with the wavelength in micrometres is 1.1 in SI units.
APERTURE_AVERAGING_COEFFICIENT = 1.1
# Moment orders: the Fried parameter, the Rytov variance and the turbulence scale height.
FRIED_ORDER, RYTOV_ORDER, SCALE_HEIGHT_ORDER = 0, 5/6, 2
# Absolute tolerances of the two parts of each moment, below their magnitudes.
WIND_TOLERANCE, STATIC_TOLERANCE, RELATIVE_TOLERANCE = 1e-22, 1e-20, 1e-8


def wind_rms_squared(ground_wind_m_s):
    """Squared RMS wind along the path (m²/s²) from the 10 m ground wind (m/s)."""
    return ground_wind_m_s**2 + WIND_RMS_LINEAR_M_S * ground_wind_m_s + WIND_RMS_CONSTANT_M2_S2


@dataclass(frozen=True)
class TurbulenceMoments:
    """Height moments of the Cn² profile above the terminal, as (wind part, static part) per order.

    A disabled profile has zero moments: no Rytov variance, no aperture averaging."""

    parts: dict

    @classmethod
    def hufnagel_valley(cls, c0, terminal_height_m, top_m):
        """Moments of orders 0, 5/6 and 2 from the terminal height to the integration top (m above ground)."""
        def moments(power):
            def wind(h_m):
                return (HV_WIND_COEFFICIENT/HV_REFERENCE_WIND_M_S**2*(HV_WIND_HEIGHT_SCALE_PER_M*h_m)**10
                        * np.exp(-h_m/HV_WIND_DECAY_M)*(h_m-terminal_height_m)**power)

            def static(h_m):
                return ((HV_TROPOSPHERE_CN2*np.exp(-h_m/HV_TROPOSPHERE_DECAY_M)+c0*np.exp(-h_m/HV_GROUND_DECAY_M))
                        * (h_m-terminal_height_m)**power)

            return (quad(wind, terminal_height_m, top_m, epsabs=WIND_TOLERANCE, epsrel=RELATIVE_TOLERANCE)[0],
                    quad(static, terminal_height_m, top_m, epsabs=STATIC_TOLERANCE, epsrel=RELATIVE_TOLERANCE)[0])

        return cls({order: moments(order) for order in (FRIED_ORDER, RYTOV_ORDER, SCALE_HEIGHT_ORDER)})

    @classmethod
    def none(cls):
        return cls(dict.fromkeys((FRIED_ORDER, RYTOV_ORDER, SCALE_HEIGHT_ORDER), (0., 0.)))

    def moment(self, order, wind_rms_sq):
        """Moment of the profile for each sample's squared RMS wind."""
        wind, static = self.parts[order]
        return wind_rms_sq*wind + static


def rytov_variance(wavelength_m, rytov_moment, elevation_rad):
    """ITU-R P.1622-1 eq. 4b: downlink log-irradiance variance of a point receiver."""
    wavenumber = 2 * pi / wavelength_m
    return RYTOV_COEFFICIENT * wavenumber**(7/6) * rytov_moment / np.sin(elevation_rad)**(11/6)


def scale_height_m(rytov_moment, scale_height_moment):
    """ITU-R P.1622-1 eq. 6: turbulence scale height from the moments of orders 2 and 5/6."""
    return (scale_height_moment/rytov_moment)**(6/7)


def aperture_averaging_factor(diameter_m, wavelength_m, elevation_rad, scale_height_m):
    """ITU-R P.1622-1 eq. 7 in SI units, using a circular unobscured aperture.

    Its 1.1e7 coefficient with wavelength in micrometres becomes 1.1 in SI:
    the 7/6 power applies to the dimensionless ratio, not to the denominator.
    """
    diameter_m = number({'diameter_m': diameter_m}, 'diameter_m', 'aperture averaging', above=0)
    wavelength_m = number({'wavelength_m': wavelength_m}, 'wavelength_m', 'aperture averaging', above=0)
    elevation_rad = np.asarray(elevation_rad, dtype=float)
    scale_height_m = np.asarray(scale_height_m, dtype=float)
    if (not np.isfinite(elevation_rad).all() or np.any(elevation_rad <= 0)
            or np.any(elevation_rad > np.pi/2)):
        raise ValueError('aperture averaging requires elevation_rad in (0, pi/2]')
    if not np.isfinite(scale_height_m).all() or np.any(scale_height_m <= 0):
        raise ValueError('aperture averaging requires positive finite scale_height_m')
    ratio = diameter_m**2*np.sin(elevation_rad)/(scale_height_m*wavelength_m)
    return 1/(1+APERTURE_AVERAGING_COEFFICIENT*ratio**(7/6))
