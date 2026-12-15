"""Aperture averaging of the downlink scintillation, ITU-R P.1622-1 (08/2022), eq. 7."""


import numpy as np

from link_budget.core.config import number

# ITU-R P.1622-1, eq. 7: 1.1e7 with the wavelength in micrometres is 1.1 in SI units.
APERTURE_AVERAGING_COEFFICIENT = 1.1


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
