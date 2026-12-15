"""Fried parameter and mean detector capture of the short-exposure turbulent image.

The image excludes centroid motion, which the RX tracking RMS represents. Using
the short-exposure (tilt-removed) OTF of Fried (1966), near-field form, for a
circular unobscured aperture of diameter D and normalized frequency x = nu*lambda/D:

  OTF(x) = T0(x) * exp(-3.44 * (D/r0)**(5/3) * x**(5/3) * (1 - x**(1/3)))
  T0(x)  = (2/pi) * (acos(x) - x*sqrt(1-x²)),  0 <= x <= 1

Unbiased isotropic Gaussian centroid displacement with radial RMS r (per-axis
sigma r/sqrt(2)) multiplies the OTF by exp(-2*pi²*s²*x²), s = (r/sqrt(2))*D/lambda.
Energy inside a detector of angular radius alpha (u = alpha*D/lambda) is

  EE = 2*pi*u * integral_0^1 OTF(x) * J1(2*pi*u*x) dx.

D. L. Fried, "Optical resolution through a randomly inhomogeneous medium for
very long and very short exposures", JOSA 56(10), 1372-1379 (1966).
"""

import numpy as np
from scipy.special import j1

_X = np.linspace(0., 1., 8001)
_DIFFRACTION_OTF = 2/np.pi*(np.arccos(_X) - _X*np.sqrt(1-_X**2))
# D/r0 support of the tabulated capture; larger ratios are rejected explicitly.
D_OVER_R0_MAX = 300.
_RATIOS = np.concatenate([[0.], np.logspace(-2, np.log10(D_OVER_R0_MAX), 241)])
# Standard plane-wave downlink form r0 = (0.423*k²*integral Cn² dh/sin(elevation))**(-3/5).
FRIED_COEFFICIENT = 0.423


def fried_parameter_m(wavelength_m, cn2_integral, elevation_rad):
    """Plane-wave downlink r0 = (0.423*k²*integral Cn² dh / sin(elevation))**(-3/5)."""
    k = 2*np.pi/wavelength_m
    integral = np.asarray(cn2_integral, dtype=float)
    with np.errstate(divide='ignore'):
        return (FRIED_COEFFICIENT*k**2*integral/np.sin(elevation_rad))**(-3/5)


def encircled_energy(diameter_over_r0, radius_diffraction_units, displacement_sigma_units=0.):
    """Fraction of image power inside the detector for each D/r0 value."""
    ratio = np.atleast_1d(np.asarray(diameter_over_r0, dtype=float))[:, None]
    otf = (_DIFFRACTION_OTF*np.exp(-3.44*ratio**(5/3)*_X**(5/3)*(1-_X**(1/3)))
           * np.exp(-2*np.pi**2*displacement_sigma_units**2*_X**2))
    u = radius_diffraction_units
    return 2*np.pi*u*np.trapezoid(otf*j1(2*np.pi*u*_X), _X, axis=1)


class SeeingDetectorCapture:
    """Aligned and mean capture of the turbulent image, tabulated against D/r0."""

    def __init__(self, wavelength_m, aperture_diameter_m, detector_radius_m,
                 focal_length_m, radial_rms_rad):
        diffraction_rad = wavelength_m/aperture_diameter_m
        self.aperture_diameter_m = aperture_diameter_m
        radius = detector_radius_m/focal_length_m/diffraction_rad
        sigma = radial_rms_rad/np.sqrt(2)/diffraction_rad
        self._aligned = encircled_energy(_RATIOS, radius)
        self._mean = encircled_energy(_RATIOS, radius, sigma)
        if np.any(self._aligned <= 0) or np.any(self._mean <= 0):
            raise ValueError('Receive image capture is outside the numerical range')

    def losses_db(self, r0_m):
        """Positive aligned clipping and additional RX-pointing losses (dB)."""
        ratio = self.aperture_diameter_m/np.asarray(r0_m, dtype=float)
        if not np.isfinite(ratio).all() or np.any(ratio < 0):
            raise ValueError('D/r0 must be finite and nonnegative')
        if np.any(ratio > D_OVER_R0_MAX):
            raise ValueError(f'D/r0 above {D_OVER_R0_MAX:.0f} is outside the tabulated seeing model')
        aligned = np.interp(ratio, _RATIOS, self._aligned)
        mean = np.interp(ratio, _RATIOS, self._mean)
        return -10*np.log10(np.minimum(aligned, 1.)), -10*np.log10(mean/aligned)
