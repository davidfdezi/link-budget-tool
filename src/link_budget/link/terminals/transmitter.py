"""Independent transmitter power and far-field pattern models.

Gaussian convention: full-angle intensity FWHM, with gain 16*ln(2)/theta².
See Giggenbach et al., doi:10.1002/sat.1478, equation 10 and table V.
"""

import numpy as np

from link_budget.core.config import number


class GaussianFarFieldTransmitter:
    """Mean source power and a specified Gaussian far-field intensity pattern.

    Internal attenuation is applied once. Pointing combines a static boresight
    bias b with isotropic Gaussian angular jitter of radial RMS rho. The mean
    loss averages linear power; no random samples are drawn.
    """

    def __init__(self, wavelength_m, config):
        reference_wavelength = number(config, 'wavelength_m', 'transmitter', above=0)
        if not np.isclose(wavelength_m, reference_wavelength, rtol=1e-12, atol=0):
            raise ValueError('Transmitter profile wavelength does not match link wavelength')
        self.source_power_dbm = number(config, 'tx_power_dbm', 'transmitter')
        self.internal_loss_db = number(config, 'tx_internal_loss_db', 'transmitter', minimum=0)
        self.full_angle_fwhm_rad = number(config, 'tx_divergence_fwhm_rad', 'transmitter', above=0)
        if self.full_angle_fwhm_rad >= np.pi:
            raise ValueError('tx_divergence_fwhm_rad must be a small far-field angle')
        self.radial_rms_rad = number(config, 'tx_pointing_error_radial_rms_rad', 'transmitter', minimum=0)
        self.bias_rad = number(config, 'tx_pointing_bias_rad', 'transmitter', minimum=0)
        # Intensity exp(-a*r²), a = 4*ln(2)/FWHM², with r = |b + jitter| and
        # E[|jitter|²] = rho² = 2*sigma_axis². Average linear power first:
        # E[exp(-a*r²)] = exp(-a*b²/(1+a*rho²)) / (1+a*rho²).
        a = 4 * np.log(2) / self.full_angle_fwhm_rad**2
        spread = 1 + a * self.radial_rms_rad**2
        self.mean_pointing_loss_db = 10 / np.log(10) * (np.log(spread) + a * self.bias_rad**2 / spread)
        # Deterministic part kept in the on-axis power by the outage model; the
        # jitter fade P(I_p < x) = x**beta (see fading.py) holds only without bias.
        self.static_pointing_loss_db = 10 / np.log(10) * a * self.bias_rad**2
        self.pointing_fade_exponent = np.inf if self.radial_rms_rad == 0 else 1 / (a * self.radial_rms_rad**2)
        self.jitter_and_bias = self.radial_rms_rad > 0 and self.bias_rad > 0
        self.gain_db = 10 * np.log10(16 * np.log(2) / self.full_angle_fwhm_rad**2)
        self.eirp_dbm = self.source_power_dbm - self.internal_loss_db + self.gain_db


def build_transmitter(wavelength_m, config):
    number({'wavelength_m': wavelength_m}, 'wavelength_m', 'link', above=0)
    if config.get('model') != 'gaussian_far_field':
        raise ValueError('Transmitter model must be gaussian_far_field')
    return GaussianFarFieldTransmitter(wavelength_m, config)
