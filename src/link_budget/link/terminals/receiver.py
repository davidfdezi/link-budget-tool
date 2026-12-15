"""Receiver qualified by a measured sensitivity at its test conditions."""

import numpy as np

from link_budget.core.config import number


class MeasuredSensitivityReceiver:
    """Mean detector-power threshold at the published measurement conditions.

    This model does not infer internal APD parameters or a noise/SNR budget.
    Sensitivity may only be used at the stated rate, wavelength and modulation.
    """

    def __init__(self, link, config):
        self.sensitivity_w = number(config, 'sensitivity_w', 'receiver', above=0)
        self.test_rate_bps = number(config, 'test_data_rate_bps', 'receiver', above=0)
        self.wavelength_m = number(config, 'wavelength_m', 'receiver', above=0)
        self.target_ber = number(config, 'target_uncoded_ber', 'receiver', above=0, maximum=1)
        for field, expected in [('data_rate_bps', self.test_rate_bps), ('wavelength_m', self.wavelength_m)]:
            value = number(link, field, 'link', above=0)
            if not np.isclose(value, expected, rtol=1e-12, atol=0):
                raise ValueError(f'Measured sensitivity is only supported at its test {field}; '
                                 'no interpolation or scaling is inferred')
        if config.get('modulation') != 'ook' or link.get('modulation') != config['modulation']:
            raise ValueError('Measured sensitivity requires matching ook modulation')
        if config.get('background_condition') != 'no_background':
            raise ValueError('Measured sensitivity requires its no_background test condition')

    def margin_db(self, signal_power_w):
        powers = np.asarray(signal_power_w, dtype=float)
        if not np.isfinite(powers).all() or np.any(powers < 0):
            raise ValueError('Detector signal power must be finite and nonnegative (W)')
        with np.errstate(divide='ignore'):
            return 10*np.log10(powers/self.sensitivity_w)
