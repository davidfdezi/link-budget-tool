"""Fixed-rate transmission rule, separate from the receiver sensitivity model."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedPowerThreshold:
    """Fixed line rate qualified by detector mean power at a stated sensitivity.

    The output is qualified line-rate volume, not error-free decoded payload.
    """

    data_rate_bps: float
    sensitivity_w: float

    def __post_init__(self):
        if not np.isfinite(self.data_rate_bps) or self.data_rate_bps <= 0:
            raise ValueError('data_rate_bps must be finite and positive')
        if not np.isfinite(self.sensitivity_w) or self.sensitivity_w <= 0:
            raise ValueError('sensitivity_w must be finite and positive')

    def rates_mbps(self, signal_power_w):
        power = np.asarray(signal_power_w, dtype=float)
        if not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError('Detector signal power must be finite and nonnegative (W)')
        return np.where(power >= self.sensitivity_w, self.data_rate_bps / 1e6, 0.)
