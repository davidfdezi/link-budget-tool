"""Fraction of time a fading link stays below a fixed detector-power threshold.

Received power is P_peak * I_p * I_s, with independent unit-free fades:

- I_s: unit-mean lognormal scintillation, ln(I_s) ~ N(-sigma²/2, sigma²), where
  sigma² is the ITU-R P.1622-1 log-irradiance variance after aperture averaging.
- I_p: Gaussian-beam TX pointing fade exp(-4*ln(2)*r²/FWHM²) with unbiased
  isotropic Gaussian jitter. r² is exponential, so P(I_p < x) = x**beta with
  beta = FWHM²/(4*ln(2)*radial_rms²), and E[I_p] = beta/(beta+1).

P_peak is the power with the beam on axis and no scintillation. The outage
probability is P(I_p*I_s < t), with t = threshold/P_peak, in closed form.
"""

import numpy as np
from scipy.stats import norm


def outage_probability(threshold_ratio, log_variance, pointing_beta=np.inf):
    """Probability that the combined fade falls below threshold_ratio.

    threshold_ratio = sensitivity / P_peak (np.inf for zero peak power).
    pointing_beta = np.inf disables the pointing fade.
    With c = ln(t) and mu = -sigma²/2, conditioning on I_s gives
      P = Phi((c-mu)/sigma) + t**beta * exp(-beta*mu + beta²*sigma²/2)
          * Phi((mu - beta*sigma² - c)/sigma).
    """
    t, variance, beta = np.broadcast_arrays(
        np.asarray(threshold_ratio, dtype=float),
        np.asarray(log_variance, dtype=float),
        np.asarray(pointing_beta, dtype=float))
    if np.isnan(t).any() or np.any(t < 0):
        raise ValueError('threshold_ratio must be nonnegative')
    if not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError('log_variance must be finite and nonnegative')
    if np.isnan(beta).any() or np.any(beta <= 0):
        raise ValueError('pointing_beta must be positive')

    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        c = np.log(t)
        sigma = np.sqrt(variance)
        mu = -variance/2
        pointing_only = np.where(np.isinf(beta), (t > 1).astype(float),
                                 np.exp(beta*np.minimum(c, 0)))
        scintillation = norm.cdf((c-mu)/sigma)
        log_mixed = (beta*(c-mu) + beta**2*variance/2
                     + norm.logcdf((mu-beta*variance-c)/sigma))
        mixed = scintillation + np.where(np.isinf(beta), 0., np.exp(log_mixed))
        result = np.where(sigma > 0, mixed, pointing_only)
    result = np.where(np.isposinf(t), 1., np.where(t == 0, 0., result))
    return np.clip(result, 0., 1.)
