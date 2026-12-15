"""Optical downlink budget of one station at every sample of its passes.

Each sample is evaluated in five scenarios, which suffix its columns: `ideal`,
`pointing`, `atmosphere`, `weather` and `real`; see the README.
The mean detector power of a scenario is the transmitter EIRP plus, in dB:

- free-space loss and receive-aperture gain, times the receive-optics transmission;
- aligned detector clipping of the focal-plane image (all scenarios);
- mean TX and RX pointing losses (pointing, real);
- Kim extinction through a layer above the station (atmosphere, weather, real).
  Scintillation has unit mean: it adds no mean loss, only the fades of the outage.

The daytime sky background raises the receiver threshold from the atmosphere
scenario on. A scenario's rate is the line rate during the fraction of time the
power exceeds the threshold (fade_model outage: closed form under scintillation
and TX jitter fades; mean_power: the full rate when the mean power reaches it).
Clouds weight the rate of the weather and real scenarios by the clear-sky
fraction; the real scenario also loses the acquisition time at the start of each
pass and the samples near the Sun. Received power is conditional on clear sky.

The physical terms are the functions of the channel and terminal modules and of
this module; `LinkBudget.evaluate` only composes them.
"""

import numpy as np
import pandas as pd
from scipy.constants import pi

from link_budget.core.results import SCENARIOS
from link_budget.link.channel.atmosphere import (
    clear_sky_fraction,
    extinction_layer_depth_km,
    extinction_loss_db,
)
from link_budget.link.channel.background import background_throughput_m2_sr, SkyBackground, sun_elevation_azimuth_deg
from link_budget.link.channel.fading import outage_probability
from link_budget.link.channel.seeing import fried_parameter_m
from link_budget.link.channel.turbulence import (
    aperture_averaging_factor,
    FRIED_ORDER,
    RYTOV_ORDER,
    rytov_variance,
    scale_height_m,
    SCALE_HEIGHT_ORDER,
    TurbulenceMoments,
    wind_rms_squared,
)
from link_budget.link.configuration import link_configuration

SKY_SCENARIOS = ('atmosphere', 'weather', 'real')  # Background raises their threshold
CLOUD_SCENARIOS = ('weather', 'real')  # Weighted by the clear-sky fraction
OPERATIONAL_SCENARIO = 'real'  # Loses the acquisition time and the samples near the Sun
# Smallest linear power ratio written in dB (-300 dB), so that zero power stays finite.
POWER_RATIO_FLOOR = 1e-30
# Slack for sample durations that are sums of floating-point steps.
DURATION_TOLERANCE_S = 1e-9
REQUIRED_INPUTS = ['range_km', 'elevation_deg', 'visibility', 'wind_speed_10m', 'cloud_cover']


def ratio_db(ratio):
    """Linear power ratio in dB, floored at POWER_RATIO_FLOOR."""
    return 10 * np.log10(np.maximum(ratio, POWER_RATIO_FLOOR))


def dbm_to_w(power_dbm):
    return 10**((power_dbm - 30) / 10.0)


def free_space_loss_db(distance_m, wavelength_m):
    """Friis free-space loss (lambda/(4*pi*d))² in dB, between isotropic antennas."""
    return ratio_db((wavelength_m / (4 * pi * distance_m))**2)


def receive_gain_db(diameter_m, obscuration_ratio, wavelength_m):
    """Gain of a circular aperture with a central obscuration (diameter ratio): (pi*D/lambda)²*(1-ratio²)."""
    rx_area_factor = 1 - (obscuration_ratio**2)
    return 10 * np.log10(((pi * diameter_m) / wavelength_m)**2 * rx_area_factor)


def scintillation(turbulence, wavelength_m, aperture_diameter_m, averaging, wind_rms_sq, elevation_rad):
    """Rytov variance, aperture-averaging factor and log-irradiance variance of each sample."""
    rytov_moment = turbulence.moment(RYTOV_ORDER, wind_rms_sq)
    rytov = rytov_variance(wavelength_m, rytov_moment, elevation_rad)
    factor = np.ones(len(rytov))
    if averaging:
        height = scale_height_m(rytov_moment, turbulence.moment(SCALE_HEIGHT_ORDER, wind_rms_sq))
        factor = aperture_averaging_factor(aperture_diameter_m, wavelength_m, elevation_rad, height)
    return rytov, factor, factor*rytov


def outage_fractions(powers_w, configuration, log_variance):
    """Fraction of time below the sensitivity in each scenario (columns in the order of SCENARIOS).

    `powers_w` are the mean detector powers with the background penalty applied
    as an equivalent power reduction. Under fade_model outage the mean TX pointing
    loss is replaced by its static (bias) part and the jitter fade, and the
    scintillation fades act from the atmosphere scenario on.
    """
    transmission, transmitter = configuration.transmission, configuration.transmitter
    line_rate_mbps = transmission.data_rate_bps / 1e6
    outage = 1 - transmission.rates_mbps(powers_w) / line_rate_mbps
    if configuration.fade_model != 'outage':
        return outage
    beta = transmitter.pointing_fade_exponent
    random_pointing_db = transmitter.mean_pointing_loss_db - transmitter.static_pointing_loss_db
    fades = {'ideal': (0., np.inf), 'pointing': (0., beta), 'atmosphere': (log_variance, np.inf),
             'weather': (log_variance, np.inf), 'real': (log_variance, beta)}
    for index, scenario in enumerate(SCENARIOS):
        variance, exponent = fades[scenario]
        peak = powers_w[:, index]
        if np.isfinite(exponent):
            peak = peak * 10**(random_pointing_db/10)
        with np.errstate(divide='ignore', over='ignore'):  # Zero/denormal power: certain outage
            ratio = np.divide(configuration.receiver.sensitivity_w, peak)
        outage[:, index] = outage_probability(ratio, variance, exponent)
    return outage


def acquisition_fraction(samples, acquisition_time_s):
    """Usable part of each sample after the acquisition time at the start of its pass."""
    if acquisition_time_s == 0:
        return np.ones(len(samples))
    if 'pass_id' not in samples:
        raise ValueError('acquisition_time_s requires the pass_id of each sample; propagate the passes again')
    start = samples.groupby('pass_id')['timestamp'].transform('min')
    durations = samples['sample_duration_s'].to_numpy()
    elapsed_end = (samples['timestamp']-start).dt.total_seconds().to_numpy() + durations
    return np.clip((elapsed_end-acquisition_time_s)/durations, 0., 1.)


def checked_samples(samples, configuration):
    """Copy of the samples with UTC timestamps, after checking their intervals and inputs.

    Durations are explicit: no time is inferred across missing rows.
    """
    df = samples.copy()
    if 'sample_duration_s' not in df:
        raise ValueError('Missing sample_duration_s; propagate the passes again')
    timestamps = pd.to_datetime(df['timestamp'], utc=True)
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing or not timestamps.is_unique:
        raise ValueError('Sample timestamps must be valid, ordered and unique')
    durations = df['sample_duration_s'].to_numpy(dtype=float)
    if not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError('sample_duration_s must be finite and positive')
    if np.any(durations > configuration.max_sample_duration_s + DURATION_TOLERANCE_S):
        raise ValueError('sample_duration_s exceeds the configured sampling step')
    remaining = (configuration.period_end - timestamps).dt.total_seconds().to_numpy()
    if (timestamps < configuration.period_start).any() or np.any(durations > remaining + DURATION_TOLERANCE_S):
        raise ValueError('Sample intervals must lie inside the simulation period')
    gaps = timestamps.diff().dt.total_seconds().to_numpy()[1:]
    if np.any(durations[:-1] > gaps + DURATION_TOLERANCE_S):
        raise ValueError('Sample intervals must not overlap')
    df['timestamp'] = timestamps
    df['sample_duration_s'] = durations

    if not np.isfinite(df[REQUIRED_INPUTS].to_numpy(dtype=float)).all():
        raise ValueError('Link inputs must be finite, including weather data')
    if not df['cloud_cover'].between(0, 100).all():
        raise ValueError('cloud_cover must be between 0 and 100 percent')
    if not (df['range_km'] > 0).all():
        raise ValueError('range_km must be positive')
    if not ((df['elevation_deg'] > 0) & (df['elevation_deg'] <= 90)).all():
        raise ValueError('elevation_deg must lie in (0, 90]')
    if (df['wind_speed_10m'] < 0).any():
        raise ValueError('wind_speed_10m must be nonnegative (m/s)')
    if configuration.background is not None and 'azimuth_deg' not in df:
        raise ValueError('daytime_sky background requires the satellite azimuth; propagate the passes again')
    return df


class LinkBudget:
    """Link budget of one station; the terms that do not change between samples are computed once."""

    def __init__(self, config: dict, station_id: str):
        self.configuration = c = link_configuration(config, station_id)
        self.rx_gain_db = receive_gain_db(c.rx_diameter_m, c.rx_obscuration_ratio, c.wavelength_m)
        atmosphere = c.atmosphere
        self.turbulence = (TurbulenceMoments.hufnagel_valley(
            atmosphere.cn2_reference, atmosphere.terminal_height_agl_m, atmosphere.integration_top_m_agl)
            if atmosphere.scintillation_enabled else TurbulenceMoments.none())
        self.extinction_depth_km = extinction_layer_depth_km(atmosphere, c.altitude_m)
        self.background = None
        if c.background is not None:
            throughput = background_throughput_m2_sr(
                c.rx_diameter_m, c.rx_obscuration_ratio, c.rx_optical_efficiency,
                c.background.detector_diameter_m, c.background.focal_length_m)
            self.background = SkyBackground(c.background, throughput, c.data_rate_bps, c.receiver.target_ber)

    def evaluate(self, samples: pd.DataFrame) -> pd.DataFrame:
        """Per-sample losses, powers, margins, outage, rates and volumes, added to the samples.

        Units are in the column names, except cloud cover in percent, visibility in km
        and wind speed in m/s; each sample has its explicit sample_duration_s.
        Data_*_Mbps are rates and Data_*_Mbit volumes per sample.
        Margins are mean power relative to the sensitivity (penalized by the
        background in the sky scenarios), not an SNR or BER.
        """
        c = self.configuration
        df = checked_samples(samples, c)
        df['clear_sky_fraction'] = clear_sky_fraction(df['cloud_cover'].astype(float), c.atmosphere)

        range_m = df['range_km'].values.astype(float) * 1000.0
        elevation_rad = np.radians(df['elevation_deg'].values.astype(float))
        wind_rms_sq = wind_rms_squared(df['wind_speed_10m'].values.astype(float))
        if c.atmosphere.scintillation_enabled:
            df['Fried_parameter_m'] = fried_parameter_m(
                c.wavelength_m, self.turbulence.moment(FRIED_ORDER, wind_rms_sq), elevation_rad)

        # Pointing and detector capture: aligned clipping and the additional loss of RX pointing.
        df['L_tx_pointing_dB'] = np.full(len(df), -c.transmitter.mean_pointing_loss_db)
        aligned_db, rx_pointing_db = c.detector.losses_db(
            df['Fried_parameter_m'].to_numpy() if c.detector.requires_r0 else None)
        df['L_rx_collection_dB'] = -aligned_db
        df['L_rx_pointing_dB'] = -rx_pointing_db
        df['L_pointing_dB'] = df['L_tx_pointing_dB'] + df['L_rx_pointing_dB']

        df['L_fs_dB'] = free_space_loss_db(range_m, c.wavelength_m)
        df['L_extinction_dB'] = (extinction_loss_db(df['visibility'].values.astype(float), c.wavelength_m,
                                                    self.extinction_depth_km, elevation_rad)
                                 if c.atmosphere.extinction_enabled and self.extinction_depth_km != 0 else 0.0)

        rytov, averaging, log_variance = scintillation(
            self.turbulence, c.wavelength_m, c.rx_diameter_m,
            c.atmosphere.scintillation_enabled and c.atmosphere.aperture_averaging, wind_rms_sq, elevation_rad)
        df['Scintillation_rytov_variance'] = rytov
        df['Scintillation_aperture_factor'] = averaging
        df['Scintillation_log_variance'] = log_variance
        df['Scintillation_rytov_above_one'] = rytov > 1.  # Beyond the weak-fluctuation regime

        sun_elevation, sun_azimuth = sun_elevation_azimuth_deg(df['timestamp'], c.latitude_deg, c.longitude_deg)
        df['Sun_elevation_deg'] = sun_elevation
        df['Daylight'] = sun_elevation > 0
        penalty_db, sun_excluded = np.zeros(len(df)), np.zeros(len(df), dtype=bool)
        if self.background is not None:
            separation, background_w, penalty_db, sun_excluded = self.background.evaluate(
                df['elevation_deg'], df['azimuth_deg'], sun_elevation, sun_azimuth)
            df['Sun_separation_deg'] = separation
            df['Background_power_W'] = background_w
        df['Penalty_background_dB'] = penalty_db
        df['Sun_excluded'] = sun_excluded

        # Collected power precedes detector clipping, pointing and atmosphere.
        df['Prx_collected_dBm'] = (c.transmitter.eirp_dbm + df['L_fs_dB'] + self.rx_gain_db
                                   + ratio_db(c.rx_optical_efficiency))
        df['Prx_ideal_dBm'] = df['Prx_collected_dBm'] + df['L_rx_collection_dB']
        df['Prx_pointing_dBm'] = df['Prx_ideal_dBm'] + df['L_pointing_dB']
        df['Prx_atmosphere_dBm'] = df['Prx_ideal_dBm'] + df['L_extinction_dB']
        df['Prx_weather_dBm'] = df['Prx_atmosphere_dBm']  # Clouds weight time, not conditional power
        df['Prx_real_dBm'] = df['Prx_atmosphere_dBm'] + df['L_pointing_dB']

        # The background penalty is applied to qualification only, as an equivalent power reduction.
        powers_w = dbm_to_w(df[[f'Prx_{scenario}_dBm' for scenario in SCENARIOS]].to_numpy())
        sky = np.array([scenario in SKY_SCENARIOS for scenario in SCENARIOS])
        powers_w = powers_w * 10**(-np.outer(penalty_db, sky)/10)
        df[[f'Margin_{scenario}_dB' for scenario in SCENARIOS]] = c.receiver.margin_db(powers_w)
        outage = outage_fractions(powers_w, c, log_variance)
        line_rate_mbps = c.data_rate_bps / 1e6

        df['Acquisition_fraction'] = acquisition_fraction(df, c.acquisition_time_s)
        operational = df['Acquisition_fraction'].to_numpy() * ~sun_excluded
        for index, scenario in enumerate(SCENARIOS):
            df[f'Outage_{scenario}'] = outage[:, index]
            rate = line_rate_mbps * (1 - outage[:, index])
            if scenario == OPERATIONAL_SCENARIO:
                rate = rate * operational
            if scenario in CLOUD_SCENARIOS:
                rate = rate * df['clear_sky_fraction']
            df[f'Data_{scenario}_Mbps'] = rate
            df[f'Data_{scenario}_Mbit'] = rate * df['sample_duration_s']
        return df
