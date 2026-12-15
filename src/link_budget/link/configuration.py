"""Configuration of the link of one station, parsed and validated in one place.

Every model choice and numerical input must be explicit, also for disabled
terms: unknown models, missing values and out-of-domain values raise an error,
and no substitute is inferred. The terminal blocks are read by their own models
(transmitter, receiver, receive optics); this module combines them with the link,
atmosphere, station and background settings and checks that they fit together.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from link_budget.core.config import number, simulation_bounds
from link_budget.link.terminals.receive_optics import build_detector_collection
from link_budget.link.terminals.receiver import MeasuredSensitivityReceiver
from link_budget.link.terminals.transmission import FixedPowerThreshold
from link_budget.link.terminals.transmitter import build_transmitter, GaussianFarFieldTransmitter

FADE_MODELS = ('mean_power', 'outage')
# Giggenbach (2022), Sensors 22(18) 6773, table 1: the sky radiance table is given at 1550 nm only.
SKY_RADIANCE_WAVELENGTH_M = 1550e-9


def _model_section(config, name, *models):
    section = config.get(name)
    if not isinstance(section, dict) or section.get('model') not in (*models, 'none'):
        raise ValueError(f'atmosphere.{name}.model must be {" or ".join(models)} or none')
    return section


def _extinction_layer(extinction):
    """Layer depth above the station (km) or layer top above sea level (km): exactly one."""
    given = [name for name in ('layer_depth_km', 'layer_top_km_asl') if name in extinction]
    if len(given) != 1:
        raise ValueError('atmosphere.extinction requires exactly one of layer_depth_km '
                         '(above each station) or layer_top_km_asl (above sea level)')
    value = number(extinction, given[0], 'atmosphere.extinction', minimum=0)
    return (value, None) if given[0] == 'layer_depth_km' else (None, value)


def _cloud_threshold(clouds):
    if clouds['model'] != 'cloud_cover_threshold':
        return None
    return number(clouds, 'clear_below_percent', 'atmosphere.clouds', above=0, maximum=100)


@dataclass(frozen=True)
class AtmosphereSettings:
    """Explicit scenario choices; empirical formula coefficients stay in code."""

    extinction_enabled: bool
    scintillation_enabled: bool
    clouds_enabled: bool
    extinction_depth_km: float | None  # Above each station; None when the top is fixed instead
    extinction_top_km_asl: float | None  # Above sea level: higher stations see less of the layer
    cloud_clear_below_percent: float | None  # None: cloud cover weights the rate as a probability
    cn2_reference: float
    terminal_height_agl_m: float
    integration_top_m_agl: float
    aperture_averaging: bool

    @classmethod
    def from_config(cls, config):
        if not isinstance(config, dict):
            raise ValueError('Explicit atmosphere configuration is required')
        extinction = _model_section(config, 'extinction', 'kim')
        scintillation = _model_section(config, 'scintillation', 'hufnagel_valley_rytov')
        clouds = _model_section(config, 'clouds', 'cloud_cover_fraction', 'cloud_cover_threshold')
        if scintillation.get('wind_model') != 'surface_empirical':
            raise ValueError('atmosphere.scintillation.wind_model must be surface_empirical')
        averaging = scintillation.get('aperture_averaging')
        if averaging not in ('itu_p1622', 'none'):
            raise ValueError('atmosphere.scintillation.aperture_averaging must be itu_p1622 or none')
        depth_km, top_km_asl = _extinction_layer(extinction)
        turbulence = 'atmosphere.scintillation'
        settings = cls(
            extinction_enabled=extinction['model'] != 'none',
            scintillation_enabled=scintillation['model'] != 'none',
            clouds_enabled=clouds['model'] != 'none',
            extinction_depth_km=depth_km,
            extinction_top_km_asl=top_km_asl,
            cloud_clear_below_percent=_cloud_threshold(clouds),
            cn2_reference=number(scintillation, 'cn2_reference_m_neg_two_thirds', turbulence, minimum=0),
            terminal_height_agl_m=number(scintillation, 'terminal_height_agl_m', turbulence, minimum=0),
            integration_top_m_agl=number(scintillation, 'integration_top_m_agl', turbulence, above=0),
            aperture_averaging=averaging != 'none',
        )
        if settings.scintillation_enabled and settings.integration_top_m_agl <= settings.terminal_height_agl_m:
            raise ValueError('integration_top_m_agl must exceed terminal_height_agl_m')
        return settings


@dataclass(frozen=True)
class BackgroundSettings:
    """Daytime sky background seen by the data detector."""

    filter_bandwidth_nm: float
    sun_exclusion_deg: float  # Real-scenario samples closer to the Sun are removed
    detector_diameter_m: float  # With the focal length, the field of view of the detector
    focal_length_m: float


@dataclass(frozen=True)
class LinkConfiguration:
    """Everything the link budget of one station reads from the configuration."""

    wavelength_m: float
    data_rate_bps: float
    fade_model: str
    acquisition_time_s: float
    max_sample_duration_s: float
    period_start: pd.Timestamp
    period_end: pd.Timestamp  # Exclusive
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    rx_diameter_m: float
    rx_obscuration_ratio: float  # Diameter ratio
    rx_optical_efficiency: float  # Up to the detector, excluding its capture
    atmosphere: AtmosphereSettings
    transmitter: GaussianFarFieldTransmitter
    receiver: MeasuredSensitivityReceiver
    transmission: FixedPowerThreshold
    detector: object  # Capture model of the focal-plane image (receive_optics)
    background: BackgroundSettings | None  # None without daytime sky background


def _background(receiver, optics, wavelength_m):
    """Daytime sky settings, or None when the background model is none."""
    background = receiver.get('background')
    if not isinstance(background, dict) or background.get('model') not in ('daytime_sky', 'none'):
        raise ValueError('receiver.background.model must be daytime_sky or none')
    if background['model'] == 'none':
        return None
    if not np.isclose(wavelength_m, SKY_RADIANCE_WAVELENGTH_M, rtol=1e-12, atol=0):
        raise ValueError('daytime_sky radiance table is only valid at 1550 nm')
    owner = 'receiver.background'
    return BackgroundSettings(
        filter_bandwidth_nm=number(background, 'filter_bandwidth_nm', owner, above=0),
        sun_exclusion_deg=number(background, 'sun_exclusion_deg', owner, minimum=0, maximum=180),
        # Already validated by the detector capture model, which requires both.
        detector_diameter_m=float(receiver['detector_geometry']['active_diameter_m']),
        focal_length_m=float(optics['focal_plane']['effective_focal_length_m']))


def link_configuration(config, station_id):
    """Parse and validate the link of `station_id` in a resolved run configuration."""
    link = config['link']
    wavelength_m = number(link, 'wavelength_m', 'link', above=0)
    data_rate_bps = number(link, 'data_rate_bps', 'link', above=0)
    fade_model = link.get('fade_model')
    if fade_model not in FADE_MODELS:
        raise ValueError(f'link.fade_model must be {" or ".join(FADE_MODELS)}')
    atmosphere = AtmosphereSettings.from_config(config.get('atmosphere'))

    transmitter = build_transmitter(wavelength_m, config['transmitter'])
    if config['transmitter'].get('modulation') != link.get('modulation'):
        raise ValueError('Transmitter and link modulation must match')
    if fade_model == 'outage' and transmitter.jitter_and_bias:
        raise ValueError('link.fade_model outage supports TX pointing bias or jitter, not both '
                         '(their combination is Rician, without the closed form used here)')

    receiver_config = config.get('receiver')
    if not isinstance(receiver_config, dict) or receiver_config.get('model') != 'measured_sensitivity':
        raise ValueError('Receiver model must be measured_sensitivity')
    receiver = MeasuredSensitivityReceiver(link, receiver_config)

    location = config['locations'][station_id]
    altitude_m = float(location['alt'])
    if not np.isfinite(altitude_m) or altitude_m < 0:
        raise ValueError('station altitude must be finite and nonnegative')
    optics = config['ground_optics'][location['gs_type']]
    owner = 'ground_optics'
    rx_diameter_m = number(optics, 'rx_optics_diameter_m', owner, above=0)
    obscuration = number(optics, 'rx_obscuration_ratio', owner, minimum=0) if 'rx_obscuration_ratio' in optics else 0.
    if obscuration >= 1:
        raise ValueError('ground_optics rx_obscuration_ratio must be below 1')
    detector = build_detector_collection(optics, receiver_config, wavelength_m, rx_diameter_m)
    if detector.requires_r0 and not atmosphere.scintillation_enabled:
        raise ValueError('short_exposure_seeing needs the Cn² profile of atmosphere.scintillation')

    resolution_hz = number(config['settings'], 'time_resolution_hz', 'settings', above=0)
    start, end = simulation_bounds(config)
    return LinkConfiguration(
        wavelength_m=wavelength_m,
        data_rate_bps=data_rate_bps,
        fade_model=fade_model,
        acquisition_time_s=number(link, 'acquisition_time_s', 'link', minimum=0),
        max_sample_duration_s=1.0 / resolution_hz,
        period_start=start,
        period_end=end,
        latitude_deg=float(location['lat']),
        longitude_deg=float(location['lon']),
        altitude_m=altitude_m,
        rx_diameter_m=rx_diameter_m,
        rx_obscuration_ratio=obscuration,
        rx_optical_efficiency=number(optics, 'rx_optical_efficiency', owner, above=0, maximum=1),
        atmosphere=atmosphere,
        transmitter=transmitter,
        receiver=receiver,
        transmission=FixedPowerThreshold(data_rate_bps, receiver.sensitivity_w),
        detector=detector,
        background=_background(receiver_config, optics, wavelength_m),
    )
