"""End-to-end radiometric chain against the published OSIRISv1 link budget.

Giggenbach, Knopp and Fuchs (2023), doi:10.1002/sat.1478, table V and figure 10:
OSIRISv1 (1 W, -1 dB internal, 1 mrad FWHM, -3 dB pointing) on Flying Laptop
(595 km) into GSOC-OGS-1 (30 cm, 0.05 m² effective area, -4.1 dB Rx-internal).
The default transmitter is this table V terminal; only the ground optics change.
The table's atmosphere uses a zenith transmission of 0.89 instead of the Kim
model, so it is compared through the simulator's atmosphere-free powers plus the
published atmospheric term. Table values are rounded to 0.1 dB.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.constants import c, h

from link_budget.link.budget import LinkBudget
from support import default_config

ZENITH_TRANSMISSION = .89  # Table V, equation 16


def gsoc_budget():
    config = default_config()
    # Table V assumes a detector capturing the whole focal spot and no background: a
    # 1 µm image on a 1 cm detector without RX pointing error loses no power.
    config['receiver']['detector_geometry']['active_diameter_m'] = 1e-2
    config['receiver']['background']['model'] = 'none'
    area_ratio = .05/(np.pi*.15**2)  # Table III: 0.05 m² effective area of the 30 cm aperture
    config['ground_optics']['gsoc'] = dict(
        rx_optics_diameter_m=.3, rx_obscuration_ratio=float(np.sqrt(1-area_ratio)),
        rx_optical_efficiency=float(10**(-4.1/10)),
        focal_plane=dict(image_model='gaussian', effective_focal_length_m=1., spot_radius_1e2_m=1e-6),
        pointing=dict(radial_rms_rad=0.))
    config['locations']['gsoc'] = dict(name='GSOC-OGS-1', lat=48.08, lon=11.28, alt=600., gs_type='gsoc')
    config['link'].update(fade_model='mean_power', acquisition_time_s=0.)
    return LinkBudget(config, 'gsoc')


def evaluate(distance_km, elevation_deg):
    return gsoc_budget().evaluate(pd.DataFrame(dict(
        timestamp=pd.date_range('2024-01-01', periods=len(distance_km), freq='s', tz='UTC'),
        pass_id=0, sample_duration_s=1., range_km=distance_km, elevation_deg=elevation_deg,
        azimuth_deg=0., visibility=50., wind_speed_10m=3., cloud_cover=0.)))


def test_terminal_gains_match_table_v():
    budget = gsoc_budget()
    assert budget.configuration.transmitter.gain_db == pytest.approx(70.4, abs=.05)
    assert budget.configuration.transmitter.mean_pointing_loss_db == pytest.approx(3., abs=.05)
    assert budget.rx_gain_db == pytest.approx(114.2, abs=.05)


@pytest.mark.parametrize('distance,elevation,free_space_db,atmosphere_db,detector_dbm', [
    (1065., 30., -258.7, -1.0, -53.2), (595., 90., -253.7, -.5, -47.6)])
def test_detector_power_matches_table_v(distance, elevation, free_space_db, atmosphere_db, detector_dbm):
    result = evaluate([distance], [elevation])
    assert result['L_fs_dB'].iloc[0] == pytest.approx(free_space_db, abs=.05)
    assert atmosphere_db == pytest.approx(10*np.log10(ZENITH_TRANSMISSION)/np.sin(np.radians(elevation)), abs=.05)
    # Pointing scenario: TX pointing and Rx-internal losses, without atmosphere.
    assert result['Prx_pointing_dBm'].iloc[0] + atmosphere_db == pytest.approx(detector_dbm, abs=.1)


def test_received_power_span_matches_figure_10():
    # Figure 10 (no pointing loss): about 0.7 nW at 5° and 35 nW at zenith. The
    # 5° slant range follows equation 14 for 595 km and a 0.6 km station height.
    earth, orbit, station = 6371., 595., .6
    low = np.radians(5.)
    distance = (np.sqrt((earth+station)**2*np.sin(low)**2 + 2*(orbit-station)*(earth+station)
                        + (orbit-station)**2) - (earth+station)*np.sin(low))
    result = evaluate([distance, 595.], [5., 90.])
    atmosphere = 10*np.log10(ZENITH_TRANSMISSION)/np.sin(np.radians([5., 90.]))
    power_w = 10**((result['Prx_ideal_dBm'].to_numpy() + atmosphere - 30)/10)
    assert 10*np.log10(power_w/np.array([.7e-9, 35e-9])) == pytest.approx([0., 0.], abs=.4)


def test_sensitivity_anchor_matches_table_iv_photons_per_bit():
    # Table IV, APD-RFE100M: 9.6 nW at 125 Mbps equals 596 photons per bit.
    photons_per_bit = 9.6e-9/(125e6*h*c/1550e-9)
    assert photons_per_bit == pytest.approx(596, rel=.01)
