"""The steps of a run: resuming, reports and the command line."""
import json

import pandas as pd

from link_budget.core.datastore import DataStore
from link_budget.core.study import run_config
from link_budget.sources.weather import WeatherDownloader
from link_budget.workflow import steps
from link_budget.workflow.steps import run_weather_step
from support import default_config, network_study


def short_config(tmp_path):
    config = default_config(tmp_path)
    config['settings'].update(start_date='2024-01-01', end_date='2024-01-01')
    return config


def hourly_weather():
    return pd.DataFrame({'time': ['2024-01-01T00:00', '2024-01-01T01:00'], 'cloud_cover': [40., 40.],
                         'visibility': [50000., 50000.], 'wind_speed_10m': [5., 5.]})


def test_stored_weather_is_reused_unless_refreshed(tmp_path, monkeypatch):
    config = short_config(tmp_path)
    fetched = []

    def fetch(self, station_id, lat, lon):
        fetched.append(station_id)
        return hourly_weather()
    monkeypatch.setattr(WeatherDownloader, 'fetch_station_data', fetch)
    locations = {'vgo': config['locations']['vgo']}
    run_weather_step(config, locations)
    run_weather_step(config, locations)
    assert fetched == ['vgo']
    run_weather_step(config, locations, refresh=True)
    assert fetched == ['vgo', 'vgo']


def test_weather_is_shared_by_hardware_variants_but_not_coordinates(tmp_path):
    config = default_config(tmp_path)
    original = DataStore(config).weather_file('vgo')
    config['transmitter']['tx_power_dbm'] += 1
    assert DataStore(config).weather_file('vgo') == original
    config['settings']['weather_model'] = 'another'
    other_model = DataStore(config).weather_file('vgo')
    assert other_model != original
    config['locations']['vgo']['lat'] += .1
    assert DataStore(config).weather_file('vgo') not in (original, other_model)


def test_the_orbits_step_tabulates_every_stored_orbit_of_the_study(tmp_path, monkeypatch):
    study = network_study(tmp_path, period={'start': '2024-01-01', 'end': '2024-01-01'})
    archive = DataStore(run_config(study, 'iss', 'refs')).orbital_file
    archive.parent.mkdir(parents=True)
    epochs = ('2024-01-01T00:00:00', '2024-01-02T00:00:00')  # Cover the day within the age limit
    archive.write_text(json.dumps([{'NORAD_CAT_ID': 25544, 'EPOCH': epoch, 'MEAN_MOTION': 15.5, 'INCLINATION': 51.6,
                                    'RA_OF_ASC_NODE': 10.} for epoch in epochs]))
    downloaded = []
    monkeypatch.setattr(steps, 'ensure_orbital_data', lambda config, refresh: downloaded.append(config))
    steps.run_study(study, ('orbits',))
    table = pd.read_csv(study.root/'tables'/'orbits.csv')
    # The orbits need no sites, so a grid that is not generated yet cannot stop them
    assert [(config['satellite']['cat_id'], 'locations' in config) for config in downloaded] == [(25544, False)]
    assert table[['satellite', 'name', 'element_sets', 'inclination_deg']].iloc[0].tolist() == ['iss', 'ISS', 2, 51.6]
