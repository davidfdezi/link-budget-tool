"""The steps of a run: resuming, reports and the command line."""
import json
import os

import pandas as pd
import pytest

from link_budget.core.datastore import DataStore
from link_budget.core.results import pass_volumes_code, read_pass_volumes, SCENARIOS, write_pass_volumes
from link_budget.core.runs import code_identity, prepare_run
from link_budget.core.study import run_config
from link_budget.reporting.margin import margin_profile
from link_budget.sources.weather import WeatherDownloader
from link_budget.workflow import steps
from link_budget.workflow.steps import process_station_link_budget, run_link_step, run_summary_step, run_weather_step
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


def test_a_station_flows_from_its_inputs_to_the_summary(tmp_path):
    config = short_config(tmp_path)
    store = DataStore(config)
    store.orbital_file.parent.mkdir(parents=True)
    store.orbital_file.write_text('[]')  # Identifies the passes; not read by the link step
    passes = pd.DataFrame({'timestamp': pd.date_range('2024-01-01', periods=300, freq='s', tz='UTC'),
                           'sample_duration_s': 1., 'pass_id': 0, 'range_km': 500., 'elevation_deg': 80.,
                           'azimuth_deg': 0.})
    store.passes_file('vgo').parent.mkdir(parents=True)
    passes.to_parquet(store.passes_file('vgo'), index=False)
    WeatherDownloader(config).process_and_save('vgo', hourly_weather())
    run = prepare_run(config)
    process_station_link_budget('vgo', config, samples=True)
    samples = pd.read_parquet(run.samples_file('vgo'))
    # Cloud weighting multiplies the clear-sky time above sensitivity.
    expected_mbit = (config['link']['data_rate_bps']/1e6 * (1-samples['Outage_real'])
                     * samples['Acquisition_fraction'] * .6).sum()
    assert samples['Acquisition_fraction'].iloc[:20].eq(0).all()
    assert 0 < expected_mbit < config['link']['data_rate_bps']/1e6 * 300 * .6
    run_summary_step(config)
    assert pd.read_csv(run.table('annual'))['real'].iloc[0] == pytest.approx(expected_mbit)
    assert pass_volumes_code(run.volumes_file('vgo')) == code_identity()
    # The margin profile comes from the same samples as the volumes.
    expected = margin_profile(samples, config['mission_logic']['min_elevation_deg'])
    margin = pd.read_csv(run.table('margin'))
    assert margin['station'].eq('vgo').all()
    pd.testing.assert_frame_equal(margin.drop(columns='station'), expected, check_dtype=False)


def resumable_run(tmp_path, monkeypatch):
    """Run with stubbed station jobs: returns (config, run, vgo's volumes, computed stations)."""
    config = short_config(tmp_path)
    run = prepare_run(config)
    computed = []
    monkeypatch.setattr(steps, 'run_station_jobs', lambda worker, jobs: computed.extend(job[0] for job in jobs))
    return config, run, run.volumes_file('vgo'), computed


def store_margin(run, station):
    """Margin profile of a station whose volumes a test writes directly."""
    margin_profile(pd.DataFrame({'elevation_deg': [40.], 'Margin_real_dB': [1.]}), 10.).to_parquet(
        run.margin_file(station), index=False)


def station_volumes():
    return pd.DataFrame({'pass_id': [0], 'start': pd.to_datetime(['2024-01-01T00:00Z']),
                         'end': pd.to_datetime(['2024-01-01T00:05Z']), 'max_elevation_deg': [40.],
                         **dict.fromkeys(SCENARIOS, [1.])})


def test_resuming_keeps_only_complete_results_of_the_current_code(tmp_path, monkeypatch):
    config, run, volumes, computed = resumable_run(tmp_path, monkeypatch)
    write_pass_volumes(station_volumes(), volumes, code_identity())
    run_link_step(config, config['locations'])
    assert computed == ['vgo', 'iac_esa']  # Without its margin profile vgo is incomplete
    computed.clear()
    store_margin(run, 'vgo')
    run_link_step(config, config['locations'])
    assert computed == ['iac_esa']
    assert read_pass_volumes(volumes)['real'].tolist() == [1.]
    computed.clear()
    run_link_step(config, config['locations'], refresh=True)
    assert computed == ['vgo', 'iac_esa']
    computed.clear()
    run_link_step(config, config['locations'], samples=True)  # Per-sample results are missing
    assert computed == ['vgo', 'iac_esa']


@pytest.mark.parametrize('damage', ['other code', 'unstamped', 'truncated'])
def test_results_that_cannot_be_trusted_are_recomputed(tmp_path, monkeypatch, damage):
    config, _, volumes, computed = resumable_run(tmp_path, monkeypatch)
    if damage == 'other code':
        write_pass_volumes(station_volumes(), volumes, 'another')
    elif damage == 'unstamped':
        station_volumes().to_parquet(volumes)
    else:
        volumes.write_bytes(b'PAR1 cut')
    run_link_step(config, {'vgo': {}})
    assert computed == ['vgo']


def test_run_mixing_code_versions_is_reported(tmp_path, monkeypatch, caplog):
    config, _, volumes, _ = resumable_run(tmp_path, monkeypatch)
    write_pass_volumes(station_volumes(), volumes, 'another')
    run_link_step(config, {'iac_esa': {}})  # vgo stays out of this call
    assert 'mixes code versions: 1 stations' in caplog.text


def test_summaries_are_only_rebuilt_after_new_volumes(tmp_path, monkeypatch):
    config = short_config(tmp_path)
    run = prepare_run(config)
    write_pass_volumes(station_volumes(), run.volumes_file('vgo'), 'code')
    store_margin(run, 'vgo')
    built = []
    monkeypatch.setattr(steps, 'generate_annual_summary', lambda *paths: (
        built.append(paths), run.table('annual').write_text('station')))
    monkeypatch.setattr(steps, 'generate_monthly_summary', lambda *paths: None)
    run_summary_step(config)
    run_summary_step(config)
    assert len(built) == 1
    os.utime(run.volumes_file('vgo'), (2e9, 2e9))
    run_summary_step(config)
    assert len(built) == 2


def stored_study(tmp_path, **changes):
    """Network study whose runs hold volumes: `a` 1.5 Tbit; `b` and `c` 1 Tbit each, at different times."""
    study = network_study(tmp_path, **changes)
    passes = {'a': ('2024-01-01T00:00Z', 1.5e6), 'b': ('2024-01-01T00:00Z', 1e6), 'c': ('2024-01-01T01:00Z', 1e6)}
    for site_set in study.site_sets:
        config = run_config(study, 'iss', site_set)
        run = prepare_run(config)
        for station in config['locations']:
            start, mbit = passes[station]
            write_pass_volumes(station_volumes().assign(
                start=pd.to_datetime([start]), end=pd.to_datetime([start]) + pd.Timedelta(minutes=5),
                **dict.fromkeys(SCENARIOS, mbit)), run.volumes_file(station), 'code')
            store_margin(run, station)
    return study


def test_the_summary_step_writes_the_elevation_closure_and_margin_tables(tmp_path):
    study = stored_study(tmp_path)
    steps.run_study(study, ('summary',))
    run = prepare_run(run_config(study, 'iss', 'net'))
    profile, closure = pd.read_csv(run.table('elevation')), pd.read_csv(run.table('closure'))
    assert profile['elevation_from_deg'].tolist() == [40]  # Every pass peaks at 40 degrees
    assert closure['closed_fraction_real'].tolist() == pytest.approx(profile['closed_fraction_real'].tolist())
    margin = pd.read_csv(run.table('margin'))
    assert margin[['station', 'elevation_from_deg', 'samples']].values.tolist() == [['b', 40, 1], ['c', 40, 1]]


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
