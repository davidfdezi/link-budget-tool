"""The steps of a run: resuming, reports and the command line."""
import json
import logging
import os
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from link_budget import cli
from link_budget.core.datastore import DataStore
from link_budget.core.results import pass_volumes_code, read_pass_volumes, SCENARIOS, write_pass_volumes
from link_budget.core.runs import code_identity, prepare_run
from link_budget.core.study import run_config
from link_budget.reporting.figures.networks import network_curve
from link_budget.reporting.margin import margin_profile
from link_budget.reporting.summaries import selection_tables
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


def test_the_selection_stores_its_tables(tmp_path):
    config = short_config(tmp_path)
    run = prepare_run(config)
    for station, end in [('vgo', '2024-01-01T00:05Z'), ('iac_esa', '2024-01-01T00:10Z')]:
        write_pass_volumes(station_volumes().assign(end=pd.to_datetime([end])), run.volumes_file(station), 'code')
    steps.select_stations(config, 2, exact_up_to=2, swaps_up_to=2)
    for name in ('network_selection', 'network_selection_swaps', 'network_selection_exact'):
        assert run.table(name).is_file()


def test_network_figures_need_no_exhaustive_search(tmp_path):
    config = short_config(tmp_path)
    run = prepare_run(config)
    for station, end in [('vgo', '2024-01-01T00:05Z'), ('iac_esa', '2024-01-01T00:10Z')]:
        write_pass_volumes(station_volumes().assign(end=pd.to_datetime([end])), run.volumes_file(station), 'code')
    steps.select_stations(config, 2, swaps_up_to=2)
    greedy, swaps, exact = selection_tables(config)
    assert exact is None
    references = pd.DataFrame({'station': ['ogs'], 'real_Tbit': [1.]})
    plt.close(network_curve('test', greedy, swaps, exact, references))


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


def test_the_figures_step_compares_the_site_sets_of_a_study(tmp_path):
    study = stored_study(tmp_path, selection={}, comparison={})  # Network figures need a grid
    steps.run_study(study, ('summary', 'figures'))
    for figure in ('elevation_iss.png', 'refs/annual_iss.png', 'net/monthly/iss/b.png'):
        assert (study.root/'figures'/figure).is_file()
    assert plt.get_fignums() == []


def test_the_select_step_compares_the_network_with_the_references(tmp_path):
    study = stored_study(tmp_path)
    table = prepare_run(run_config(study, 'iss', 'net')).table('comparison')
    steps.run_study(study, ('summary', 'select'), site_sets=['net'])
    assert not table.exists()  # The references have no summary yet
    steps.run_study(study, ('summary', 'select'))
    comparison = pd.read_csv(table)
    assert comparison['station'].tolist() == ['A']
    # Both network stations together match 1.5 Tbit; the best single one (1 Tbit) cannot.
    assert comparison[['real_Tbit', 'stations_to_match_swaps', 'fewest_proven']].iloc[0].tolist() == [1.5, 2, True]


def test_given_networks_are_scheduled_in_the_runs_that_hold_their_stations(tmp_path):
    study = stored_study(tmp_path)
    networks = tmp_path/'networks.csv'
    pd.DataFrame({'n_stations': [1, 2], 'chosen': ['b', 'c + b'], 'real': 0.}).to_csv(networks, index=False)
    steps.schedule_networks(study, steps.networks_from(path=networks, column='chosen', keep=['n_stations']), 'other')
    table = pd.read_csv(prepare_run(run_config(study, 'iss', 'net')).table('other'))
    assert table.columns.tolist() == ['n_stations', 'stations', *SCENARIOS]
    assert table['real'].tolist() == [1e6, 2e6]  # b and c pass at different times
    assert not prepare_run(run_config(study, 'iss', 'refs')).table('other').exists()  # refs holds neither
    steps.schedule_networks(study, steps.networks_from(['a']), 'single')
    assert pd.read_csv(prepare_run(run_config(study, 'iss', 'refs')).table('single'))['real'].tolist() == [1.5e6]


def test_the_schedule_command_keeps_the_columns_that_identify_the_networks_of_a_file(tmp_path, monkeypatch):
    study = stored_study(tmp_path)
    networks = tmp_path/'selection.csv'
    pd.DataFrame({'n_stations': [1, 2], 'swapped_stations': ['b', 'b + c'], 'gain': [0., 1.]}).to_csv(networks)
    monkeypatch.setattr(logging, 'basicConfig', lambda **options: None)  # Keep the log handlers of pytest
    monkeypatch.setattr(sys, 'argv', ['link-budget', 'schedule', str(tmp_path/'demo.yml'), '--networks', str(networks),
                                      '--column', 'swapped_stations', '--keep', 'n_stations', '--name', 'given'])
    cli.main()
    table = pd.read_csv(prepare_run(run_config(study, 'iss', 'net')).table('given'))
    assert table.columns.tolist() == ['n_stations', 'stations', *SCENARIOS]
    assert table[['n_stations', 'stations', 'real']].values.tolist() == [[1, 'b', 1e6], [2, 'b + c', 2e6]]


@pytest.mark.parametrize('networks, name, options, message', [
    (['a'], 'annual', {}, 'cannot name'),
    (['a'], '../out', {}, 'cannot name'),
    (['a', 'a'], 'demo', {}, 'repeat'),
    (['x'], 'demo', {}, 'No site set'),
    (['a'], 'demo', {'site_sets': ['net']}, 'Unknown stations'),
])
def test_schedules_reject_what_they_cannot_evaluate(tmp_path, networks, name, options, message):
    with pytest.raises(ValueError, match=message):
        steps.schedule_networks(stored_study(tmp_path), steps.networks_from(networks), name, **options)


def test_kept_columns_must_identify_networks(tmp_path):
    networks = tmp_path/'networks.csv'
    pd.DataFrame({'stations': ['b'], 'real': [1.]}).to_csv(networks, index=False)
    with pytest.raises(ValueError, match='no column size'):
        steps.networks_from(path=networks, keep=['size'])
    with pytest.raises(ValueError, match='clash'):
        steps.networks_from(path=networks, keep=['real'])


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


def test_unknown_stations_are_rejected():
    with pytest.raises(ValueError, match='omt'):
        steps._restricted({'vgo': {}}, ['vgo', 'omt'])


@pytest.mark.parametrize('command', [[], ['run'], ['schedule']])
def test_command_help_works_from_any_directory(tmp_path, command):
    result = subprocess.run([sys.executable, '-m', 'link_budget', *command, '--help'], cwd=tmp_path,
                            env=dict(os.environ, MPLBACKEND='Agg'), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())
