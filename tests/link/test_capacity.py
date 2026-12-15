"""Regression checks for hourly weather and expected data volume."""
import json
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from link_budget.core.datastore import DataStore
from link_budget.core.runs import prepare_run
from link_budget.link.budget import LinkBudget
from link_budget.reporting.summaries import generate_annual_summary, generate_monthly_summary
from link_budget.sources.orbital import _tle_to_omm
from link_budget.sources.weather import WeatherDownloader
from link_budget.workflow.steps import process_station_link_budget, propagate_station
from support import default_config


def configuration(hz=1):
    config = default_config()
    config['settings']['time_resolution_hz'] = hz
    # A deterministic link far above the sensitivity isolates cloud weighting.
    config['transmitter']['tx_power_dbm'] = 60
    config['link'].update(fade_model='mean_power', acquisition_time_s=0.)
    return config


def samples(n, cloud=40, hz=1):
    return pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01T00:00Z', periods=n, freq=pd.Timedelta(seconds=1/hz)),
        'sample_duration_s': 1/hz,
        'pass_id': 0, 'range_km': 500., 'elevation_deg': 80., 'azimuth_deg': 0.,
        'visibility': 50., 'wind_speed_10m': 5., 'cloud_cover': cloud,
    })


@pytest.mark.parametrize('cloud, fraction', [(0, 1.), (40, .6), (100, 0.)])
def test_expected_rate_and_volume(cloud, fraction):
    result = LinkBudget(configuration(), 'vgo').evaluate(samples(300, cloud))
    assert result['Data_real_Mbps'].to_numpy() == pytest.approx(np.full(300, 125*fraction))
    assert result['Data_real_Mbit'].sum() == pytest.approx(37500*fraction)
    assert result['Data_weather_Mbit'].sum() == pytest.approx(37500*fraction)
    assert result['Data_ideal_Mbit'].sum() == pytest.approx(37500)
    assert not {'is_blocked', 'link_state'} & set(result.columns)


def test_capacity_is_independent_of_sampling_frequency():
    totals = []
    for hz in [.5, 1, 2]:
        result = LinkBudget(configuration(hz), 'vgo').evaluate(samples(int(300*hz), hz=hz))
        totals.append(result['Data_real_Mbit'].sum())
    assert totals == pytest.approx([22500, 22500, 22500])


def test_below_sensitivity_has_zero_capacity():
    config = configuration()
    config['transmitter']['tx_power_dbm'] = -100
    result = LinkBudget(config, 'vgo').evaluate(samples(3, 0))
    assert result['Data_real_Mbit'].sum() == 0


@pytest.mark.parametrize('hz', [0, -1, np.nan, np.inf])
def test_invalid_sampling_frequency_is_rejected(hz):
    with pytest.raises(ValueError, match='time_resolution_hz'):
        LinkBudget(configuration(hz), 'vgo')


@pytest.mark.parametrize('cloud', [np.nan, -1, 101])
def test_invalid_cloud_cover_is_rejected(cloud):
    with pytest.raises(ValueError):
        LinkBudget(configuration(), 'vgo').evaluate(samples(1, cloud))


def test_hourly_download_and_station_pipeline(tmp_path):
    config = configuration(2)
    config['paths'] = {'data_root': str(tmp_path / 'data'), 'results_root': str(tmp_path / 'results')}
    config['settings'].update(start_date='2024-01-01', end_date='2024-01-01')
    response = Mock(status_code=200)
    response.json.return_value = {
        'hourly_units': {'wind_speed_10m': 'm/s'},
        'hourly': {'time': ['2024-01-01T00:00', '2024-01-01T01:00'],
                   'cloud_cover': [40., 40.], 'visibility': [50000., 50000.], 'wind_speed_10m': [5., 5.]},
    }
    downloader = WeatherDownloader(config)
    with patch('link_budget.core.http.requests.get', return_value=response) as get:
        raw = downloader.fetch_station_data('vgo', 42., -8.)
    assert get.call_args.kwargs['params']['wind_speed_unit'] == 'ms'
    assert get.call_args.kwargs['params']['end_date'] == '2024-01-02'
    assert get.call_args.kwargs['params']['models'] == config['settings']['weather_model']
    weather_path = downloader.process_and_save('vgo', raw)
    saved = pd.read_parquet(weather_path)
    assert saved['visibility'].tolist() == [50., 50.]
    assert saved['wind_speed_10m'].tolist() == [5., 5.]
    run = prepare_run(config)
    orbital_file = DataStore(config).orbital_file
    orbital_file.parent.mkdir(parents=True)
    orbital_file.write_text('[]')  # Identifies the passes; not read by the link phase
    passes_file = DataStore(config).passes_file('vgo')
    passes_file.parent.mkdir(parents=True)
    geometry = ['timestamp', 'sample_duration_s', 'pass_id', 'range_km', 'elevation_deg', 'azimuth_deg']
    samples(600, hz=2)[geometry].to_parquet(passes_file, index=False)
    process_station_link_budget('vgo', config)
    results_dir = run.capacity
    assert not list(results_dir.glob('*_samples.parquet'))  # Per-sample detail only on request
    generate_annual_summary(results_dir, run.table('annual'))
    generate_monthly_summary(results_dir, run.table('monthly'))
    assert pd.read_csv(run.table('annual'))['real'].iloc[0] == pytest.approx(22500)
    assert pd.read_csv(run.table('monthly'))['real'].iloc[0] == pytest.approx(22500)


def test_partial_samples_and_pass_gaps_integrate_only_explicit_time():
    frame = samples(3)
    frame['timestamp'] = pd.to_datetime([
        '2024-01-01T00:00:00Z', '2024-01-01T00:00:00.75Z', '2024-01-01T01:00:00Z',
    ], format='mixed')
    frame['sample_duration_s'] = [.75, .25, .5]
    frame['pass_id'] = [0, 0, 1]
    original = frame.copy(deep=True)
    result = LinkBudget(configuration(), 'vgo').evaluate(frame)
    assert result['sample_duration_s'].tolist() == [.75, .25, .5]
    assert result['Data_real_Mbit'].sum() == pytest.approx(112.5)
    assert result['Data_ideal_Mbit'].sum() == pytest.approx(187.5)
    pd.testing.assert_frame_equal(frame, original)


def test_fractional_sample_ending_at_period_boundary():
    frame = samples(1)
    frame['timestamp'] = pd.to_datetime(['2024-12-31T23:59:59.75Z'])
    frame['sample_duration_s'] = .25
    result = LinkBudget(configuration(), 'vgo').evaluate(frame)
    assert result['Data_real_Mbit'].sum() == pytest.approx(18.75)


def test_missing_explicit_durations_are_rejected():
    with pytest.raises(ValueError, match='sample_duration_s'):
        LinkBudget(configuration(), 'vgo').evaluate(samples(1).drop(columns='sample_duration_s'))


@pytest.mark.parametrize('duration', [0, -1, np.nan, np.inf, 1.01])
def test_invalid_sample_duration_is_rejected(duration):
    frame = samples(1)
    frame['sample_duration_s'] = duration
    with pytest.raises(ValueError, match='sample_duration_s'):
        LinkBudget(configuration(), 'vgo').evaluate(frame)


@pytest.mark.parametrize('stamps', [
    ['2024-01-01T00:00:01Z', '2024-01-01T00:00:00Z'],
    ['2024-01-01T00:00:00Z', '2024-01-01T00:00:00Z'],
    ['2024-01-01T00:00:00Z', None],
])
def test_invalid_timestamp_order_is_rejected(stamps):
    frame = samples(2)
    frame['timestamp'] = pd.to_datetime(stamps, utc=True)
    with pytest.raises(ValueError, match='timestamps'):
        LinkBudget(configuration(), 'vgo').evaluate(frame)


def test_overlapping_sample_intervals_are_rejected_even_across_pass_ids():
    frame = samples(2, hz=2)
    frame['sample_duration_s'] = 1.
    frame['pass_id'] = [0, 1]
    with pytest.raises(ValueError, match='overlap'):
        LinkBudget(configuration(), 'vgo').evaluate(frame)


@pytest.mark.parametrize('stamp', [
    '2023-12-31T23:59:59Z', '2024-12-31T23:59:59.5Z', '2025-01-01T00:00:00Z',
])
def test_intervals_outside_simulation_period_are_rejected(stamp):
    frame = samples(1)
    frame['timestamp'] = pd.to_datetime([stamp])
    with pytest.raises(ValueError, match='simulation period'):
        LinkBudget(configuration(), 'vgo').evaluate(frame)


def test_empty_contacts_produce_empty_capacity_schema():
    result = LinkBudget(configuration(), 'vgo').evaluate(samples(0))
    assert result.empty
    assert {'sample_duration_s', 'Data_real_Mbit', 'Data_real_Mbps'} <= set(result)


def test_three_day_sgp4_pipeline_converges_with_finer_sampling(tmp_path):
    """Real ISS geometry with controlled weather and the link opening and closing."""
    record = _tle_to_omm(
        'ISS',
        '1 25544U 98067A   24015.46970181  .00019321  00000+0  35263-3 0  9995',
        '2 25544  51.6401 357.0122 0004784  91.2694  52.9053 15.49425221434711',
        25544,
    )
    archive = tmp_path / 'iss.json'
    archive.write_text(json.dumps([record]))
    config = configuration()
    config['settings'].update(start_date='2024-01-14', end_date='2024-01-16')
    config['transmitter']['tx_power_dbm'] = 30.  # Default power: the link opens and closes in the passes
    config['locations'] = {'vgo': config['locations']['vgo']}
    volumes, visible_seconds = [], []
    for hz in [.5, 1, 2, 10]:
        config['settings']['time_resolution_hz'] = hz
        config['paths'] = {'data_root': str(tmp_path / 'data'), 'results_root': str(tmp_path / f'run_{hz}')}
        orbital_file = DataStore(config).orbital_file
        orbital_file.parent.mkdir(parents=True, exist_ok=True)
        orbital_file.write_text(archive.read_text())
        WeatherDownloader(config).process_and_save('vgo', pd.DataFrame({
            'time': pd.date_range('2024-01-14', '2024-01-17', freq='h').strftime('%Y-%m-%dT%H:%M'),
            'cloud_cover': 40., 'visibility': 50000., 'wind_speed_10m': 5.,
        }))
        propagate_station('vgo', config)
        run = prepare_run(config)
        process_station_link_budget('vgo', config, samples=True)
        result = pd.read_parquet(run.samples_file('vgo'))
        assert result['pass_id'].nunique() == 18
        assert set(result['Data_real_Mbps']) == {0., 75.}
        volumes.append(result['Data_real_Mbit'].sum())
        visible_seconds.append(result['sample_duration_s'].sum())
        generate_annual_summary(run.capacity, run.table('annual'))
        generate_monthly_summary(run.capacity, run.table('monthly'))
        annual = pd.read_csv(run.table('annual'))
        monthly = pd.read_csv(run.table('monthly'))
        assert annual['real'].sum() == pytest.approx(volumes[-1])
        assert monthly['real'].sum() == pytest.approx(volumes[-1])
    assert visible_seconds == pytest.approx([visible_seconds[-1]] * 4, abs=1e-6)
    # Rectangle-rule error is limited to one step at each sensitivity crossing.
    # The finer reference also has a 0.1 s discretization error per crossing.
    transmitting = result['Data_real_Mbps'].to_numpy() > 0
    crossings = np.count_nonzero(transmitting[1:] != transmitting[:-1])
    assert crossings > 0
    for hz, volume in zip([.5, 1, 2], volumes[:3]):
        assert abs(volume-volumes[-1]) <= 75 * crossings * (1/hz + .1)


def test_data_rate_must_be_explicit():
    config = configuration()
    config['link']['baud_rate_bps'] = config['link'].pop('data_rate_bps')
    with pytest.raises(ValueError, match='data_rate_bps'):
        LinkBudget(config, 'vgo')


def save_cloud_cover(tmp_path, cloud):
    config = configuration()
    config['paths'] = {'data_root': str(tmp_path), 'results_root': str(tmp_path)}
    return WeatherDownloader(config).process_and_save('vgo', pd.DataFrame({
        'time': ['2024-01-01T00:00'], 'cloud_cover': [cloud], 'visibility': [50000.], 'wind_speed_10m': [5.]}))


@pytest.mark.parametrize('cloud, saved', [(-1., 0.), (101., 100.)])
def test_cloud_cover_rounding_is_clipped(tmp_path, cloud, saved):
    path = save_cloud_cover(tmp_path, cloud)
    assert pd.read_parquet(path)['cloud_cover'].tolist() == [saved]


@pytest.mark.parametrize('cloud', [-2., 102.])
def test_cloud_cover_beyond_rounding_is_rejected(tmp_path, cloud):
    with pytest.raises(ValueError, match='Invalid cloud cover'):
        save_cloud_cover(tmp_path, cloud)
