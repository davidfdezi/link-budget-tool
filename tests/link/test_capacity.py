"""Regression checks for hourly weather and expected data volume."""

import numpy as np
import pandas as pd
import pytest

from link_budget.link.budget import LinkBudget
from link_budget.sources.weather import WeatherDownloader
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
