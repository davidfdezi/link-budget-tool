"""Hourly weather interpolation checks."""
import pandas as pd
import pytest

from link_budget.workflow.synchronize import synchronize


def hourly_weather():
    return pd.DataFrame({
        'timestamp': pd.to_datetime(['2024-01-01T00:00Z', '2024-01-01T01:00Z']),
        'cloud_cover': [0., 100.], 'visibility': [10., 30.], 'wind_speed_10m': [0., 8.],
    })


def test_weather_interpolation_uses_elapsed_time():
    passes = pd.DataFrame({'timestamp': pd.to_datetime(['2024-01-01T00:15Z', '2024-01-01T00:45Z'])})
    result = synchronize(passes, hourly_weather())
    assert result['cloud_cover'].tolist() == pytest.approx([25, 75])
    assert result['visibility'].tolist() == pytest.approx([15, 25])
    assert result['wind_speed_10m'].tolist() == pytest.approx([2, 6])


@pytest.mark.parametrize('time', ['2023-12-31T23:59Z', '2024-01-01T01:01Z'])
def test_weather_extrapolation_is_rejected(time):
    with pytest.raises(ValueError, match='cover'):
        synchronize(pd.DataFrame({'timestamp': [time]}), hourly_weather())


def test_missing_hour_is_rejected():
    weather = hourly_weather()
    weather.loc[1, 'timestamp'] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match='Missing hourly'):
        synchronize(pd.DataFrame({'timestamp': ['2024-01-01T00:30Z']}), weather)
