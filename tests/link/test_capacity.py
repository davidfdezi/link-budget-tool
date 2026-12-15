"""Regression checks for hourly weather and expected data volume."""
import pandas as pd
import pytest

from link_budget.sources.weather import WeatherDownloader
from support import default_config


def save_cloud_cover(tmp_path, cloud):
    config = default_config()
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
