"""Hourly station weather for expected optical-link capacity calculations."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from link_budget.core.config import simulation_bounds
from link_budget.core.datastore import atomic_write, DataStore
from link_budget.core.http import get_within_limits

CLOUD_ROUNDING = 1  # GFS holds a few hours of -1 and 101 %


class WeatherDownloader:
    """Download total cloud cover, visibility and wind from Open-Meteo."""

    def __init__(self, config):
        self.store = DataStore(config)
        self.model = config['settings']['weather_model']
        # The day after the period brackets the interpolation of its final hours.
        start, end = simulation_bounds(config)
        self.start_date, self.end_date = start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d')

    def fetch_station_data(self, station_id: str, lat: float, lon: float) -> pd.DataFrame:
        response = get_within_limits(
            'https://historical-forecast-api.open-meteo.com/v1/forecast',
            {
                'latitude': lat,
                'longitude': lon,
                'start_date': self.start_date,
                'end_date': self.end_date,
                'hourly': 'cloud_cover,visibility,wind_speed_10m',
                'models': self.model,
                'wind_speed_unit': 'ms',
                'timezone': 'UTC',
            },
        )
        payload = response.json()
        if payload.get('hourly_units', {}).get('wind_speed_10m') != 'm/s':
            raise ValueError(f'Unexpected wind speed units for {station_id}')
        return pd.DataFrame(payload['hourly'])

    def process_and_save(self, station_id: str, df: pd.DataFrame) -> Path:
        """Store one row per UTC hour, visibility in km and wind speed in m/s."""
        df = df.rename(columns={'time': 'timestamp'}).copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
        df = df[['timestamp', 'cloud_cover', 'visibility', 'wind_speed_10m']]
        df['visibility'] = df['visibility'] / 1000.0
        numeric = df[['cloud_cover', 'visibility', 'wind_speed_10m']].to_numpy(dtype=float)
        if df.empty or not np.isfinite(numeric).all() or df['timestamp'].isna().any():
            raise ValueError(f'Missing or invalid hourly weather for {station_id}')
        if not df['cloud_cover'].between(-CLOUD_ROUNDING, 100 + CLOUD_ROUNDING).all():
            raise ValueError(f'Invalid cloud cover for {station_id}')
        df['cloud_cover'] = df['cloud_cover'].clip(0, 100)
        if (df[['visibility', 'wind_speed_10m']] < 0).any().any():
            raise ValueError(f'Negative visibility or wind speed for {station_id}')
        df = df.sort_values('timestamp')
        if df['timestamp'].duplicated().any():
            raise ValueError(f'Duplicate hourly weather for {station_id}')
        df['wind_speed_unit'] = 'm/s'
        output_file = self.store.weather_file(station_id)
        with atomic_write(output_file) as temporary:
            df.to_parquet(temporary, index=False)
        logging.info('Saved hourly weather for %s to %s', station_id, output_file.name)
        return output_file
