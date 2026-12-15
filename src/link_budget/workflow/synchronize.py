"""Time interpolation of hourly station weather onto orbital samples."""

import numpy as np
import pandas as pd

WEATHER_COLUMNS = ['cloud_cover', 'visibility', 'wind_speed_10m']


def synchronize(df_passes: pd.DataFrame, df_weather: pd.DataFrame) -> pd.DataFrame:
    """Interpolate between hourly observations; reject uncovered times/gaps.

    No weather values are extrapolated or filled across missing hours.
    """
    passes = df_passes.copy()
    weather = df_weather[['timestamp', *WEATHER_COLUMNS]].copy()
    passes['timestamp'] = pd.to_datetime(passes['timestamp'], utc=True)
    weather['timestamp'] = pd.to_datetime(weather['timestamp'], utc=True)
    passes = passes.sort_values('timestamp').reset_index(drop=True)
    weather = weather.sort_values('timestamp')
    if passes['timestamp'].isna().any() or weather['timestamp'].isna().any():
        raise ValueError('Invalid weather or pass timestamps')
    if weather.empty or weather['timestamp'].duplicated().any():
        raise ValueError('Weather must have unique hourly timestamps')
    if not np.isfinite(weather[WEATHER_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError('Missing or invalid hourly weather values')
    if passes.empty:
        for col in WEATHER_COLUMNS:
            passes[col] = pd.Series(dtype=float)
        return passes

    # Relative seconds avoid datetime resolution differences between Parquet/pandas.
    origin = weather['timestamp'].iloc[0]
    wx = (weather['timestamp'] - origin).dt.total_seconds().to_numpy()
    tx = (passes['timestamp'] - origin).dt.total_seconds().to_numpy()
    if tx.min() < wx[0] or tx.max() > wx[-1]:
        raise ValueError('Weather does not cover all pass timestamps; download weather again')
    right = np.searchsorted(wx, tx, side='left')
    left = np.maximum(right - 1, 0)
    exact = wx[right] == tx
    if np.any((~exact) & ((wx[right] - wx[left]) > 3600.0)):
        raise ValueError('Missing hourly weather inside a pass')
    for col in WEATHER_COLUMNS:
        passes[col] = np.interp(tx, wx, weather[col].to_numpy(dtype=float))
    return passes
