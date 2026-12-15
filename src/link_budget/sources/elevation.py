"""Terrain altitude of ground sites."""

from link_budget.core.http import get_within_limits

ELEVATION_URL = 'https://api.open-meteo.com/v1/elevation'
ELEVATION_BATCH = 100  # Coordinates per Open-Meteo elevation request


def fetch_elevations(points):
    """Copernicus DEM altitude in metres of (lat, lon) points, from the Open-Meteo API."""
    elevations = []
    for first in range(0, len(points), ELEVATION_BATCH):
        batch = points[first:first+ELEVATION_BATCH]
        response = get_within_limits(ELEVATION_URL, {
            'latitude': ','.join(f'{lat}' for lat, _ in batch),
            'longitude': ','.join(f'{lon}' for _, lon in batch)})
        values = response.json()['elevation']
        if len(values) != len(batch):
            raise ValueError('Open-Meteo returned an unexpected number of elevations')
        elevations.extend(float(value) for value in values)
    return elevations
