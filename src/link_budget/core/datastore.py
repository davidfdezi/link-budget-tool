"""The only module that decides where shared input data live.

Inputs that many runs reuse are identified by what determines them, never by the
run that first needed them, so changing a terminal or a study reuses them.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

GRID_VERSION = 1


def _digest(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


@contextmanager
def atomic_write(path):
    """Temporary path that replaces `path` only if the block completes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.tmp')
    yield temporary
    temporary.replace(path)


def grid_file(data_root, name, geometry):
    """Land points of a grid, identified by its geometry: spacing, origin and named regions."""
    return Path(data_root) / 'grids' / f"{name}_{_digest({'version': GRID_VERSION, **geometry})}.json"


def basemap_file(data_root):
    """Natural Earth 1:50m land polygons used by the maps."""
    return Path(data_root) / 'basemaps' / 'ne_50m_land.shp'


class DataStore:
    """Paths of the shared inputs of one run configuration."""

    def __init__(self, config):
        self.config = config
        self.root = Path(config['paths']['data_root'])
        settings = config['settings']
        self.period = f"{settings['start_date']}_{settings['end_date']}"

    @property
    def orbital_file(self):
        return self.root / 'orbital' / str(self.config['satellite']['cat_id']) / f'{self.period}.json'

    def weather_file(self, station_id):
        """Weather depends only on the coordinates and the model, so all orbits and terminals share it."""
        location = self.config['locations'][station_id]
        digest = _digest({'latitude': float(location['lat']), 'longitude': float(location['lon']),
                          'source': 'open-meteo-historical-forecast', 'wind_speed_unit': 'm/s',
                          'model': self.config['settings']['weather_model']})
        return self.root / 'weather' / self.period / f'{station_id}_{digest}.parquet'
