"""The only module that decides where shared input data live.

Inputs that many runs reuse are identified by what determines them, never by the
run that first needed them, so changing a terminal or a study reuses them.
"""

from contextlib import contextmanager
from functools import cached_property
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from link_budget.core.config import max_tle_age_days

# Raise when the content for the same identity changes, so stored files are regenerated.
PASSES_VERSION = 3  # 3: geometry columns elevation_deg, azimuth_deg, range_km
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


def write_passes(samples, path):
    """Store pass samples without loss in about half the space of default Parquet.

    The geometry columns are smooth series, whose bytes compress well once split by
    position (byte stream split), and timestamps and pass IDs grow steadily (delta
    encoding); dictionaries would only add overhead to such values.
    """
    table = pa.Table.from_pandas(samples, preserve_index=False)
    encoding = {}
    for field in table.schema:
        if pa.types.is_floating(field.type):
            encoding[field.name] = 'BYTE_STREAM_SPLIT'
        elif pa.types.is_integer(field.type) or pa.types.is_timestamp(field.type):
            encoding[field.name] = 'DELTA_BINARY_PACKED'
    with atomic_write(path) as temporary:
        pq.write_table(table, temporary, compression='zstd', compression_level=9, use_dictionary=False,
                       column_encoding=encoding)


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

    @cached_property
    def _orbital_sha256(self):
        return hashlib.sha256(self.orbital_file.read_bytes()).hexdigest()

    def passes_file(self, station_id):
        """Passes depend only on the orbit, the site geometry and the sampling."""
        config, location = self.config, self.config['locations'][station_id]
        digest = _digest({
            'version': PASSES_VERSION,
            'cat_id': int(config['satellite']['cat_id']),
            'orbital_sha256': self._orbital_sha256,
            'max_tle_age_days': max_tle_age_days(config['satellite']),
            'latitude': float(location['lat']), 'longitude': float(location['lon']),
            'altitude_m': float(location['alt']),
            'min_elevation_deg': float(config['mission_logic']['min_elevation_deg']),
            'time_resolution_hz': float(config['settings']['time_resolution_hz']),
        })
        directory = self.root / 'passes' / str(config['satellite']['cat_id']) / self.period
        return directory / f'{station_id}_{digest}.parquet'

    def weather_file(self, station_id):
        """Weather depends only on the coordinates and the model, so all orbits and terminals share it."""
        location = self.config['locations'][station_id]
        digest = _digest({'latitude': float(location['lat']), 'longitude': float(location['lon']),
                          'source': 'open-meteo-historical-forecast', 'wind_speed_unit': 'm/s',
                          'model': self.config['settings']['weather_model']})
        return self.root / 'weather' / self.period / f'{station_id}_{digest}.parquet'
