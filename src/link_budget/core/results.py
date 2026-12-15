"""Schema and storage of per-pass volumes, the output of the link calculation."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
from pyarrow.lib import ArrowException
import pyarrow.parquet as pq

from link_budget.core.datastore import atomic_write

# Every per-sample column and table column of a scenario carries its name.
SCENARIOS = ('ideal', 'pointing', 'atmosphere', 'weather', 'real')
VOLUME_COLUMNS = {name: f'Data_{name}_Mbit' for name in SCENARIOS}
PASS_COLUMNS = ['pass_id', 'start', 'end', 'max_elevation_deg', *SCENARIOS]
VOLUMES_SUFFIX = '_pass_volumes.parquet'
MARGIN_SUFFIX = '_margin_profile.parquet'
CODE_METADATA_KEY = b'link_budget_code_sha256'
MBIT_PER_TBIT = 1e6
ANNUAL_TABLE, MONTHLY_TABLE = 'annual', 'monthly'
SELECTION_TABLE, SWAP_TABLE, EXACT_TABLE = 'network_selection', 'network_selection_swaps', 'network_selection_exact'


def pass_volumes(samples):
    """One row per pass: its exact [start, end), peak elevation and Mbit per scenario."""
    required = {'timestamp', 'pass_id', 'sample_duration_s', 'elevation_deg', *VOLUME_COLUMNS.values()}
    missing = required - set(samples)
    if missing:
        raise ValueError(f'Capacity samples lack {", ".join(sorted(missing))}')
    frame = samples.assign(timestamp=pd.to_datetime(samples['timestamp'], utc=True))
    frame['end'] = frame['timestamp'] + pd.to_timedelta(frame['sample_duration_s'], unit='s')
    passes = frame.groupby('pass_id').agg(
        start=('timestamp', 'min'), end=('end', 'max'), max_elevation_deg=('elevation_deg', 'max'),
        **{name: (column, 'sum') for name, column in VOLUME_COLUMNS.items()})
    return passes.reset_index()[PASS_COLUMNS]


def result_files(data_dir):
    """Yield (station ID, path) of the per-pass volume files of a directory."""
    for path in sorted(Path(data_dir).glob(f'*{VOLUMES_SUFFIX}')):
        yield path.name.removesuffix(VOLUMES_SUFFIX), path


def write_pass_volumes(passes, path, code):
    """Store volumes stamped with the code that produced them.

    The file appears only when complete, so an interrupted job leaves no partial
    result that a summary would read or a later run would keep.
    """
    table = pa.Table.from_pandas(passes, preserve_index=False)
    table = table.replace_schema_metadata({**table.schema.metadata, CODE_METADATA_KEY: code.encode()})
    with atomic_write(path) as temporary:
        pq.write_table(table, temporary)


def pass_volumes_code(path):
    """Code identity stamped on a volumes file; None if absent, unstamped or damaged."""
    try:
        value = (pq.read_schema(path).metadata or {}).get(CODE_METADATA_KEY)
    except (OSError, ArrowException):
        return None
    return value.decode() if value else None


def read_pass_volumes(path):
    """Per-pass volumes (Mbit) with UTC interval bounds."""
    try:
        frame = pd.read_parquet(path)
    except (OSError, ArrowException) as exc:
        raise ValueError(f'Unreadable pass volumes {path}: {exc}') from exc
    missing = set(PASS_COLUMNS) - set(frame)
    if missing:
        raise ValueError(f'{Path(path).name} lacks {", ".join(sorted(missing))}; recompute the link step')
    for column in ('start', 'end'):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame[PASS_COLUMNS]


def pass_intervals(data_dir, stations):
    """One row per pass and station with its exact interval and scenario volumes."""
    available = dict(result_files(data_dir))
    missing = [station for station in stations if station not in available]
    if missing:
        raise ValueError(f'No capacity results for stations: {", ".join(missing)}')
    if len(set(stations)) != len(stations):
        raise ValueError('A network must not repeat a station')
    parts = [read_pass_volumes(available[station]).assign(station=station) for station in stations]
    intervals = pd.concat(parts, ignore_index=True)
    return intervals[['station', 'pass_id', 'start', 'end', *SCENARIOS]].sort_values(
        ['end', 'start', 'station'], ignore_index=True)
