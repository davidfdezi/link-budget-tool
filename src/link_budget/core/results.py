"""Schema of per-pass volumes, the output of the link calculation."""

import pandas as pd

# Every per-sample column and table column of a scenario carries its name.
SCENARIOS = ('ideal', 'pointing', 'atmosphere', 'weather', 'real')
VOLUME_COLUMNS = {name: f'Data_{name}_Mbit' for name in SCENARIOS}
PASS_COLUMNS = ['pass_id', 'start', 'end', 'max_elevation_deg', *SCENARIOS]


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
