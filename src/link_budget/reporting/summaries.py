"""Annual and monthly capacity tables of a run, and the stored tables that later steps read."""

import logging

import pandas as pd

from link_budget.core.results import (
    ANNUAL_TABLE,
    EXACT_TABLE,
    MBIT_PER_TBIT,
    read_pass_volumes,
    result_files,
    SCENARIOS,
    SELECTION_TABLE,
    SWAP_TABLE,
)
from link_budget.core.runs import load_run

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def generate_annual_summary(data_dir, output_file):
    stations = {}
    for station, path in result_files(data_dir):
        totals = stations.setdefault(station, {'station': station, **dict.fromkeys(SCENARIOS, 0.0)})
        frame = read_pass_volumes(path)
        for name in SCENARIOS:
            totals[name] += frame[name].sum()
    if not stations:
        logging.warning('No pass volumes in %s', data_dir)
        return
    summary = pd.DataFrame([stations[station] for station in sorted(stations)])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_file, index=False)


def generate_monthly_summary(data_dir, output_file):
    parts = []
    for station, path in result_files(data_dir):
        # A pass counts in the month in which it starts.
        frame = read_pass_volumes(path)
        timestamps = frame['start']
        frame['year'] = timestamps.dt.year
        frame['month'] = timestamps.dt.month.map(dict(enumerate(MONTHS, start=1)))
        monthly = frame.groupby(['year', 'month'])[list(SCENARIOS)].sum().reset_index()
        monthly.insert(0, 'station', station)
        parts.append(monthly)
    if not parts:
        return
    summary = pd.concat(parts, ignore_index=True)
    summary = summary.groupby(['station', 'year', 'month'], as_index=False)[list(SCENARIOS)].sum()
    summary['month'] = pd.Categorical(summary['month'], categories=MONTHS, ordered=True)
    summary = summary.sort_values(['station', 'year', 'month'])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_file, index=False)


def site_volumes(config):
    """Sites of a run with their annual volumes in Tbit."""
    summary = pd.read_csv(load_run(config).table(ANNUAL_TABLE)).set_index('station') / MBIT_PER_TBIT
    sites = pd.DataFrame(config['locations']).T.rename(columns={'name': 'station_name'})
    sites[['lat', 'lon', 'alt']] = sites[['lat', 'lon', 'alt']].astype(float)
    return sites.loc[summary.index].join(summary)


def selection_tables(config):
    """Greedy, swap and exhaustive tables of a run; the last is None when no exhaustive search ran."""
    paths = load_run(config)
    exact = paths.table(EXACT_TABLE)
    return [*(pd.read_csv(paths.table(name)) for name in (SELECTION_TABLE, SWAP_TABLE)),
            pd.read_csv(exact) if exact.is_file() else None]
