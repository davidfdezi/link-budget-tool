"""Clear-sky link margin against the instantaneous elevation of the satellite.

The margin of a sample is its mean received power, with every loss of the link
except clouds, above the receiver threshold raised by the daytime sky background.
At a fixed line rate the link closes where it is positive (the fade model only
softens that step), so its spread over elevation shows how much of a pass each
terminal can use. The link step stores the profile of each station from the
samples it evaluates; the summary step gathers them in the margin table.
"""

from pathlib import Path

import pandas as pd

from link_budget.core.results import MARGIN_SUFFIX, result_files
from link_budget.reporting.elevation import elevation_bins

MARGIN_TABLE = 'margin'
MARGIN_COLUMN = 'Margin_real_dB'
PROFILE_COLUMNS = ['elevation_from_deg', 'elevation_to_deg', 'samples', 'margin_p10_db', 'margin_median_db',
                   'margin_p90_db', 'positive_fraction']


def margin_profile(samples, mask_deg, bin_deg=10):
    """Per bin of instantaneous elevation: number of samples, the 10th, 50th and 90th
    percentiles of the clear-sky margin and the fraction of samples with positive margin.

    Samples lie above the mask, so an elevation below it is numerical noise of the mask
    crossing and is counted at the mask; the zenith belongs to the last bin. A station
    without samples has an empty profile."""
    if MARGIN_COLUMN not in samples:
        raise ValueError(f'Samples have no {MARGIN_COLUMN}')
    if samples.empty:
        return pd.DataFrame({column: pd.Series(dtype=float) for column in PROFILE_COLUMNS})
    bins = elevation_bins(samples['elevation_deg'], mask_deg, bin_deg)
    margin = samples[MARGIN_COLUMN]
    groups = margin.groupby(bins)
    return pd.DataFrame({
        'elevation_from_deg': groups.size().index,
        'elevation_to_deg': groups.size().index + bin_deg,
        'samples': groups.size().to_numpy(),
        'margin_p10_db': groups.quantile(.1).to_numpy(),
        'margin_median_db': groups.median().to_numpy(),
        'margin_p90_db': groups.quantile(.9).to_numpy(),
        'positive_fraction': groups.apply(lambda values: (values > 0).mean()).to_numpy(),
    })


def run_margins(capacity_dir):
    """Margin table of a run: the stored profile of every station with per-pass volumes, one row per bin."""
    tables = []
    for station, _ in result_files(capacity_dir):
        path = Path(capacity_dir) / f'{station}{MARGIN_SUFFIX}'
        if not path.is_file():
            raise ValueError(f'{station} has no margin profile in {capacity_dir}; recompute the link step')
        tables.append(pd.read_parquet(path).assign(station=station))
    if not tables:
        raise ValueError(f'No pass volumes in {capacity_dir}')
    return pd.concat(tables, ignore_index=True)[['station', *PROFILE_COLUMNS]]
