"""How the volume of a run depends on the peak elevation of its passes.

At a fixed line rate, a pass of duration T can carry at most rate*T; the share of
that maximum it carries in a scenario is the fraction of the pass in which the
link closes (weighted by clear sky in the cloud scenarios). Grouping passes by
their peak elevation shows where along the sky each station class closes it.
"""

import numpy as np
import pandas as pd

from link_budget.core.results import read_pass_volumes, result_files, SCENARIOS

ELEVATION_TABLE, CLOSURE_TABLE = 'elevation', 'closure'


def elevation_bins(elevation_deg, mask_deg, bin_deg):
    """Lower edge of the elevation bin of each value: values below the mask are numerical noise of the mask
    crossing and count at the mask, and the zenith belongs to the last bin."""
    elevation = elevation_deg.clip(lower=mask_deg)
    return (np.floor(elevation / bin_deg) * bin_deg).astype(int).clip(upper=90 - bin_deg)


def elevation_profile(capacity_dir, data_rate_bps, mask_deg, bin_deg=10):
    """Per peak-elevation bin: passes per station, their length, the closed fraction
    of their duration and the share of the run's volume, for every scenario.

    Every pass lies above the elevation mask, so a peak below it is numerical noise
    of the mask crossing (a fraction of a second split at a day boundary) and is
    counted at the mask."""
    files = list(result_files(capacity_dir))
    if not files:
        raise ValueError(f'No pass volumes in {capacity_dir}')
    passes = pd.concat([read_pass_volumes(path) for _, path in files], ignore_index=True)
    passes['duration_s'] = (passes['end'] - passes['start']).dt.total_seconds()
    passes['bin'] = elevation_bins(passes['max_elevation_deg'], mask_deg, bin_deg)
    rate_mbps = data_rate_bps / 1e6
    groups = passes.groupby('bin')
    table = pd.DataFrame({
        'elevation_from_deg': groups.size().index,
        'elevation_to_deg': groups.size().index + bin_deg,
        'passes_per_station': groups.size().to_numpy() / len(files),
        'mean_duration_s': groups['duration_s'].mean().to_numpy(),
    })
    for name in SCENARIOS:
        table[f'closed_fraction_{name}'] = (groups[name].sum() / (rate_mbps * groups['duration_s'].sum())).to_numpy()
        table[f'volume_share_pct_{name}'] = (100 * groups[name].sum() / passes[name].sum()).to_numpy()
    return table


def pass_time_closure(profile):
    """Fraction of the pass time with the link closed over every pass of a run, in every scenario:
    the closed fractions of an elevation profile weighted by the pass time of their bins. One row."""
    weight = profile['passes_per_station'] * profile['mean_duration_s']
    return pd.DataFrame([{f'closed_fraction_{name}': (profile[f'closed_fraction_{name}']*weight).sum()/weight.sum()
                          for name in SCENARIOS}])
