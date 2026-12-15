"""Station selection: which candidate sites form the network of largest volume.

The volume of a network is its weighted-interval-scheduling optimum (complete,
non-overlapping passes, see scheduling).
"""


import numpy as np

from link_budget.core.results import SCENARIOS
from link_budget.network.scheduling import weighted_interval_scheduling


class NetworkVolume:
    """Scheduled volume of any subset of stations from precomputed pass arrays."""

    def __init__(self, intervals):
        self.passes = {}
        for station, frame in intervals.groupby('station', sort=False):
            self.passes[station] = (frame['start'].to_numpy('datetime64[ns]').astype(np.int64),
                                    frame['end'].to_numpy('datetime64[ns]').astype(np.int64),
                                    {name: frame[name].to_numpy(float) for name in SCENARIOS})

    def __call__(self, stations, scenario):
        if not stations:
            return 0.
        parts = [self.passes[station] for station in stations]
        total, _ = weighted_interval_scheduling(np.concatenate([p[0] for p in parts]),
                                                np.concatenate([p[1] for p in parts]),
                                                np.concatenate([p[2][scenario] for p in parts]))
        return total
