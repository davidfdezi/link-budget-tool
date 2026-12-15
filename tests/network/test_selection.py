"""Greedy and exhaustive station selection on the scheduled network volume."""

import pandas as pd

from link_budget.core.results import SCENARIOS
from link_budget.network.selection import (
    NetworkVolume,
)


def intervals(passes):
    """{station: [(start minute, end minute, volume), ...]} as scheduling intervals."""
    origin = pd.Timestamp('2024-01-01', tz='UTC')
    rows = [{'station': station, 'pass_id': i,
             'start': origin + pd.Timedelta(minutes=start), 'end': origin + pd.Timedelta(minutes=end),
             **dict.fromkeys(SCENARIOS, float(volume))}
            for station, items in passes.items() for i, (start, end, volume) in enumerate(items)]
    return pd.DataFrame(rows)


# a and b share the same passes (redundant neighbours); c sees other passes.
SITES = {'a': [(0, 10, 5.), (60, 70, 5.)], 'b': [(0, 10, 6.), (60, 70, 4.)],
         'c': [(30, 40, 3.)], 'd': [(0, 10, 1.)]}


def test_network_volume_schedules_the_union_of_passes():
    volume = NetworkVolume(intervals(SITES))
    assert volume([], 'real') == 0.
    assert volume(['a'], 'real') == 10.
    assert volume(['a', 'b'], 'real') == 11.  # Best of each shared pass: 6 + 5
    assert volume(['a', 'b', 'c'], 'real') == 14.
