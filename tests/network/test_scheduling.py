"""Weighted interval scheduling across the stations of a network."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from link_budget.core.results import pass_intervals, pass_volumes, SCENARIOS, VOLUME_COLUMNS
from link_budget.network.scheduling import weighted_interval_scheduling
from link_budget.network.selection import NetworkVolume


def brute_force(start, end, weight):
    best = 0.
    for size in range(1, len(start)+1):
        for subset in combinations(range(len(start)), size):
            spans = sorted((start[i], end[i]) for i in subset)
            if all(a[1] <= b[0] for a, b in zip(spans, spans[1:])):
                best = max(best, sum(weight[i] for i in subset))
    return best


def test_scheduling_picks_the_heaviest_compatible_set():
    # Intervals 0 and 2 overlap 1; touching intervals (end == start) are compatible.
    total, chosen = weighted_interval_scheduling([0, 3, 5, 10], [5, 8, 10, 12], [4., 9., 6., 1.])
    assert total == 11. and chosen.tolist() == [0, 2, 3]
    total, chosen = weighted_interval_scheduling([0, 3, 5], [5, 8, 10], [4., 12., 6.])
    assert total == 12. and chosen.tolist() == [1]


def test_scheduling_matches_brute_force_on_random_cases():
    rng = np.random.default_rng(4)
    for _ in range(50):
        start = rng.integers(0, 40, 8)
        end = start + rng.integers(1, 12, 8)
        weight = rng.random(8)
        total, chosen = weighted_interval_scheduling(start, end, weight)
        assert total == pytest.approx(brute_force(start, end, weight))
        assert weight[chosen].sum() == pytest.approx(total)


def results(path, station, starts, volume):
    rows = []
    for pass_id, start in enumerate(starts):
        stamps = pd.date_range(start, periods=3, freq='s', tz='UTC')
        rows.append(pd.DataFrame({'timestamp': stamps, 'pass_id': pass_id, 'sample_duration_s': 1.,
                                  'elevation_deg': 45., **{column: volume for column in VOLUME_COLUMNS.values()}}))
    pass_volumes(pd.concat(rows)).to_parquet(path / f'{station}_pass_volumes.parquet')


def test_intervals_use_pass_ids_and_exact_end_times(tmp_path):
    results(tmp_path, 'vgo', ['2024-01-01T00:00', '2024-01-01T00:00:03'], 1.)
    intervals = pass_intervals(tmp_path, ['vgo'])
    assert intervals['pass_id'].tolist() == [0, 1]
    # The last sample [00:02, 00:03) ends exactly where the next pass starts.
    assert (intervals['end'].iloc[0] - intervals['start'].iloc[0]).total_seconds() == 3.
    assert intervals['real'].tolist() == [3., 3.]


def test_a_network_schedules_the_passes_of_its_stations_together(tmp_path):
    results(tmp_path, 'vgo', ['2024-01-01T00:00', '2024-01-01T01:00'], 1.)
    results(tmp_path, 'omt', ['2024-01-01T00:00:01', '2024-01-01T02:00'], 2.)  # First pass overlaps vgo
    volume = NetworkVolume(pass_intervals(tmp_path, ['vgo', 'omt']))
    assert [volume(['vgo'], name) for name in SCENARIOS] == [6.]*5
    # omt's overlapping pass (6) replaces vgo's (3); its second pass is added: 6+3+6.
    assert [volume(['vgo', 'omt'], name) for name in SCENARIOS] == [15.]*5


def test_network_requires_results_for_every_listed_station(tmp_path):
    results(tmp_path, 'vgo', ['2024-01-01T00:00'], 1.)
    with pytest.raises(ValueError, match='omt'):
        pass_intervals(tmp_path, ['vgo', 'omt'])
    with pytest.raises(ValueError, match='repeat'):
        pass_intervals(tmp_path, ['vgo', 'vgo'])
