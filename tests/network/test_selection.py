"""Greedy and exhaustive station selection on the scheduled network volume."""

import pandas as pd
import pytest

from link_budget.core.results import SCENARIOS
from link_budget.network.selection import (
    best_subset,
    greedy_selection,
    marginal_volumes,
    NetworkVolume,
    select_network,
    swap_search,
    upper_bound,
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


def test_marginal_volumes_count_only_what_a_station_adds():
    gains = marginal_volumes(NetworkVolume(intervals(SITES)), list(SITES), ['a'])
    assert gains.to_dict() == {'a': 0., 'b': 1., 'c': 3., 'd': 0.}


def test_greedy_prefers_complementary_stations_to_redundant_ones():
    volume = NetworkVolume(intervals(SITES))
    selection = greedy_selection(volume, list(SITES), 3)
    # a and b are equally good alone; after a, c (+3) beats the redundant b (+1).
    assert selection['added_station'].tolist() == ['a', 'c', 'b']
    assert selection['real'].tolist() == [10., 13., 14.]
    assert selection['stations'].iloc[-1] == 'a + c + b'


def test_fixed_and_excluded_stations_constrain_the_selection():
    volume = NetworkVolume(intervals(SITES))
    selection = greedy_selection(volume, list(SITES), 2, fixed=['d'], exclude=['a'])
    assert selection['added_station'].tolist() == ['d', 'b']
    assert selection['fixed'].tolist() == [True, False]
    with pytest.raises(ValueError, match='not candidates'):
        greedy_selection(volume, list(SITES), 2, fixed=['x'])
    with pytest.raises(ValueError, match='both fixed and excluded'):
        greedy_selection(volume, list(SITES), 2, fixed=['a'], exclude=['a'])


def test_exhaustive_search_finds_what_greedy_can_miss():
    # Greedy takes e (largest alone); f or g then add nothing because they overlap
    # it, but f + g together are better although each alone is smaller than e.
    sites = {'e': [(0, 100, 10.)], 'f': [(0, 50, 7.)], 'g': [(50, 100, 7.)]}
    volume = NetworkVolume(intervals(sites))
    assert greedy_selection(volume, list(sites), 3)['real'].tolist() == [10., 10., 14.]
    assert best_subset(volume, list(sites), 2) == (14., ['f', 'g'])
    assert best_subset(volume, list(sites), 2, fixed=['e']) == (10., ['e', 'f'])


def test_selection_tables_report_the_greedy_shortfall():
    sites = {'e': [(0, 100, 10.)], 'f': [(0, 50, 7.)], 'g': [(50, 100, 7.)]}
    selection, swapped, exact = select_network(intervals(sites), list(sites), 3, exact_up_to=2, swaps_up_to=2)
    assert exact['exact'].tolist() == [10., 14.]
    assert exact['greedy_shortfall_pct'].tolist() == pytest.approx([0., 100*4/14])
    assert exact['exact_stations'].iloc[1] == 'f + g'
    assert exact['swapped_shortfall_pct'].tolist() == [0., 0.]
    assert swapped['swapped'].tolist() == [10., 14.]
    assert selection['real'].tolist() == [10., 10., 14.]


def test_swaps_recover_the_pair_that_greedy_misses():
    sites = {'e': [(0, 100, 10.)], 'f': [(0, 50, 7.)], 'g': [(50, 100, 7.)]}
    volume = NetworkVolume(intervals(sites))
    # Greedy pair e + f (10): swapping e for g gives f + g (14), then no swap helps.
    assert swap_search(volume, list(sites), ['e', 'f']) == (14., ['g', 'f'], 1)
    # A fixed station is never swapped out.
    assert swap_search(volume, list(sites), ['e', 'f'], fixed=['e']) == (10., ['e', 'f'], 0)


def test_all_candidates_bound_every_network():
    volume = NetworkVolume(intervals(SITES))
    assert upper_bound(volume, list(SITES)) == 14.  # a + b + c + d: 6 + 3 + 5
    assert upper_bound(volume, list(SITES), exclude=['a']) == 13.
    selection, swapped, _ = select_network(intervals(SITES), list(SITES), 2, swaps_up_to=2)
    assert selection['upper_bound'].tolist() == [14., 14.]
    assert selection['max_shortfall_pct'].tolist() == pytest.approx([100*4/14, 100*1/14])
    assert swapped['max_shortfall_pct'].tolist() == pytest.approx([100*4/14, 100*1/14])
