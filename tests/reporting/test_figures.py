"""Maps, station charts and comparisons work for any region and any set of stations."""
import pandas as pd

from link_budget.reporting.comparisons import fewest_stations_proven, reference_comparison, stations_to_match


def test_network_size_that_matches_a_reference():
    sizes, volumes = pd.Series([1, 2, 3]), pd.Series([5., 8., 9.])
    assert stations_to_match(sizes, volumes, 8.) == 2
    assert stations_to_match(sizes, volumes, 10.) is None


def test_references_are_sorted_from_the_largest():
    sites = pd.DataFrame({'station_name': ['small', 'large'], 'alt': [100., 200.], 'real': [1., 3.]})
    greedy = pd.DataFrame({'n_stations': [1, 2], 'real': [2e6, 3e6]})
    swaps = pd.DataFrame({'n_stations': [1, 2], 'swapped': [2.5e6, 3.5e6]})
    table = reference_comparison(sites, greedy, swaps)
    assert table['station'].tolist() == ['large', 'small']
    assert table['stations_to_match_greedy'].tolist() == [2, 1]


def test_a_size_is_proven_smallest_only_when_one_fewer_cannot_reach_the_volume():
    exact = {1: 5., 2: 8.}
    assert fewest_stations_proven(1, {}, 3.) is True
    assert fewest_stations_proven(3, exact, 9.) is True  # The best pair falls short
    assert fewest_stations_proven(3, exact, 7.) is False  # The best pair would reach it
    assert fewest_stations_proven(4, exact, 9.) is None  # No exhaustive optimum for three stations
    assert fewest_stations_proven(None, exact, 9.) is None


def test_references_tell_whether_the_matching_size_is_proven():
    sites = pd.DataFrame({'station_name': ['A'], 'alt': [100.], 'real': [3.2]})
    swaps = pd.DataFrame({'n_stations': [1, 2], 'swapped': [2.5e6, 3.5e6]})
    exact = pd.DataFrame({'n_stations': [1], 'exact': [3e6]})
    table = reference_comparison(sites, swaps.rename(columns={'swapped': 'real'}), swaps, exact)
    assert table['fewest_proven'].tolist() == [True]
