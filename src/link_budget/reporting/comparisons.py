"""Comparison of a network of many stations with single reference stations of the same study."""

import pandas as pd

from link_budget.core.results import MBIT_PER_TBIT

COMPARISON_TABLE = 'comparison'


def stations_to_match(sizes, volumes, target):
    """Smallest network size reaching a volume; None if no size does."""
    reached = sizes[volumes >= target]
    return int(reached.min()) if len(reached) else None


def fewest_stations_proven(needed, exact, target):
    """Whether no smaller network can reach a volume: true when one station reaches it or the exhaustive
    optimum of one station fewer falls short of it; None when the size is not known or that optimum is not.

    `exact` maps network sizes to their exhaustive optimum, in the units of `target`."""
    if needed is None:
        return None
    if needed == 1:
        return True
    fewer = exact.get(needed - 1)
    return None if fewer is None else bool(fewer < target)


def reference_comparison(sites, greedy, swaps, exact=None):
    """Network size that matches each reference station, largest reference first.

    `sites` holds the references with their `real` volume (Tbit); `greedy`,
    `swaps` and the optional `exact` are the selection tables of the network
    (Mbit). With the exhaustive table, `fewest_proven` tells whether the swap
    size is the smallest possible.
    """
    greedy_volume, swaps_volume = greedy['real']/MBIT_PER_TBIT, swaps['swapped']/MBIT_PER_TBIT
    optimum = {} if exact is None else dict(zip(exact['n_stations'], exact['exact']/MBIT_PER_TBIT))
    rows = []
    for site in sites.itertuples():
        needed = stations_to_match(swaps['n_stations'], swaps_volume, site.real)
        rows.append({'station': site.station_name, 'alt_m': site.alt, 'real_Tbit': round(site.real, 2),
                     'stations_to_match_greedy': stations_to_match(greedy['n_stations'], greedy_volume, site.real),
                     'stations_to_match_swaps': needed,
                     'fewest_proven': fewest_stations_proven(needed, optimum, site.real)})
    return pd.DataFrame(rows).sort_values('real_Tbit', ascending=False, ignore_index=True)
