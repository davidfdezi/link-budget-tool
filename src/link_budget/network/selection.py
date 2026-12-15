"""Station selection: which candidate sites form the network of largest volume.

The volume of a network is its weighted-interval-scheduling optimum (complete,
non-overlapping passes, see scheduling). Greedy selection adds, one station at a
time, the candidate with the largest marginal volume in the chosen scenario. It
always keeps the best single site, which the best pair need not contain, so a
local search then swaps one station for one free candidate while that increases
the volume. Exhaustive search over every subset of a small size checks both
against the optimum. Beyond the sizes it reaches, the volume of every allowed
candidate together bounds the optimum of any size (volume never decreases as
stations are added), so each network also reports its largest possible
shortfall. Selection starts from optional fixed stations and skips excluded
candidates.
"""

from itertools import combinations
import logging
from math import comb

import numpy as np
import pandas as pd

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


def _check(candidates, fixed, exclude, scenario):
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown scenario {scenario!r}; choose from {", ".join(SCENARIOS)}')
    unknown = sorted((set(fixed) | set(exclude)) - set(candidates))
    if unknown:
        raise ValueError(f'Fixed or excluded stations are not candidates: {", ".join(unknown)}')
    if set(fixed) & set(exclude):
        raise ValueError('A station cannot be both fixed and excluded')
    return [station for station in candidates if station not in set(fixed) | set(exclude)]


def marginal_volumes(volume, candidates, network, scenario='real'):
    """Volume (Mbit) each candidate adds to a network; a station of the network adds none."""
    base = volume(network, scenario)
    return pd.Series({station: volume(network + [station], scenario) - base for station in candidates}, dtype=float)


def greedy_selection(volume, candidates, size, scenario='real', fixed=(), exclude=()):
    """Network grown one best station at a time, with every scenario's volume (Mbit)."""
    pool = _check(candidates, fixed, exclude, scenario)
    network = list(fixed)
    if size < len(network):
        raise ValueError('size is smaller than the number of fixed stations')
    rows = []
    for count in range(1, size+1):
        if count > len(network):
            if not pool:
                break
            gains = marginal_volumes(volume, pool, network, scenario)
            network.append(pool.pop(int(np.argmax(gains))))  # Ties: first candidate
        added = network[count-1]
        rows.append({'n_stations': count, 'added_station': added,
                     'fixed': added in set(fixed), 'stations': ' + '.join(network[:count]),
                     **{name: volume(network[:count], name) for name in SCENARIOS}})
    return pd.DataFrame(rows)


def swap_search(volume, candidates, network, scenario='real', fixed=(), exclude=()):
    """Local optimum from a network: apply the best one-for-one swap until none helps.

    Fixed stations are never swapped out. Returns (volume, stations, swaps made).
    """
    pool = [station for station in _check(candidates, fixed, exclude, scenario) if station not in network]
    network, best, swaps = list(network), volume(network, scenario), 0
    while True:
        move = None
        for i, current in enumerate(network):
            if current in set(fixed):
                continue
            for candidate in pool:
                trial = volume(network[:i] + [candidate] + network[i+1:], scenario)
                if trial > best*(1 + 1e-12) and (move is None or trial > move[0]):
                    move = (trial, i, candidate)
        if move is None:
            return best, network, swaps
        best, i, candidate = move
        pool[pool.index(candidate)] = network[i]
        network[i] = candidate
        swaps += 1


def best_subset(volume, candidates, size, scenario='real', fixed=(), exclude=()):
    """Largest-volume network of `size` stations by exhaustive search."""
    pool = _check(candidates, fixed, exclude, scenario)
    free = size - len(fixed)
    if free < 0 or free > len(pool):
        raise ValueError('size must lie between the fixed stations and all candidates')
    best, chosen = -1., None
    for subset in combinations(pool, free):
        total = volume(list(fixed) + list(subset), scenario)
        if total > best:
            best, chosen = total, list(fixed) + list(subset)
    return best, chosen


def upper_bound(volume, candidates, scenario='real', fixed=(), exclude=()):
    """Volume (Mbit) of every allowed station together: no network of them can exceed it."""
    return volume(list(fixed) + _check(candidates, fixed, exclude, scenario), scenario)


def _max_shortfall_pct(total, bound):
    return 100*(1 - total/bound) if bound > 0 else 0.


def select_network(intervals, candidates, size, scenario='real', fixed=(), exclude=(),
                   exact_up_to=0, swaps_up_to=0):
    """Greedy selection, its swap-improved networks up to `swaps_up_to` stations and,
    up to `exact_up_to` stations, the exhaustive optimum, as three tables. The greedy
    and swap tables carry the all-candidate bound and the shortfall it allows."""
    volume = NetworkVolume(intervals)
    bound = upper_bound(volume, candidates, scenario, fixed, exclude)
    selection = greedy_selection(volume, candidates, size, scenario, fixed, exclude).assign(scenario=scenario)
    selection = selection.assign(upper_bound=bound,
                                 max_shortfall_pct=[_max_shortfall_pct(v, bound) for v in selection[scenario]])
    greedy = selection.set_index('n_stations')
    swapped = []
    for count in range(max(1, len(fixed)), min(swaps_up_to, len(greedy))+1):
        total, stations, moves = swap_search(volume, candidates, greedy.loc[count, 'stations'].split(' + '),
                                             scenario, fixed, exclude)
        swapped.append({'n_stations': count, 'scenario': scenario, 'greedy': greedy.loc[count, scenario],
                        'swapped': total, 'swaps': moves, 'swapped_stations': ' + '.join(stations),
                        'gain_over_greedy_pct': 100*(total/greedy.loc[count, scenario] - 1),
                        'upper_bound': bound, 'max_shortfall_pct': _max_shortfall_pct(total, bound)})
    swapped = pd.DataFrame(swapped)
    rows = []
    for count in range(max(1, len(fixed)), min(exact_up_to, size)+1):
        pool = len(candidates) - len(fixed) - len(exclude)
        logging.info('Exhaustive search of %d networks of %d stations', comb(pool, count-len(fixed)), count)
        best, stations = best_subset(volume, candidates, count, scenario, fixed, exclude)
        row = {'n_stations': count, 'scenario': scenario, 'exact': best,
               'exact_stations': ' + '.join(stations), 'greedy': greedy.loc[count, scenario],
               'greedy_shortfall_pct': 100*(best-greedy.loc[count, scenario])/best if best > 0 else 0.}
        if count in set(swapped.get('n_stations', [])):
            value = swapped.set_index('n_stations').loc[count, 'swapped']
            row.update(swapped=value, swapped_shortfall_pct=100*(best-value)/best if best > 0 else 0.)
        rows.append(row)
    return selection, swapped, pd.DataFrame(rows)
