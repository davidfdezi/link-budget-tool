"""Station-diversity scheduling: complete, non-overlapping contacts across a network.

Each pass is one interval [start, end) whose weight is its integrated volume in a
scenario. Weighted interval scheduling selects the set of non-overlapping passes
with the largest total volume; touching intervals (end == start) do not overlap.
A pass is used completely or not at all, so stations are never switched during
a pass. Each scenario is optimized independently, and the selection uses the
known hourly cloud cover of every station: an oracle upper bound on diversity.
"""

import numpy as np


def weighted_interval_scheduling(start, end, weight):
    """Maximum total weight of non-overlapping intervals and the selected indices."""
    start, end, weight = (np.asarray(values) for values in (start, end, weight))
    if len(start) == 0:
        return 0., np.array([], dtype=int)
    if np.any(end < start) or np.any(np.asarray(weight, dtype=float) < 0):
        raise ValueError('Intervals need end >= start and nonnegative weights')
    order = np.argsort(end, kind='stable')
    start, end, weight = start[order], end[order], np.asarray(weight, dtype=float)[order]
    # Last compatible interval for each i: the latest one ending at or before start[i].
    previous = np.searchsorted(end, start, side='right') - 1
    best = np.zeros(len(start) + 1)
    for i in range(len(start)):
        best[i+1] = max(best[i], weight[i] + best[previous[i]+1])
    chosen, i = [], len(start) - 1
    while i >= 0:
        if weight[i] + best[previous[i]+1] >= best[i] and weight[i] > 0:
            chosen.append(order[i])
            i = previous[i]
        else:
            i -= 1
    return float(best[-1]), np.sort(np.array(chosen, dtype=int))
