"""One presentation for every figure of a study: resolution, colours and units.

A figure names its run and subject in sentence case, `<satellite>, <study>: <subject>`,
as the title of a single panel or above several panels, whose own titles say what
each shows. Axis labels are lower case with the unit in brackets, and volumes are in
Tbit, from the Mbit of the tables.
"""

from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

from link_budget.core.results import MBIT_PER_TBIT, SCENARIOS

DPI = 150
GRID_ALPHA = .3


def tbit(mbit):
    """Volumes of a table (Mbit) in the unit of the figures."""
    return mbit / MBIT_PER_TBIT


# Scenarios from ideal (dark) to real (light).
SCENARIO_COLORS = dict(zip(SCENARIOS, plt.cm.viridis(np.linspace(0, 1, len(SCENARIOS)))))
# One colour per site set, the reference stations first.
SITE_SET_COLORS = ['#1f5f9e', '#d9711c', '#4d9221', '#984ea3']
# Networks by selection method; reference stations as lines on curves and markers on maps.
GREEDY = dict(c='tab:blue', label='greedy')
SWAPS = dict(c='tab:red', label='greedy + swaps')
REFERENCE_COLORS = plt.cm.Dark2
REFERENCE_STATION_COLOR = 'red'
# Maps: grey land under the values of the nodes.
LAND_COLOR, COAST_COLOR = '#ececec', '#999999'
NODE_COLORMAP = 'viridis'
# Temperature-map gradient of the volume field: black (low), blue, green, yellow, red (high).
# Lightness rises and falls gradually: a sharp yellow peak reads as a false contour line.
VOLUME_COLORMAP = LinearSegmentedColormap.from_list(
    'volume', ['#000000', '#16305c', '#2b5fa8', '#2f8f9d', '#4fa66b', '#94bb5a', '#d3c955', '#e8bb4f', '#e5933f',
               '#dc6535', '#c9302c'])
