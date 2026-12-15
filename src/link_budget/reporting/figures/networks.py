"""Figures of the selected station networks and their comparison with reference stations."""

from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
import numpy as np

from link_budget.reporting.figures.style import (
    GREEDY,
    GRID_ALPHA,
    NODE_COLORMAP,
    REFERENCE_COLORS,
    REFERENCE_STATION_COLOR,
    SWAPS,
    tbit,
)
from link_budget.sites.grids import KM_PER_DEG

SHOWN_SIZES = (2, 3, 5, 8)
GAIN_THRESHOLDS_PCT = (5, 2, 1)
COMPARED_STATIONS = 20  # Network sizes shown against the reference stations
CELL_FILL = .9  # Cells are drawn this fraction of their size, so neighbours stay apart


def cell_polygons(nodes, spacing_km):
    """[lon, lat] vertices of the hexagonal cell of every node, slightly shrunk.

    Nodes `spacing_km` apart along rows of constant latitude have pointy-top
    hexagonal cells, whose circumradius is spacing/sqrt(3). Being drawn in map
    coordinates, they keep their size in km whatever the extent of the map.
    """
    radius = CELL_FILL*spacing_km/np.sqrt(3)
    angles = np.radians(30 + 60*np.arange(6))
    lat = nodes.lat.to_numpy(dtype=float)[:, None]
    lons = nodes.lon.to_numpy(dtype=float)[:, None] + radius*np.cos(angles)/(KM_PER_DEG*np.cos(np.radians(lat)))
    return np.stack([lons, lat + radius*np.sin(angles)/KM_PER_DEG], axis=-1)


def node_map(axes, nodes, values, spacing_km, cmap=NODE_COLORMAP, **kwargs):
    """Cells coloured by their values on every map of a grid, on one colour scale; returns the main ones."""
    polygons = cell_polygons(nodes.loc[values.index], spacing_km)
    drawn = []
    for ax in axes:
        cells = PolyCollection(polygons, array=values.to_numpy(dtype=float), cmap=cmap, edgecolors='k',
                               linewidths=.3, zorder=3, **kwargs)
        cells.set_clim(values.min(), values.max())
        drawn.append(ax.add_collection(cells, autolim=False))
    return drawn[0]


def site_altitudes(name, nodes, spacing_km, grid_map):
    """Altitude of every node of a grid on its map."""
    fig, ax = plt.subplots(figsize=(8.5, grid_map.figure_height(6.8, 7)))
    axes = grid_map.draw(ax)
    fig.colorbar(node_map(axes, nodes, nodes.alt, spacing_km), ax=ax, shrink=.7,
                 label='altitude (m, Copernicus DEM)')
    ax.set_title(f'{name}: {len(nodes)} land nodes')
    return fig


def _reference_lines(ax, table):
    """One constant line per reference station of a comparison table."""
    for row, color in zip(table.itertuples(), REFERENCE_COLORS(np.arange(len(table)))):
        ax.axhline(row.real_Tbit, c=color, ls=':', lw=1.2, label=f'{row.station} ({row.real_Tbit:.1f})')


def network_curve(title, greedy, swaps, exact, references=None):
    """Network volume and the gain of each added station against network size; `exact` and the reference
    stations of a comparison table are optional."""
    largest = swaps.n_stations.max()
    head = greedy[greedy.n_stations <= largest]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    a1.plot(head.n_stations, tbit(head.real), 'o-', ms=4, **GREEDY)
    a1.plot(swaps.n_stations, tbit(swaps.swapped), 's--', ms=4, **SWAPS)
    if exact is not None:
        a1.plot(exact.n_stations, tbit(exact.exact), 'k*', ms=11, label='exhaustive optimum', zorder=5)
    if references is not None:
        _reference_lines(a1, references)
    a1.set(xlim=(.5, largest+.5), xlabel='stations', ylabel='network real volume (Tbit/yr)',
           title='Network volume')
    a1.grid(alpha=GRID_ALPHA)
    a1.legend(fontsize=7.5, loc='lower right')

    def gain(volume):
        return 100*volume.diff()/volume.shift()
    # The thresholds come first, so a log scale has positive values even when no station adds volume.
    a2.set_yscale('log')
    for threshold in GAIN_THRESHOLDS_PCT:
        a2.axhline(threshold, c='gray', lw=.7, ls=':')
    a2.plot(head.n_stations[1:], gain(head.real)[1:], 'o-', ms=4, **GREEDY)
    a2.plot(swaps.n_stations[1:], gain(swaps.swapped)[1:], 's--', ms=4, **SWAPS)
    a2.set(xlabel='stations', ylabel='gain over the previous size (%)', title='Marginal gain of each added station')
    a2.grid(alpha=GRID_ALPHA, which='both')
    a2.legend()
    fig.suptitle(f'{title}: network volume against size')
    return fig


def selected_networks(title, nodes, spacing_km, grid_map, greedy, swaps):
    """Maps of the greedy and swapped networks of a few sizes over the single-node volumes."""
    greedy, swaps = greedy.set_index('n_stations'), swaps.set_index('n_stations')
    sizes = [n for n in SHOWN_SIZES if n in swaps.index]
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.6*len(sizes), grid_map.figure_height(4.4, 4.6)), squeeze=False)
    for ax, n in zip(axes[0], sizes):
        maps = grid_map.draw(ax)
        node_map(maps, nodes, nodes.real, spacing_km, cmap='Greys', alpha=.9)
        for stations, style in [(greedy.loc[n, 'stations'], dict(s=170, facecolors='none', edgecolors=GREEDY['c'],
                                                                 lw=2, zorder=4, label='greedy')),
                                (swaps.loc[n, 'swapped_stations'], dict(s=55, c=SWAPS['c'], marker='h', zorder=5,
                                                                        label='greedy + swaps'))]:
            chosen = nodes.loc[stations.split(' + ')]
            for map_ax in maps:
                map_ax.scatter(chosen.lon, chosen.lat, **style)
        ax.set_title(f"{n} stations: greedy {tbit(greedy.loc[n, 'real']):.1f}, "
                     f"swaps {tbit(swaps.loc[n, 'swapped']):.1f} Tbit/yr", fontsize=9)
    axes[0, 0].legend(loc=grid_map.legend_corner, fontsize=8)
    fig.suptitle(f'{title}: selected networks (grey: single-node real volume)')
    return fig


def reference_comparison_figure(title, nodes, spacing_km, references, table, grid_map, greedy, swaps):
    """Map of the network nodes and reference stations, and the network volume against the volume of
    each reference station."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={'width_ratios': [1, 1.15]})
    maps = grid_map.draw(a1)
    fig.colorbar(node_map(maps, nodes, nodes.real, spacing_km), ax=a1, shrink=.75,
                 label='single-station real volume (Tbit/yr)')
    for ax in maps:
        for site in references.itertuples():
            ax.plot(site.lon, site.lat, '*', c=REFERENCE_STATION_COLOR, ms=10, zorder=5)
            ax.annotate(site.station_name.split('_')[0], (site.lon, site.lat), xytext=(4, 3),
                        textcoords='offset points', fontsize=7, color=REFERENCE_STATION_COLOR)
    a1.set_title('Network nodes (hexagons) and reference stations (stars)')
    a2.plot(greedy.n_stations, tbit(greedy.real), 'o-', ms=3, **GREEDY)
    a2.plot(swaps.n_stations, tbit(swaps.swapped), 's--', ms=4, **SWAPS)
    _reference_lines(a2, table)
    a2.set(xlim=(0, min(COMPARED_STATIONS, greedy.n_stations.max())),
           xlabel='network stations', ylabel='real volume (Tbit/yr)',
           title=f'Network volume (swaps up to {swaps.n_stations.max()} stations)')
    a2.grid(alpha=GRID_ALPHA)
    a2.legend(fontsize=7.5, loc='lower right')
    fig.suptitle(f'{title}: network against single reference stations')
    return fig
