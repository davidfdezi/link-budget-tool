"""Maps, station charts and comparisons work for any region and any set of stations."""
from matplotlib.path import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from link_budget.core.results import SCENARIOS
from link_budget.reporting.comparisons import fewest_stations_proven, reference_comparison, stations_to_match
from link_budget.reporting.figures.basemap import GridMap
from link_budget.reporting.figures.heatmaps import BlurredField, volume_map
from link_budget.reporting.figures.networks import (
    cell_polygons,
    reference_comparison_figure,
    selected_networks,
    site_altitudes,
)
from link_budget.reporting.figures.stations import annual_figure, monthly_figures
from link_budget.sites.grids import grid_points

SQUARE = [[-2., 39.], [2., 39.], [2., 41.], [-2., 41.]]
ISLAND = [[-14., 30.], [-13., 30.], [-13., 31.], [-14., 31.]]  # About 1000 km south-west of the square


def nodes():
    lon, lat = np.meshgrid(np.linspace(-1.8, 1.8, 8), np.linspace(39.2, 40.8, 4))
    frame = pd.DataFrame({'lon': lon.ravel(), 'lat': lat.ravel(), 'alt': 500.})
    for name in ('ideal', 'weather', 'real'):
        frame[name] = 10 + frame['lon']
    return frame


def ring(polygon):
    return np.array([*polygon, polygon[0]])


def grid_map(*regions):
    return GridMap.of(regions or [SQUARE], [ring(region) for region in regions or [SQUARE]])


def test_blur_keeps_the_scale_of_a_uniform_field_up_to_the_coast():
    field = BlurredField(nodes(), 50, grid_map())
    [raster] = field.rasters(np.full(len(nodes()), 7.))
    assert np.nanmin(raster) == pytest.approx(7.) and np.nanmax(raster) == pytest.approx(7.)
    assert np.isnan(raster).any()  # Pixels far from land are not drawn


def test_maps_are_drawn_for_any_region():
    figure = volume_map('Demo', nodes(), 50, BlurredField(nodes(), 50, grid_map()))
    assert 'Demo' in figure.axes[0].get_title()
    assert figure.axes[0].images[0].get_clim() == (0, nodes()['real'].max())  # The scale ends at the best site
    plt.close(figure)


def island_grid():
    """Nodes of the square and of an island far from it, with network and reference tables."""
    island = pd.DataFrame({'lon': [-13.7, -13.3, -13.5], 'lat': [30.3, 30.3, 30.7], 'alt': 900.})
    for name in ('ideal', 'weather', 'real'):
        island[name] = [30., 25., 20.]
    frame = pd.concat([nodes(), island], ignore_index=True)
    frame.index = [f'n{i}' for i in frame.index]
    greedy = pd.DataFrame({'n_stations': [1, 2], 'real': [3e7, 5e7], 'stations': ['n32', 'n32 + n33']})
    swaps = pd.DataFrame({'n_stations': [1, 2], 'swapped': [3e7, 5.5e7], 'swapped_stations': ['n32', 'n32 + n0']})
    references = pd.DataFrame({'station_name': ['Main_ref', 'Island_ref'], 'lat': [40., 30.5], 'lon': [0., -13.5],
                               'alt': [1000., 2000.], 'real': [10., 20.]})
    table = pd.DataFrame({'station': ['Island_ref', 'Main_ref'], 'real_Tbit': [20., 10.]})
    return frame, greedy, swaps, references, table


def test_a_distant_region_is_an_inset_at_the_same_scale_that_hides_no_land():
    near = [[2.5, 39.], [3., 39.], [3., 39.5]]  # Next to the square: in the main map
    layout = grid_map(SQUARE, near, ISLAND)
    assert len(layout.main.regions) == 2 and len(layout.insets) == 1 and layout.corners == ['lower left']
    lon_min, lon_max, lat_min, lat_max = layout.main.extent
    lon, lat, width, height = layout.insets[0][1]
    assert (lon, lat) == (lon_min, lat_min) and lon + width < -2  # Widened westwards, clear of the square
    inset = layout.insets[0][0].extent
    km_main = width*np.cos(np.radians((lat_min+lat_max)/2))
    assert km_main == pytest.approx((inset[1]-inset[0])*np.cos(np.radians((inset[2]+inset[3])/2)))
    assert height == pytest.approx(inset[3]-inset[2])
    assert layout.legend_corner == 'upper left'
    assert grid_map(SQUARE, near).insets == []


def test_maps_of_distant_regions_draw_every_region():
    frame, greedy, swaps, references, table = island_grid()
    layout = grid_map(SQUARE, ISLAND)
    figures = [site_altitudes('grid', frame, 50, layout),
               volume_map('Demo', frame, 50, BlurredField(frame, 50, layout)),
               selected_networks('Demo', frame, 50, layout, greedy, swaps),
               reference_comparison_figure('Demo', frame, 50, references, table, layout, greedy, swaps)]
    for figure in figures:
        figure.canvas.draw()
        insets = [inset for ax in figure.axes for inset in ax.child_axes]
        assert insets and all(inset.get_xlim()[1] < -12 and inset.get_ylim()[1] < 32 for inset in insets)
        assert len(insets) == 1  # Every figure has one map panel here
        plt.close(figure)
    # One colour scale over both maps, and the island's best cell marked in the inset.
    assert figures[0].axes[0].collections[0].get_clim() == (frame.alt.min(), frame.alt.max())
    assert figures[1].axes[0].child_axes[0].images[0].get_clim() == (0, frame.real.max())
    assert any(text.get_text() == 'Island' for text in figures[3].axes[0].child_axes[0].texts)



def test_cells_of_neighbouring_nodes_do_not_overlap():
    spec = {'spacing_km': 25, 'origin': [40., 0.], 'regions': {'square': SQUARE}}
    frame = pd.DataFrame(grid_points(spec), columns=['lat', 'lon'])
    cells = [Path(polygon) for polygon in cell_polygons(frame, 25)]
    centre = frame.index[((frame.lat-40)**2 + frame.lon**2).argmin()]
    neighbours = [i for i in frame.index if i != centre
                  and abs(frame.lat[i]-frame.lat[centre]) < .3 and abs(frame.lon[i]-frame.lon[centre]) < .35]
    assert len(neighbours) == 6
    for i in neighbours:  # No vertex of a neighbour inside the cell, and the cell inside its own node only
        assert not cells[centre].contains_points(cell_polygons(frame.loc[[i]], 25)[0]).any()
        assert not cells[centre].contains_point((frame.lon[i], frame.lat[i]))
    assert cells[centre].contains_point((frame.lon[centre], frame.lat[centre]))


def test_station_charts_show_every_scenario_in_tbit():
    annual = pd.DataFrame({'station': ['a', 'b'], **dict.fromkeys(SCENARIOS, [2e6, 1e6])})
    figure = annual_figure('Demo', annual)
    ax = figure.axes[0]
    assert ax.get_title().startswith('Demo: ') and 'Tbit' in ax.get_ylabel()
    assert [text.get_text() for text in ax.get_legend().get_texts()] == list(SCENARIOS)
    assert [bar.get_height() for bar in ax.patches[:2]] == [2., 1.]  # The ideal volumes of a and b
    plt.close(figure)
    monthly = pd.DataFrame({'station': 'a', 'year': [2024, 2025], 'month': ['Dec', 'Jan'],
                            **dict.fromkeys(SCENARIOS, [1e6, 3e6])})
    [(station, figure)] = monthly_figures('Demo', monthly)
    ax = figure.axes[0]
    assert station == 'a' and [label.get_text() for label in ax.get_xticklabels()] == ['2024-Dec', '2025-Jan']
    assert ax.lines[-1].get_ydata().tolist() == [1., 3.]
    plt.close(figure)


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
