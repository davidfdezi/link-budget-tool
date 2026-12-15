"""All the figures of a study, from the results of its runs."""

import logging

import matplotlib.pyplot as plt
import pandas as pd

from link_budget.core.datastore import basemap_file
from link_budget.core.results import ANNUAL_TABLE, MONTHLY_TABLE
from link_budget.core.runs import load_run
from link_budget.core.study import run_config
from link_budget.reporting.comparisons import COMPARISON_TABLE
from link_budget.reporting.elevation import ELEVATION_TABLE
from link_budget.reporting.figures.basemap import GridMap
from link_budget.reporting.figures.elevation import elevation_figure
from link_budget.reporting.figures.heatmaps import BlurredField, volume_map
from link_budget.reporting.figures.networks import (
    network_curve,
    reference_comparison_figure,
    selected_networks,
    site_altitudes,
)
from link_budget.reporting.figures.stations import annual_figure, monthly_figures
from link_budget.reporting.figures.style import DPI
from link_budget.reporting.summaries import selection_tables, site_volumes


def _save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if figure.get_layout_engine() is None:
        figure.tight_layout()
    figure.savefig(path, dpi=DPI)
    plt.close(figure)
    logging.info('Saved %s', path)


def _title(study, config):
    return f"{config['satellite']['name']}, {study.name}"


def _grid_figures(study, config, field):
    nodes, spacing_km = site_volumes(config), config['sites']['grid']['spacing_km']
    _save(volume_map(_title(study, config), nodes, spacing_km, field), load_run(config).figure('heatmap'))


def _station_figures(study, config):
    paths, title = load_run(config), _title(study, config)
    _save(annual_figure(title, pd.read_csv(paths.table(ANNUAL_TABLE))), paths.figure('annual'))
    for station, figure in monthly_figures(title, pd.read_csv(paths.table(MONTHLY_TABLE))):
        _save(figure, paths.figures / 'monthly' / paths.satellite / f'{station}.png')


def _network_figures(study, config, grid_map):
    nodes, title, paths = site_volumes(config), _title(study, config), load_run(config)
    greedy, swaps, exact = selection_tables(config)
    comparison = paths.table(COMPARISON_TABLE)  # Reference lines, once the select step has compared them
    compared = study.comparison.get('network') == paths.site_set and comparison.is_file()
    references = pd.read_csv(comparison) if compared else None
    _save(network_curve(title, greedy, swaps, exact, references), paths.figure('network_curve'))
    _save(selected_networks(title, nodes, config['sites']['grid']['spacing_km'], grid_map, greedy, swaps),
          paths.figure('selected_networks'))


def _comparison(study, satellite, grid_map):
    """Single reference stations against the selected network of the same satellite."""
    network = run_config(study, satellite, study.comparison['network'])
    references = site_volumes(run_config(study, satellite, study.comparison['references']))
    greedy, swaps, _ = selection_tables(network)
    paths = load_run(network)
    table = pd.read_csv(paths.table(COMPARISON_TABLE))
    _save(reference_comparison_figure(_title(study, network), site_volumes(network),
                                      network['sites']['grid']['spacing_km'], references, table, grid_map,
                                      greedy, swaps), paths.figure(COMPARISON_TABLE))


def _elevation(study, satellite, site_sets):
    """How the volume of each site set depends on the peak elevation of its passes, one figure per satellite."""
    profiles = {}
    for site_set in site_sets:
        config = run_config(study, satellite, site_set)
        gs_types = sorted({location['gs_type'] for location in config['locations'].values()})
        apertures = ', '.join(f"{float(config['ground_optics'][gs]['rx_optics_diameter_m']):.2f} m"
                              for gs in gs_types)
        profiles[f'{site_set} (D = {apertures})'] = pd.read_csv(load_run(config).table(ELEVATION_TABLE))
    _save(elevation_figure(_title(study, config), profiles),
          study.root / 'figures' / f'{ELEVATION_TABLE}_{satellite}.png')


def draw_study(study, satellites=None, site_sets=None):
    """Write the figures of the selected satellites and site sets under <study>/figures."""
    satellites, site_sets = satellites or list(study.satellites), site_sets or list(study.site_sets)
    shapefile = basemap_file(study.data_root)
    maps = {name: GridMap.around(geometry['regions'].values(), shapefile) for name, geometry in study.grids()}
    fields = {}
    for name in maps.keys() & site_sets:  # Sites and their field are the same for every satellite
        config = run_config(study, satellites[0], name)
        nodes = site_volumes(config)
        spacing_km = config['sites']['grid']['spacing_km']
        fields[name] = BlurredField(nodes, spacing_km, maps[name])
        _save(site_altitudes(name, nodes, spacing_km, maps[name]), load_run(config).figures / 'sites.png')
    for satellite in satellites:
        for site_set in site_sets:
            config = run_config(study, satellite, site_set)
            if site_set in fields:
                _grid_figures(study, config, fields[site_set])
            else:
                _station_figures(study, config)
            if site_set == study.selection.get('sites'):
                _network_figures(study, config, maps[site_set])
        if study.comparison and {*study.comparison.values()} <= {*site_sets}:
            _comparison(study, satellite, maps[study.comparison['network']])
        _elevation(study, satellite, site_sets)
