"""Steps of a study: read the inputs, calculate each run and store the results."""

import logging
from time import perf_counter

import pandas as pd

from link_budget.core.config import simulation_bounds
from link_budget.core.datastore import DataStore, write_passes
from link_budget.core.parallel import run_station_jobs
from link_budget.core.study import run_config, satellite_config
from link_budget.orbits.propagation import OrbitPropagator
from link_budget.reporting.orbits import orbit_summary, ORBITS_TABLE
from link_budget.sites.grids import generate_grid
from link_budget.sources.orbital import ensure_orbital_data, load_validated_history
from link_budget.sources.weather import WeatherDownloader

STEPS = ('grids', 'weather', 'orbits', 'passes')  # In the order they run


def propagate_station(station_id, config):
    """Store the passes of one site; the file appears only when complete."""
    location = config['locations'][station_id]
    frame = OrbitPropagator(config).passes(location['lat'], location['lon'], location['alt'])
    write_passes(frame, DataStore(config).passes_file(station_id))


def run_orbits_step(study, satellites, refresh=False):
    """Store the orbital history of the satellites, then tabulate the orbit of every satellite of the
    study with a stored history, so a run restricted to some satellites keeps the others in the table."""
    for satellite in satellites:
        ensure_orbital_data(satellite_config(study, satellite), refresh)
    rows = []
    for satellite in study.satellites:
        config = satellite_config(study, satellite)
        if DataStore(config).orbital_file.exists():
            records, _ = load_validated_history(config)
            rows.append({'satellite': satellite, 'name': study.satellites[satellite]['name'],
                         **orbit_summary(records, *simulation_bounds(config))})
    path = study.root / 'tables' / f'{ORBITS_TABLE}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    logging.info('Saved the orbits of %d satellites to %s', len(rows), path)


def run_passes_step(config, locations, refresh=False):
    """Propagate the sites without stored passes."""
    store = DataStore(config)
    pending = [station for station in locations if refresh or not store.passes_file(station).exists()]
    logging.info('Propagating %d sites; reusing %d stored passes', len(pending), len(locations)-len(pending))
    run_station_jobs(propagate_station, [(station, config) for station in pending])


def run_weather_step(config, locations, refresh=False):
    """Download the sites without stored weather for these coordinates and period."""
    downloader, store = WeatherDownloader(config), DataStore(config)
    pending = [station for station in locations if refresh or not store.weather_file(station).exists()]
    logging.info('Downloading %d sites; reusing %d stored series', len(pending), len(locations)-len(pending))
    for station in pending:
        location = locations[station]
        downloader.process_and_save(station, downloader.fetch_station_data(station, location['lat'], location['lon']))


def _timed(name, step, *arguments, **options):
    logging.info('Starting %s', name)
    start = perf_counter()
    step(*arguments, **options)
    logging.info('Finished %s in %.2f s', name, perf_counter()-start)


def run_study(study, steps=STEPS, satellites=None, site_sets=None, refresh=False):
    """Run the selected steps for every satellite with every site set."""
    satellites, site_sets = satellites or list(study.satellites), site_sets or list(study.site_sets)
    if 'grids' in steps:
        for name, geometry in study.grids():
            if name in site_sets:
                generate_grid(study.data_root, name, geometry, refresh)
    if 'weather' in steps:  # Shared by all satellites
        for site_set in site_sets:
            config = run_config(study, satellites[0], site_set)
            _timed(f'weather of {site_set}', run_weather_step, config, config['locations'], refresh)
    if 'orbits' in steps:
        _timed('orbits', run_orbits_step, study, satellites, refresh)
    for satellite in satellites:
        for site_set in site_sets:
            config, label = run_config(study, satellite, site_set), f'{satellite}/{site_set}'
            locations = config['locations']
            if 'passes' in steps:
                _timed(f'passes of {label}', run_passes_step, config, locations, refresh)
