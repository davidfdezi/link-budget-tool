"""Steps of a study: read the inputs, calculate each run and store the results."""

import logging
import re
from time import perf_counter

import pandas as pd

from link_budget.core.config import simulation_bounds
from link_budget.core.datastore import atomic_write, DataStore, write_passes
from link_budget.core.parallel import run_station_jobs
from link_budget.core.results import (
    ANNUAL_TABLE,
    EXACT_TABLE,
    MONTHLY_TABLE,
    pass_intervals,
    pass_volumes,
    pass_volumes_code,
    result_files,
    SCENARIOS,
    SELECTION_TABLE,
    SWAP_TABLE,
    write_pass_volumes,
)
from link_budget.core.runs import code_identity, load_run, prepare_run, run_paths
from link_budget.core.study import run_config, satellite_config
from link_budget.link.budget import LinkBudget
from link_budget.network.selection import NetworkVolume, select_network
from link_budget.orbits.propagation import OrbitPropagator
from link_budget.reporting.comparisons import COMPARISON_TABLE, reference_comparison
from link_budget.reporting.elevation import CLOSURE_TABLE, elevation_profile, ELEVATION_TABLE, pass_time_closure
from link_budget.reporting.figures.report import draw_study
from link_budget.reporting.margin import margin_profile, MARGIN_TABLE, run_margins
from link_budget.reporting.orbits import orbit_summary, ORBITS_TABLE
from link_budget.reporting.summaries import (
    generate_annual_summary,
    generate_monthly_summary,
    selection_tables,
    site_volumes,
)
from link_budget.sites.grids import generate_grid
from link_budget.sources.orbital import ensure_orbital_data, load_validated_history
from link_budget.sources.weather import WeatherDownloader
from link_budget.workflow.synchronize import synchronize

STEPS = ('grids', 'weather', 'orbits', 'passes', 'link', 'summary', 'select', 'figures')  # In the order they run
STEP_TABLES = (ANNUAL_TABLE, MONTHLY_TABLE, ELEVATION_TABLE, CLOSURE_TABLE, SELECTION_TABLE, SWAP_TABLE, EXACT_TABLE,
               COMPARISON_TABLE, MARGIN_TABLE)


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


def evaluate_station(station_id, config):
    """Per-sample link budget of one site from its stored passes and weather."""
    store = DataStore(config)
    passes_file, weather_file = store.passes_file(station_id), store.weather_file(station_id)
    if not passes_file.exists():
        raise FileNotFoundError(f'Missing passes: {passes_file}; run the passes step first')
    if not weather_file.exists():
        raise FileNotFoundError(f'Missing hourly weather: {weather_file}; run the weather step first')
    weather = pd.read_parquet(weather_file)
    if not weather['wind_speed_unit'].eq('m/s').all():
        raise ValueError('Unsupported wind speed units in stored weather')
    return LinkBudget(config, station_id).evaluate(synchronize(pd.read_parquet(passes_file), weather))


def process_station_link_budget(station_id, config, samples=False):
    """Store the clear-sky margin profile and the per-pass volumes of one station, from the same samples;
    the per-sample detail (about 10x larger) only on request."""
    try:
        paths = load_run(config)
        results = evaluate_station(station_id, config)
        if samples:
            with atomic_write(paths.samples_file(station_id)) as temporary:
                results.to_parquet(temporary, index=False)
        profile = margin_profile(results, float(config['mission_logic']['min_elevation_deg']))
        with atomic_write(paths.margin_file(station_id)) as temporary:
            profile.to_parquet(temporary, index=False)
        # Volumes come last: they mark the station as complete for a resumed run.
        write_pass_volumes(pass_volumes(results), paths.volumes_file(station_id), code_identity())
    except Exception as exc:
        raise RuntimeError(f'Link budget failed for {station_id}: {exc}') from exc


def run_link_step(config, locations, samples=False, refresh=False):
    """Compute the stations without a result of the current code in this run.

    Results of other code are recomputed, so resuming never keeps them by
    accident; a warning remains if stations outside this call still hold them.
    """
    paths, code = prepare_run(config), code_identity()

    def current(station):
        return (pass_volumes_code(paths.volumes_file(station)) == code and paths.margin_file(station).exists()
                and (not samples or paths.samples_file(station).exists()))
    pending = [station for station in locations if refresh or not current(station)]
    logging.info('Computing %d stations; reusing %d current results', len(pending), len(locations)-len(pending))
    run_station_jobs(process_station_link_budget, [(station, config, samples) for station in pending])
    stale = [station for station, path in result_files(paths.capacity) if pass_volumes_code(path) != code]
    if stale:
        logging.warning('%s mixes code versions: %d stations were computed by other code (%s, ...); '
                        'recompute them before reporting', paths.root, len(stale), stale[0])


def run_summary_step(config):
    """Aggregate the volumes per station, month and peak elevation and gather the margin profiles, unless
    the tables are already newer than all the volumes."""
    paths = load_run(config)
    tables = [paths.table(name) for name in (ANNUAL_TABLE, ELEVATION_TABLE, CLOSURE_TABLE, MARGIN_TABLE)]
    volumes = [path.stat().st_mtime for _, path in result_files(paths.capacity)]
    if not volumes:
        logging.warning('No pass volumes in %s; nothing to summarise', paths.capacity)
        return
    if all(table.exists() and table.stat().st_mtime >= max(volumes) for table in tables):
        return
    generate_annual_summary(paths.capacity, paths.table(ANNUAL_TABLE))
    generate_monthly_summary(paths.capacity, paths.table(MONTHLY_TABLE))
    profile = elevation_profile(paths.capacity, float(config['link']['data_rate_bps']),
                                float(config['mission_logic']['min_elevation_deg']))
    profile.to_csv(paths.table(ELEVATION_TABLE), index=False)
    pass_time_closure(profile).to_csv(paths.table(CLOSURE_TABLE), index=False)
    run_margins(paths.capacity).to_csv(paths.table(MARGIN_TABLE), index=False)


def select_stations(config, size, scenario='real', fixed=(), exclude=(), exact_up_to=0, swaps_up_to=0):
    """Choose the best network among the sites of a run and store the tables."""
    paths, candidates = load_run(config), list(config['locations'])
    tables = select_network(pass_intervals(paths.capacity, candidates), candidates, size, scenario,
                            fixed, exclude, exact_up_to, swaps_up_to)
    for table, name in zip(tables, (SELECTION_TABLE, SWAP_TABLE, EXACT_TABLE)):
        if not table.empty:
            table.to_csv(paths.table(name), index=False)
    return tables


def compare_references(study, satellite):
    """Network size that matches each reference station of the study, from the selection of the network
    and the summary of the references; skipped with a warning until the references have their summary."""
    network = run_config(study, satellite, study.comparison['network'])
    references = run_config(study, satellite, study.comparison['references'])
    if not run_paths(references).table(ANNUAL_TABLE).is_file():
        logging.warning('No summary of %s for %s yet; the comparison with its stations is not written',
                        study.comparison['references'], satellite)
        return
    table = reference_comparison(site_volumes(references), *selection_tables(network))
    table.to_csv(load_run(network).table(COMPARISON_TABLE), index=False)


def networks_from(stations=None, path=None, column='stations', keep=()):
    """Networks to schedule: one from a list of stations, or one per row of a CSV file whose `column` holds
    station IDs joined by ' + '. The columns `keep` of the file identify each network in the result."""
    if path is None:
        return pd.DataFrame({'stations': [' + '.join(stations)]})
    table = pd.read_csv(path)
    missing = [name for name in (column, *keep) if name not in table]
    if missing:
        raise ValueError(f'{path} has no column {", ".join(missing)}')
    clashing = sorted({'stations', *SCENARIOS} & set(keep))
    if clashing:
        raise ValueError(f'Kept columns would clash with the result: {", ".join(clashing)}')
    return table[list(keep)].assign(stations=table[column])


def schedule_networks(study, networks, name, satellites=None, site_sets=None):
    """Scheduled volume (Mbit) of each network in every scenario, as table `name` of every run.

    The networks come from `networks_from`; they may have been selected in another study, whose
    networks are then evaluated with the passes of this one. Without `site_sets`, the runs are those
    whose site set holds every station of the networks.
    """
    if not re.fullmatch(r'[\w-]+', name) or name in STEP_TABLES:
        raise ValueError(f'{name!r} cannot name a schedule: use letters, digits, - and _, and no table of the steps '
                         f'({", ".join(STEP_TABLES)})')
    lists = [stations.split(' + ') for stations in networks['stations']]
    if any(len(set(stations)) != len(stations) for stations in lists):
        raise ValueError('A network must not repeat a station')
    needed = sorted({station for stations in lists for station in stations})
    written = 0
    for satellite in satellites or study.satellites:
        for site_set in site_sets or study.site_sets:
            config = run_config(study, satellite, site_set)
            if not site_sets and not set(needed) <= set(config['locations']):
                continue
            _restricted(config['locations'], needed)
            paths = load_run(config)
            volume = NetworkVolume(pass_intervals(paths.capacity, needed))
            table = networks.assign(**{scenario: [volume(stations, scenario) for stations in lists]
                                       for scenario in SCENARIOS})
            table.to_csv(paths.table(name), index=False)
            logging.info('Saved the schedule of %d networks to %s', len(table), paths.table(name))
            written += 1
    if not written:
        raise ValueError(f'No site set of the study holds every station of the networks: {", ".join(needed)}')


def _timed(name, step, *arguments, **options):
    logging.info('Starting %s', name)
    start = perf_counter()
    step(*arguments, **options)
    logging.info('Finished %s in %.2f s', name, perf_counter()-start)


def _restricted(locations, stations):
    if not stations:
        return locations
    unknown = sorted(set(stations) - set(locations))
    if unknown:
        raise ValueError(f'Unknown stations for this site set: {", ".join(unknown)}')
    return {station: locations[station] for station in stations}


def run_study(study, steps=STEPS, satellites=None, site_sets=None, stations=None, samples=False, refresh=False):
    """Run the selected steps for every satellite with every site set."""
    satellites, site_sets = satellites or list(study.satellites), site_sets or list(study.site_sets)
    if 'grids' in steps:
        for name, geometry in study.grids():
            if name in site_sets:
                generate_grid(study.data_root, name, geometry, refresh)
    if 'weather' in steps:  # Shared by all satellites
        for site_set in site_sets:
            config = run_config(study, satellites[0], site_set)
            _timed(f'weather of {site_set}', run_weather_step, config,
                   _restricted(config['locations'], stations), refresh)
    if 'orbits' in steps:
        _timed('orbits', run_orbits_step, study, satellites, refresh)
    for satellite in satellites:
        for site_set in site_sets:
            config, label = run_config(study, satellite, site_set), f'{satellite}/{site_set}'
            locations = _restricted(config['locations'], stations)
            if 'passes' in steps:
                _timed(f'passes of {label}', run_passes_step, config, locations, refresh)
            if 'link' in steps:
                _timed(f'link budget of {label}', run_link_step, config, locations, samples, refresh)
            if 'summary' in steps:
                run_summary_step(config)
            if 'select' in steps and site_set == study.selection.get('sites'):
                options = {key: value for key, value in study.selection.items() if key != 'sites'}
                _timed(f'selection of {label}', select_stations, config, **options)
        # After every site set of the satellite, so the references have their summary
        if 'select' in steps and study.comparison.get('network') in site_sets:
            compare_references(study, satellite)
    if 'figures' in steps:
        _timed('figures', draw_study, study, satellites, site_sets)
