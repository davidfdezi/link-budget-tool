"""A study combines satellites, site sets and a period as data, and any period works."""
import json

import pytest
import yaml

from link_budget.core.datastore import DataStore, grid_file
from link_budget.core.runs import configuration_digest, run_paths
from link_budget.core.study import load_study, run_config
from support import ROOT

GRID = {'spacing_km': 100, 'origin': [40.0, -4.0], 'regions': {'a': [[-8.0, 37.0], [0.0, 37.0], [0.0, 43.0]]}}


def study_file(tmp_path, **changes):
    (tmp_path/'catalog.yml').write_text(yaml.safe_dump({
        'satellites': {'iss': {'name': 'ISS', 'cat_id': 25544}, 'other': {'name': 'OTHER', 'cat_id': 1}},
        'sites': {'named': {'locations': {'a': {'name': 'A', 'lat': 40., 'lon': -3., 'alt': 600.,
                                                'gs_type': 'large_aperture'}}},
                  'grid': {'gs_type': 'small_aperture', 'grid': GRID}}}))
    (tmp_path/'model.yml').write_text((ROOT/'configs/model.yml').read_text())
    spec = {'name': 'demo', 'model': 'model.yml', 'catalog': 'catalog.yml',
            'paths': {'data_root': 'data', 'results_root': 'results'},
            'period': {'start': '2024-01-01', 'end': '2024-12-31'},
            'satellites': ['iss', 'other'], 'sites': ['named', 'grid'], **changes}
    path = tmp_path/'demo.yml'
    path.write_text(yaml.safe_dump(spec))
    return path


def test_run_configuration_holds_everything_the_calculation_needs(tmp_path):
    study = load_study(study_file(tmp_path))
    config = run_config(study, 'iss', 'named')
    assert config['satellite']['cat_id'] == 25544
    assert list(config['locations']) == ['a']
    assert config['sites'] == {'name': 'named'}
    assert config['settings']['start_date'] == '2024-01-01'
    assert config['paths'] == {'data_root': str(tmp_path/'data'), 'results_root': str(tmp_path/'results/demo')}
    assert run_paths(config).root == tmp_path/'results/demo/runs/iss/named'
    assert run_paths(config).table('annual') == tmp_path/'results/demo/tables/named/annual_iss.csv'
    assert run_paths(config).figure('heatmap') == tmp_path/'results/demo/figures/named/heatmap_iss.png'
    assert 'link' in config and 'ground_optics' in config


def test_changing_the_period_needs_no_code_and_keeps_inputs_apart(tmp_path):
    first = run_config(load_study(study_file(tmp_path)), 'iss', 'named')
    other_year = load_study(study_file(tmp_path, name='demo_2025', period={'start': '2025-01-01', 'end': '2025-12-31'}))
    second = run_config(other_year, 'iss', 'named')
    assert run_paths(second).root == tmp_path/'results/demo_2025/runs/iss/named'
    assert DataStore(first).weather_file('a').parent.name == '2024-01-01_2024-12-31'
    assert DataStore(second).weather_file('a').parent.name == '2025-01-01_2025-12-31'
    assert DataStore(second).orbital_file == tmp_path/'data/orbital/25544/2025-01-01_2025-12-31.json'


def test_a_study_can_change_the_settings_of_the_model(tmp_path):
    base = run_config(load_study(study_file(tmp_path)), 'iss', 'named')
    other = run_config(load_study(study_file(tmp_path, settings={'weather_model': 'another'})), 'iss', 'named')
    assert other['settings']['weather_model'] == 'another'
    assert DataStore(other).weather_file('a') != DataStore(base).weather_file('a')


def test_a_study_can_override_parts_of_the_model(tmp_path):
    overrides = {'atmosphere': {'extinction': {'layer_depth_km': None, 'layer_top_km_asl': 1.0},
                                'clouds': {'model': 'cloud_cover_threshold', 'clear_below_percent': 50}}}
    base = run_config(load_study(study_file(tmp_path)), 'iss', 'named')
    other = run_config(load_study(study_file(tmp_path, model_overrides=overrides)), 'iss', 'named')
    model = base['atmosphere']['extinction']['model']
    assert other['atmosphere']['extinction'] == {'model': model, 'layer_top_km_asl': 1.0}
    assert other['atmosphere']['clouds'] == {'model': 'cloud_cover_threshold', 'clear_below_percent': 50}
    assert other['atmosphere']['scintillation'] == base['atmosphere']['scintillation']
    assert configuration_digest(other) != configuration_digest(base)


def test_grid_sites_come_from_the_generated_points(tmp_path):
    study = load_study(study_file(tmp_path))
    with pytest.raises(FileNotFoundError, match='has not been generated'):
        run_config(study, 'iss', 'grid')
    path = grid_file(study.data_root, 'grid', GRID)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'sites': {'g4000n00400w': {'lat': 40., 'lon': -4., 'alt': 500.}}}))
    config = run_config(study, 'iss', 'grid')
    assert config['locations'] == {'g4000n00400w': {'name': 'g4000n00400w', 'lat': 40., 'lon': -4., 'alt': 500.,
                                                    'gs_type': 'small_aperture'}}
    assert config['sites']['grid'] == GRID


def test_runs_of_a_study_have_independent_identities(tmp_path):
    study = load_study(study_file(tmp_path))
    reference = configuration_digest(run_config(study, 'iss', 'named'))
    assert reference != configuration_digest(run_config(study, 'other', 'named'))
    # The other site sets of the catalog do not enter this run.
    catalog = yaml.safe_load((tmp_path/'catalog.yml').read_text())
    catalog['sites']['grid']['gs_type'] = 'large_aperture'
    (tmp_path/'catalog.yml').write_text(yaml.safe_dump(catalog))
    assert configuration_digest(run_config(load_study(tmp_path/'demo.yml'), 'iss', 'named')) == reference


@pytest.mark.parametrize('field,name', [('satellites', 'unknown'), ('sites', 'unknown')])
def test_unknown_catalog_entries_list_the_available_ones(tmp_path, field, name):
    with pytest.raises(ValueError, match='available'):
        load_study(study_file(tmp_path, **{field: [name]}))


def test_the_versioned_study_resolves():
    study = load_study(ROOT/'configs/studies/iberia_2024_ukmo.yml')
    assert set(study.site_sets) == {'observatories', 'iberia_25km'}
