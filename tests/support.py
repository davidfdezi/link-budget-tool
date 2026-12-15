"""Default model with fixed test sites, independent of the sites of any study."""
from copy import deepcopy
from pathlib import Path

import yaml

from link_budget.core.config import read_yaml
from link_budget.core.study import load_study

ROOT = Path(__file__).resolve().parents[1]

# A portable and a large station at known sites; physics tests refer to these IDs.
TEST_SITES = {
    'vgo': {'name': 'Vigo_Campus', 'lat': 42.16996139529612, 'lon': -8.68781081995837,
            'alt': 500, 'gs_type': 'small_aperture'},
    'iac_esa': {'name': 'IAC_OGS', 'lat': 28.30103420615265, 'lon': -16.51181555277779,
                'alt': 2400, 'gs_type': 'large_aperture'},
}


def default_config(root=None):
    """Resolved run configuration of the default model, stored under `root`."""
    config = read_yaml(ROOT/'configs/model.yml')
    config['settings'].update(start_date='2024-01-01', end_date='2024-12-31')
    config['satellite'] = read_yaml(ROOT/'configs/catalog.yml')['satellites']['iss']
    config['run'] = {'satellite': 'iss'}
    config['sites'] = {'name': 'test_sites'}
    config['locations'] = deepcopy(TEST_SITES)
    base = Path(root) if root else ROOT/'tests/unused'
    config['paths'] = {'data_root': str(base/'data'), 'results_root': str(base/'results')}
    return config


def network_study(tmp_path, **changes):
    """Study of one reference station `a` and a network of candidates `b` and `c`, all named sites."""
    (tmp_path/'catalog.yml').write_text(yaml.safe_dump({
        'satellites': {'iss': {'name': 'ISS', 'cat_id': 25544}},
        'sites': {'refs': {'locations': {'a': {'name': 'A', 'lat': 40., 'lon': -3., 'alt': 600.,
                                               'gs_type': 'large_aperture'}}},
                  'net': {'locations': {name: {'name': name, 'lat': 41., 'lon': -2., 'alt': 100.,
                                               'gs_type': 'small_aperture'} for name in 'bc'}}}}))
    (tmp_path/'model.yml').write_text((ROOT/'configs/model.yml').read_text())
    spec = {'name': 'demo', 'model': 'model.yml', 'catalog': 'catalog.yml',
            'paths': {'data_root': 'data', 'results_root': 'results'},
            'period': {'start': '2024-01-01', 'end': '2024-12-31'}, 'satellites': ['iss'], 'sites': ['refs', 'net'],
            'selection': {'sites': 'net', 'size': 2, 'swaps_up_to': 2, 'exact_up_to': 1},
            'comparison': {'references': 'refs', 'network': 'net'}, **changes}
    path = tmp_path/'demo.yml'
    path.write_text(yaml.safe_dump(spec))
    return load_study(path)
