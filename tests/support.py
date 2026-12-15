"""Default model with fixed test sites, independent of the sites of any study."""
from copy import deepcopy
from pathlib import Path

from link_budget.core.config import read_yaml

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

