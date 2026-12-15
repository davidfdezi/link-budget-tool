"""Studies: which satellites, sites and period to combine, as data rather than code.

A study file names a physical model, a catalog of satellites and site sets, a
period and the selections to combine. Every satellite with every site set is one
run, whose resolved configuration holds all that the calculation needs. A study
may also override parts of the model (`model_overrides`, merged key by key; a
null value removes a key), so a sensitivity case needs no copy of the model.
"""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from link_budget.core.config import read_yaml
from link_budget.core.datastore import grid_file


@dataclass(frozen=True)
class Study:
    name: str
    period: dict
    model: dict
    satellites: dict
    site_sets: dict
    data_root: Path
    root: Path  # Results of this study
    selection: dict
    comparison: dict

    def grids(self):
        """(name, geometry) of the site sets that are grids."""
        return [(name, spec['grid']) for name, spec in self.site_sets.items() if 'grid' in spec]


def _selected(names, catalog, kind):
    unknown = sorted(set(names) - set(catalog))
    if unknown:
        raise ValueError(f'Unknown {kind}: {", ".join(unknown)} (available: {", ".join(sorted(catalog))})')
    return {name: catalog[name] for name in names}


def _merge(base, changes):
    """Nested update of a model: dictionaries merge, null removes a key, values replace."""
    for key, value in changes.items():
        if value is None:
            base.pop(key, None)
        elif isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_study(path):
    path = Path(path).resolve()
    spec, base = read_yaml(path), path.parent
    catalog, model = read_yaml(base / spec['catalog']), read_yaml(base / spec['model'])
    model['settings'].update(spec.get('settings', {}))
    _merge(model, spec.get('model_overrides', {}))
    return Study(
        name=spec['name'], period=spec['period'], model=model,
        satellites=_selected(spec['satellites'], catalog['satellites'], 'satellites'),
        site_sets=_selected(spec['sites'], catalog['sites'], 'site sets'),
        data_root=(base / spec['paths']['data_root']).resolve(),
        root=(base / spec['paths']['results_root']).resolve() / spec['name'],
        selection=spec.get('selection', {}), comparison=spec.get('comparison', {}),
    )


def _locations(study, name):
    spec = study.site_sets[name]
    if 'grid' not in spec:
        return deepcopy(spec['locations'])
    path = grid_file(study.data_root, name, spec['grid'])
    if not path.is_file():
        raise FileNotFoundError(f'Grid {name} has not been generated: {path}; run the grids step first')
    return {site_id: {'name': site_id, **point, 'gs_type': spec['gs_type']}
            for site_id, point in json.loads(path.read_text())['sites'].items()}


def satellite_config(study, satellite):
    """Configuration of one satellite over the study period, without sites: what its orbital history needs."""
    config = deepcopy(study.model)
    config['settings'].update(start_date=str(study.period['start']), end_date=str(study.period['end']))
    config['satellite'] = dict(study.satellites[satellite])
    config['paths'] = {'data_root': str(study.data_root), 'results_root': str(study.root)}
    return config


def run_config(study, satellite, site_set):
    """Self-contained configuration of one satellite with one site set."""
    config = satellite_config(study, satellite)
    config['sites'] = {'name': site_set}
    if 'grid' in study.site_sets[site_set]:
        config['sites']['grid'] = deepcopy(study.site_sets[site_set]['grid'])
    config['locations'] = _locations(study, site_set)
    config['run'] = {'satellite': satellite}
    config['paths'] = config.pop('paths')  # Last, as in every stored run configuration
    return config
