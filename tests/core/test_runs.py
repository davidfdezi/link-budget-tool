"""Run directories: identity, snapshots and the code that produced the results."""
import importlib.metadata
import json
import platform

import pytest

from link_budget.core import runs
from link_budget.core.config import read_yaml
from link_budget.core.runs import configuration_digest, load_run, prepare_run, run_paths, RunPaths
from support import default_config


def test_run_is_stable_and_its_snapshot_keeps_the_identity(tmp_path):
    config = default_config(tmp_path)
    paths = prepare_run(config)
    assert paths == prepare_run(config) == load_run(config) == RunPaths(tmp_path/'results', 'iss', 'test_sites')
    assert paths.capacity.is_dir() and paths.tables.is_dir()
    assert json.loads((paths.root/'metadata.json').read_text())['configuration_sha256'] == configuration_digest(config)
    assert configuration_digest(read_yaml(paths.root/'config.yml')) == configuration_digest(config)


def test_run_directory_rejects_another_configuration(tmp_path):
    config = default_config(tmp_path)
    run = prepare_run(config)
    snapshot = (run.root/'config.yml').read_bytes()
    config['mission_logic']['min_elevation_deg'] = 5
    with pytest.raises(ValueError, match='different configuration'):
        prepare_run(config)
    assert (run.root/'config.yml').read_bytes() == snapshot


def test_missing_run_is_not_created_by_a_lookup(tmp_path):
    config = default_config(tmp_path)
    with pytest.raises(FileNotFoundError, match='not prepared'):
        load_run(config)
    assert not run_paths(config).root.exists()


def test_storage_location_does_not_change_the_identity():
    config = default_config()
    original = configuration_digest(config)
    config['paths']['data_root'] = '/another/location'
    assert configuration_digest(config) == original


def test_run_records_the_code_and_environment_that_created_it(tmp_path):
    metadata = json.loads((prepare_run(default_config(tmp_path)).root/'metadata.json').read_text())
    recorded = metadata['provenance']
    assert recorded['dependencies']['numpy'] == importlib.metadata.version('numpy')
    assert recorded['python'] == platform.python_version()
    assert set(recorded['git']) == {'commit', 'dirty'}


def test_git_state_is_empty_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, 'SOURCE_ROOT', tmp_path)
    assert runs._git_state() == {'commit': None, 'dirty': None}
