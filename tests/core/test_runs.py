"""Run directories: identity, snapshots and the code that produced the results."""
import importlib.metadata
import json
from pathlib import Path
import platform

import pandas as pd
import pytest

from link_budget.core import results, runs
from link_budget.core.config import read_yaml
from link_budget.core.results import pass_volumes_code, read_pass_volumes, result_files, SCENARIOS, write_pass_volumes
from link_budget.core.runs import code_identity, configuration_digest, load_run, prepare_run, run_paths, RunPaths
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
    config['link']['data_rate_bps'] = 200e6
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
    assert recorded['code_sha256'] == code_identity()
    assert recorded['dependencies']['numpy'] == importlib.metadata.version('numpy')
    assert recorded['python'] == platform.python_version()
    assert set(recorded['git']) == {'commit', 'dirty'}


def test_code_identity_follows_the_calculation_only(tmp_path, monkeypatch):
    (tmp_path/'link').mkdir()
    (tmp_path/'reporting').mkdir()
    (tmp_path/'link/model.py').write_text('GAIN = 1\n')
    (tmp_path/'reporting/figure.py').write_text('COLOR = 1\n')
    monkeypatch.setattr(runs, 'SOURCE_ROOT', tmp_path)

    def identity():
        code_identity.cache_clear()
        return code_identity()
    original = identity()
    (tmp_path/'reporting/figure.py').write_text('COLOR = 2\n')
    assert identity() == original
    (tmp_path/'link/model.py').write_text('GAIN = 2\n')
    assert identity() != original
    code_identity.cache_clear()


def test_git_state_is_empty_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, 'SOURCE_ROOT', tmp_path)
    assert runs._git_state() == {'commit': None, 'dirty': None}


def station_volumes():
    return pd.DataFrame({'pass_id': [0], 'start': pd.to_datetime(['2024-01-01T00:00Z']),
                         'end': pd.to_datetime(['2024-01-01T00:05Z']), 'max_elevation_deg': [40.],
                         **dict.fromkeys(SCENARIOS, [1.])})


def test_volumes_keep_their_code_stamp_and_their_content(tmp_path):
    target = tmp_path/'vgo_pass_volumes.parquet'
    write_pass_volumes(station_volumes(), target, 'code')
    assert pass_volumes_code(target) == 'code'
    assert read_pass_volumes(target)['real'].tolist() == [1.]
    assert pass_volumes_code(tmp_path/'missing.parquet') is None


def test_interrupted_write_leaves_no_partial_result(tmp_path, monkeypatch):
    target = tmp_path/'vgo_pass_volumes.parquet'
    write_pass_volumes(station_volumes(), target, 'first')

    def cut(table, where):
        Path(where).write_bytes(b'partial')
        raise OSError('disk full')
    monkeypatch.setattr(results.pq, 'write_table', cut)
    with pytest.raises(OSError, match='disk full'):
        write_pass_volumes(station_volumes(), target, 'second')
    assert pass_volumes_code(target) == 'first'
    assert [station for station, _ in result_files(tmp_path)] == ['vgo']
