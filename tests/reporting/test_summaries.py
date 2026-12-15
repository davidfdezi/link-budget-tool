"""Per-pass volumes, the annual and monthly tables built from them, and clean imports."""
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from link_budget.core.results import pass_volumes, read_pass_volumes, result_files, SCENARIOS, VOLUME_COLUMNS
from link_budget.reporting.summaries import generate_annual_summary, generate_monthly_summary

ROOT = Path(__file__).resolve().parents[2]


def sample_results():
    """Per-sample results of two passes: 00:00-00:02 and 04:00-04:02."""
    frame = pd.DataFrame({'timestamp': pd.to_datetime([
        '2024-01-01T00:00Z', '2024-01-01T00:01Z',
        '2024-01-01T04:00Z', '2024-01-01T04:01Z',
    ]), 'pass_id': [0, 0, 1, 1], 'sample_duration_s': 60., 'elevation_deg': [10., 30., 50., 20.]})
    for column in VOLUME_COLUMNS.values():
        frame[column] = [1., 2., 3., 4.]
    return frame


def test_pass_volumes_integrate_each_pass_with_its_exact_interval():
    passes = pass_volumes(sample_results())
    assert passes['pass_id'].tolist() == [0, 1]
    assert passes['end'].tolist() == pd.to_datetime(['2024-01-01T00:02Z', '2024-01-01T04:02Z']).tolist()
    assert passes['max_elevation_deg'].tolist() == [30., 50.]
    assert passes[list(SCENARIOS)].sum(axis=1).tolist() == [15., 35.]
    with pytest.raises(ValueError, match='pass_id'):
        pass_volumes(sample_results().drop(columns='pass_id'))


def test_old_per_sample_files_are_not_read_as_pass_volumes(tmp_path):
    sample_results().to_parquet(tmp_path / 'vgo_samples.parquet')
    assert list(result_files(tmp_path)) == []
    path = tmp_path / 'vgo_pass_volumes.parquet'
    pass_volumes(sample_results()).drop(columns='max_elevation_deg').to_parquet(path)
    with pytest.raises(ValueError, match='recompute the link step'):
        read_pass_volumes(path)


@pytest.mark.parametrize('generate', [generate_annual_summary, generate_monthly_summary])
def test_unreadable_result_stops_the_summary_instead_of_counting_as_zero(tmp_path, generate):
    good = tmp_path / 'vgo_pass_volumes.parquet'
    pass_volumes(sample_results()).to_parquet(good)
    bad = tmp_path / 'omt_pass_volumes.parquet'
    bad.write_bytes(b'not parquet')
    with pytest.raises(ValueError, match='omt_pass_volumes'):
        generate(tmp_path, tmp_path/'summary.csv')
    assert list(tmp_path.glob('*.csv')) == []


def test_active_modules_import_without_network_or_root_logging(tmp_path):
    script = '''
import importlib
import logging
from unittest.mock import patch
modules = ['link_budget.cli', 'link_budget.workflow.steps']
with patch('requests.sessions.Session.request', side_effect=AssertionError('network during import')):
    for name in modules:
        importlib.import_module(name)
assert not logging.getLogger().handlers, 'module import configured root logging'
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND='Agg')
    result = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())
