"""Per-pass volumes, the annual and monthly tables built from them, and clean imports."""

import pandas as pd
import pytest

from link_budget.core.results import pass_volumes, SCENARIOS, VOLUME_COLUMNS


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
