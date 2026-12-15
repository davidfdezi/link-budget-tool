"""Storage of shared inputs."""

import pandas as pd
import pyarrow.parquet as pq
import pytest

from link_budget.core.datastore import write_passes


@pytest.mark.parametrize('rows', [3, 0])
def test_passes_are_stored_compactly_without_loss(tmp_path, rows):
    samples = pd.DataFrame({
        'pass_id': pd.Series(range(rows), dtype='int64'),
        'timestamp': pd.date_range('2024-01-01', periods=rows, freq='s', tz='UTC'),
        'sample_duration_s': [1.0]*rows,
        'range_km': [1234.5678901234, 1230.0000000001, 1225.5][:rows],
    })
    path = tmp_path/'passes'/'site.parquet'
    write_passes(samples, path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), samples)
    if rows:  # An empty table has no row group to inspect
        assert pq.ParquetFile(path).metadata.row_group(0).column(3).compression == 'ZSTD'
