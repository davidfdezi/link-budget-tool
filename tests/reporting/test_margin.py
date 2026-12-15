"""Clear-sky link margin of samples grouped by instantaneous elevation."""

import pandas as pd
import pytest

from link_budget.core.results import write_pass_volumes
from link_budget.reporting.margin import margin_profile, PROFILE_COLUMNS, run_margins


def test_samples_are_grouped_by_elevation():
    # Elevations below the mask count at the mask and the zenith in the last bin.
    samples = pd.DataFrame({'elevation_deg': [9.999, 12., 15., 19., 45., 90.],
                            'Margin_real_dB': [-4., -2., 1., 3., 6., 9.]})
    table = margin_profile(samples, mask_deg=10.)
    assert table['elevation_from_deg'].tolist() == [10, 40, 80]
    assert table['elevation_to_deg'].tolist() == [20, 50, 90]
    assert table['samples'].tolist() == [4, 1, 1]
    assert table['margin_median_db'].tolist() == pytest.approx([-.5, 6., 9.])
    assert table['positive_fraction'].tolist() == pytest.approx([.5, 1., 1.])
    assert table['margin_p10_db'][0] == pytest.approx(pd.Series([-4., -2., 1., 3.]).quantile(.1))


def test_the_margin_needs_samples_with_a_margin():
    empty = margin_profile(pd.DataFrame({'elevation_deg': [], 'Margin_real_dB': []}), mask_deg=10.)
    assert empty.empty and empty.columns.tolist() == PROFILE_COLUMNS
    with pytest.raises(ValueError, match='Margin_real_dB'):
        margin_profile(pd.DataFrame({'elevation_deg': [20.]}), mask_deg=10.)


def test_the_run_table_gathers_the_profiles_of_the_stations_with_volumes(tmp_path):
    volumes = pd.DataFrame({'pass_id': [0], 'start': pd.to_datetime(['2024-01-01T00:00Z']),
                            'end': pd.to_datetime(['2024-01-01T00:05Z']), 'max_elevation_deg': [40.],
                            'ideal': [1.], 'pointing': [1.], 'atmosphere': [1.], 'weather': [1.], 'real': [1.]})
    for station in ('a', 'b'):
        write_pass_volumes(volumes, tmp_path/f'{station}_pass_volumes.parquet', 'code')
    profile = margin_profile(pd.DataFrame({'elevation_deg': [15., 45.], 'Margin_real_dB': [-1., 2.]}), mask_deg=10.)
    profile.to_parquet(tmp_path/'a_margin_profile.parquet', index=False)
    with pytest.raises(ValueError, match='b has no margin profile'):
        run_margins(tmp_path)
    profile.iloc[:0].to_parquet(tmp_path/'b_margin_profile.parquet', index=False)  # No samples
    table = run_margins(tmp_path)
    assert table.columns.tolist() == ['station', *PROFILE_COLUMNS]
    assert table['station'].tolist() == ['a', 'a']
