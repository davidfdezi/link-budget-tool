"""Closed fraction and volume share of passes grouped by peak elevation."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from link_budget.core.results import SCENARIOS, write_pass_volumes
from link_budget.reporting.elevation import elevation_bins, elevation_profile, pass_time_closure
from link_budget.reporting.figures.elevation import elevation_figure


def passes(peaks, minutes, real_mbit):
    start = pd.Timestamp('2024-01-01', tz='UTC') + pd.to_timedelta(range(len(peaks)), unit='h')
    return pd.DataFrame({'pass_id': range(len(peaks)), 'start': start,
                         'end': start + pd.to_timedelta(minutes, unit='min'), 'max_elevation_deg': peaks,
                         **{name: real_mbit for name in SCENARIOS}})


def test_passes_are_grouped_by_peak_elevation(tmp_path):
    # At 100 Mbit/s a 10-minute pass carries at most 60000 Mbit.
    write_pass_volumes(passes([15., 18., 75.], [10, 10, 10], [60000., 0., 30000.]),
                       tmp_path/'a_pass_volumes.parquet', 'code')
    # A peak just below the mask counts in the first bin, not in a 0-10 degree bin.
    write_pass_volumes(passes([12., 9.997], [10, 0], [30000., 0.]), tmp_path/'b_pass_volumes.parquet', 'code')
    table = elevation_profile(tmp_path, 100e6, mask_deg=10.)
    assert table['elevation_from_deg'].tolist() == [10, 70]
    assert table['passes_per_station'].tolist() == [2., .5]
    assert table['closed_fraction_real'].tolist() == pytest.approx([90000/180000, .5])
    assert table['volume_share_pct_real'].tolist() == pytest.approx([75., 25.])
    plt.close(elevation_figure('test', {'set (terminal)': table}))
    assert plt.get_fignums() == []


def test_closed_fractions_are_weighted_by_pass_time():
    # The second bin holds three times the pass time of the first.
    profile = pd.DataFrame({'passes_per_station': [1., 3.], 'mean_duration_s': [100., 100.],
                            **{f'closed_fraction_{name}': [1., .2] for name in SCENARIOS}})
    closure = pass_time_closure(profile)
    assert closure.columns.tolist() == [f'closed_fraction_{name}' for name in SCENARIOS]
    assert closure['closed_fraction_real'].tolist() == pytest.approx([(1 + 3*.2)/4])


def test_an_empty_run_has_no_profile(tmp_path):
    with pytest.raises(ValueError, match='No pass volumes'):
        elevation_profile(tmp_path, 100e6, mask_deg=10.)


def test_bins_count_below_the_mask_at_the_mask_and_the_zenith_in_the_last_bin():
    bins = elevation_bins(pd.Series([9.999, 10., 19.9, 89.9, 90.]), mask_deg=10., bin_deg=10)
    assert bins.tolist() == [10, 10, 10, 80, 80]
