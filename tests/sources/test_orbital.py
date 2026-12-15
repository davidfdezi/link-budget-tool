"""Historical orbital coverage, source conversion, caching and propagation guards."""

import pandas as pd
import pytest

from link_budget.core.config import simulation_bounds


def test_calendar_end_date_is_inclusive():
    start, end = simulation_bounds({'settings': {'start_date': '2024-01-01', 'end_date': '2024-12-31'}})
    assert start == pd.Timestamp('2024-01-01T00:00Z')
    assert end == pd.Timestamp('2025-01-01T00:00Z')
    assert (end-start).days == 366


def test_single_day_has_full_day_duration():
    start, end = simulation_bounds({'settings': {'start_date': '2024-01-15', 'end_date': '2024-01-15'}})
    assert end-start == pd.Timedelta(days=1)


def test_reversed_period_is_rejected():
    with pytest.raises(ValueError, match='end_date'):
        simulation_bounds({'settings': {'start_date': '2024-02-01', 'end_date': '2024-01-01'}})
