"""Historical orbital coverage, source conversion, caching and propagation guards."""
import json
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from link_budget.core.config import simulation_bounds
from link_budget.core.datastore import DataStore
from link_budget.sources.orbital import (
    _fetch_provider,
    _tle_to_omm,
    ensure_orbital_data,
    load_validated_history,
    select_records,
    validate_coverage,
)

LINE1 = '1 25544U 98067A   24015.46970181  .00019321  00000+0  35263-3 0  9995'
LINE2 = '2 25544  51.6401 357.0122 0004784  91.2694  52.9053 15.49425221434711'


def records(*dates):
    return [{'NORAD_CAT_ID': '25544', 'EPOCH': d} for d in dates]


def config_file(tmp_path, start='2024-01-15', end='2024-01-15', max_age=3):
    config = {'settings': {'start_date': start, 'end_date': end, 'time_resolution_hz': 1},
              'paths': {'data_root': str(tmp_path/'data')},
              'mission_logic': {'min_elevation_deg': 10},
              'satellite': {'name': 'ISS', 'cat_id': 25544,
                            'max_tle_age_days': max_age, 'orbital_sources': ['satchecker', 'eth']}}
    return config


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


def test_wrong_year_is_rejected():
    with pytest.raises(ValueError, match='Insufficient orbital coverage'):
        validate_coverage(records('2025-01-01'), 25544, pd.Timestamp('2024-01-01', tz='UTC'),
                          pd.Timestamp('2025-01-01', tz='UTC'), 3)


def test_internal_gap_is_rejected_despite_matching_endpoints():
    with pytest.raises(ValueError, match='5.000 days'):
        validate_coverage(records('2024-01-01', '2024-01-11'), 25544,
                          pd.Timestamp('2024-01-01', tz='UTC'), pd.Timestamp('2024-01-11', tz='UTC'), 3)


def test_exact_age_limit_and_worst_internal_midpoint():
    result = validate_coverage(records('2024-01-01', '2024-01-07'), 25544,
                               pd.Timestamp('2024-01-01', tz='UTC'), pd.Timestamp('2024-01-07', tz='UTC'), 3)
    assert result['worst_nearest_epoch_age_days'] == 3


def test_unrelated_first_record_does_not_hide_target_satellite():
    data = [{'NORAD_CAT_ID': 39433, 'EPOCH': '2024-01-01'}, *records('2024-01-02', '2024-01-01')]
    assert [r['EPOCH'] for r in select_records(data, 25544)] == ['2024-01-01', '2024-01-02']


@pytest.mark.parametrize('data', [[], [{'NORAD_CAT_ID': 123, 'EPOCH': '2024-01-01'}]])
def test_missing_satellite_is_rejected(data):
    with pytest.raises(ValueError, match='No orbital records'):
        select_records(data, 25544)


def test_tle_conversion_validates_checksum_and_catalog():
    omm = _tle_to_omm('ISS (ZARYA)  ', LINE1, LINE2, 25544)
    assert omm['NORAD_CAT_ID'] == 25544
    assert omm['EPOCH'].startswith('2024-01-15')
    assert omm['OBJECT_NAME'] == 'ISS (ZARYA)'
    with pytest.raises(ValueError):
        _tle_to_omm('ISS', LINE1[:-1]+'0', LINE2, 25544)
    with pytest.raises(ValueError, match='Unexpected satellite'):
        _tle_to_omm('ISS', LINE1, LINE2, 39433)


def test_download_deduplicates_and_saves_provenance(tmp_path):
    config = config_file(tmp_path)
    omm = _tle_to_omm('ISS', LINE1, LINE2, 25544)
    with patch('link_budget.sources.orbital._fetch_provider', return_value=[omm, omm]) as fetch:
        path, report = ensure_orbital_data(config)
    assert fetch.call_count == 2
    assert report['record_count'] == 1
    assert len(json.loads(path.read_text())) == 1
    metadata = json.loads(path.with_suffix('.metadata.json').read_text())
    assert len(metadata['sources']) == 2
    assert len(metadata['sha256']) == 64
    with patch('link_budget.sources.orbital._fetch_provider') as fetch:
        assert ensure_orbital_data(config)[0] == path
        fetch.assert_not_called()
    assert len(load_validated_history(config)[0]) == 1


def test_incomplete_download_does_not_replace_existing_file(tmp_path):
    config = config_file(tmp_path)
    path = DataStore(config).orbital_file
    path.parent.mkdir(parents=True)
    old = json.dumps(records('2025-01-01'))
    path.write_text(old)
    with patch('link_budget.sources.orbital._fetch_provider', return_value=records('2025-01-01')):
        with pytest.raises(ValueError, match='Insufficient orbital coverage'):
            ensure_orbital_data(config)
    assert path.read_text() == old
    assert not path.with_suffix('.metadata.json').exists()


def test_eth_pagination_collects_all_pages():
    response1, response2 = Mock(), Mock()
    row = {'norad_str': 'ISS\n'+LINE1+'\n'+LINE2}
    response1.json.return_value = {'results': [row], 'next': 'https://satdb.ethz.ch/api/satellitedata/?page=2'}
    response2.json.return_value = {'results': [row], 'next': None}
    with patch('link_budget.sources.orbital.get_within_limits', side_effect=[response1, response2]) as get:
        out = _fetch_provider('eth', 25544, pd.Timestamp('2024-01-15', tz='UTC'),
                              pd.Timestamp('2024-01-16', tz='UTC'), 3)
    assert len(out) == 2
    assert get.call_count == 2
    assert get.call_args.args == ('https://satdb.ethz.ch/api/satellitedata/?page=2', None)


def test_propagator_uses_matching_records_and_rejects_stale_queries(tmp_path):
    from link_budget.orbits.propagation import OrbitPropagator
    config = config_file(tmp_path)
    omm = _tle_to_omm('ISS', LINE1, LINE2, 25544)
    path = DataStore(config).orbital_file
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([dict(omm, NORAD_CAT_ID=123), omm]))
    propagator = OrbitPropagator(config)
    assert len(propagator.sat_history) == 1
    assert propagator.end_date-propagator.start_date == pd.Timedelta(days=1)
    t = propagator.ts.from_datetime(pd.Timestamp('2024-01-15', tz='UTC').to_pydatetime())
    assert propagator._nearest_epoch_satellite(t).model.satnum == 25544
    t = propagator.ts.from_datetime(pd.Timestamp('2025-01-15', tz='UTC').to_pydatetime())
    with pytest.raises(ValueError, match='close enough'):
        propagator._nearest_epoch_satellite(t)


def test_propagator_rejects_wrong_period_before_using_elements(tmp_path):
    from link_budget.orbits.propagation import OrbitPropagator
    config = config_file(tmp_path, start='2023-01-01', end='2023-12-31')
    path = DataStore(config).orbital_file
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([_tle_to_omm('ISS', LINE1, LINE2, 25544)]))
    with pytest.raises(ValueError, match='Insufficient orbital coverage'):
        OrbitPropagator(config)
