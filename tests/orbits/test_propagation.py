"""Contacts retain their visible time at midnight and simulation boundaries."""
import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from skyfield.api import EarthSatellite, load, wgs84

from link_budget.core.datastore import DataStore
from link_budget.link.budget import LinkBudget
from link_budget.orbits.propagation import OrbitPropagator
from link_budget.workflow import steps
from support import default_config


class SyntheticSatellite:
    """Known visibility intervals, independent of sampling and event grouping."""

    def __init__(self, ts, windows):
        self.ts = ts
        self.windows = [(pd.Timestamp(start), pd.Timestamp(end)) for start, end in windows]
        self.epoch = ts.from_datetime(pd.Timestamp('2024-01-02T00:00Z'))
        self.requested_masks = []

    def __sub__(self, gs):
        return self

    def at(self, times):
        # Elevation 10° + 1°/s of signed distance to the nearest window edge: it
        # crosses the 10° mask exactly at the window bounds and linearly nearby.
        scalar = np.ndim(times.tt) == 0
        stamps = pd.to_datetime(np.atleast_1d(times.utc_datetime()), utc=True)
        distance = np.full(len(stamps), -1e9)
        for start, end in self.windows:
            inside = np.minimum((stamps - start).total_seconds(), (end - stamps).total_seconds())
            distance = np.maximum(distance, inside)
        elevation = 10. + distance
        elevation = elevation[0] if scalar else elevation
        return SimpleNamespace(altaz=lambda: (
            SimpleNamespace(degrees=elevation), SimpleNamespace(degrees=0.),
            SimpleNamespace(km=500.),
        ))

    def find_events(self, gs, start, end, altitude_degrees):
        self.requested_masks.append(altitude_degrees)
        events = []
        for rise, setting in self.windows:
            for stamp, event in [(rise, 0), (rise + (setting-rise)/2, 1), (setting, 2)]:
                if start.utc_datetime() < stamp <= end.utc_datetime():
                    events.append((stamp, event))
        events.sort()
        if not events:
            return [], []
        times = self.ts.from_datetimes([stamp for stamp, _ in events])
        return times, [event for _, event in events]


def propagator(hz=1):
    # Avoid disk/network setup: this fixture exercises the actual sampling methods.
    prop = OrbitPropagator.__new__(OrbitPropagator)
    prop.ts = load.timescale(builtin=True)
    prop.start_date = pd.Timestamp('2024-01-01T00:00Z')
    prop.end_date = pd.Timestamp('2024-01-03T00:00Z')
    prop.sample_step = pd.Timedelta(seconds=1/hz)
    prop.min_elevation_deg = 10.
    prop.max_tle_age_days = 3.
    return prop


@pytest.mark.parametrize('hz', [.5, 1, 2])
def test_complete_midnight_and_clipped_passes(hz):
    prop = propagator(hz)
    sat = SyntheticSatellite(prop.ts, [
        ('2023-12-31T23:59Z', '2024-01-01T00:00:01.25Z'),
        ('2024-01-01T12:00Z', '2024-01-01T12:00:02.25Z'),
        ('2024-01-01T23:59:58.5Z', '2024-01-02T00:00:01.25Z'),
        ('2024-01-02T23:59:58.75Z', '2024-01-03T00:00:30Z'),
    ])
    prop._nearest_epoch_satellite = lambda time: sat
    frame = prop._station_samples(object())
    assert frame.groupby('pass_id')['sample_duration_s'].sum().tolist() == pytest.approx(
        [1.25, 2.25, 2.75, 1.25], abs=1e-6,
    )
    assert frame['timestamp'].is_monotonic_increasing
    assert frame['timestamp'].is_unique
    assert frame['timestamp'].min() == prop.start_date
    ends = frame['timestamp'] + pd.to_timedelta(frame['sample_duration_s'], unit='s')
    assert ends.max() == prop.end_date
    assert (frame['sample_duration_s'] > 0).all()
    assert (frame['sample_duration_s'] <= 1/hz).all()
    assert set(sat.requested_masks) == {10.}
    midnight_pass = frame[frame['pass_id'] == 2]
    assert midnight_pass['timestamp'].min() < pd.Timestamp('2024-01-02T00:00Z')
    assert midnight_pass['timestamp'].max() >= pd.Timestamp('2024-01-02T00:00Z')


@pytest.mark.parametrize('visible', [False, True])
def test_no_rise_or_set_events_inside_period(visible):
    prop = propagator(1/21600)
    windows = [('2023-12-01T00:00Z', '2024-02-01T00:00Z')] if visible else []
    sat = SyntheticSatellite(prop.ts, windows)
    prop._nearest_epoch_satellite = lambda time: sat
    frame = prop._station_samples(object())
    if visible:
        assert frame['pass_id'].unique().tolist() == [0]
        assert frame['sample_duration_s'].sum() == 2*86400
    else:
        assert frame.empty
        assert str(frame['timestamp'].dtype) == 'datetime64[ns, UTC]'


def test_midnight_segments_use_their_own_daily_orbital_model():
    prop = propagator()
    windows = [('2024-01-01T23:59:58Z', '2024-01-02T00:00:02Z')]
    first = SyntheticSatellite(prop.ts, windows)
    second = SyntheticSatellite(prop.ts, windows)
    second_day = prop.start_date + pd.Timedelta(days=1)
    prop._nearest_epoch_satellite = lambda time: first if time.utc_datetime() < second_day else second
    frame = prop._station_samples(object())
    assert frame['pass_id'].unique().tolist() == [0]
    assert frame['sample_duration_s'].sum() == 4
    assert first.requested_masks == [10.]
    assert second.requested_masks == [10.]


def test_empty_propagation_replaces_stale_output(tmp_path, monkeypatch):
    prop = propagator()
    sat = SyntheticSatellite(prop.ts, [])
    prop._nearest_epoch_satellite = lambda time: sat
    monkeypatch.setattr(steps, 'OrbitPropagator', lambda config: prop)
    config, _ = passes_config(tmp_path)
    target = DataStore(config).passes_file('vgo')
    target.parent.mkdir(parents=True)
    target.write_text('obsolete output')
    steps.propagate_station('vgo', config)
    assert pd.read_parquet(target).empty
    assert list(target.parent.iterdir()) == [target]  # No temporary file is left behind


@pytest.mark.parametrize('hz', [.5, 1, 2])
def test_real_sgp4_contact_across_midnight_matches_unsplit_event_search(hz):
    prop = propagator(hz)
    prop.start_date = pd.Timestamp('2024-01-15T00:00Z')
    prop.end_date = pd.Timestamp('2024-01-17T00:00Z')
    sat = EarthSatellite(
        '1 25544U 98067A   24015.46970181  .00019321  00000+0  35263-3 0  9995',
        '2 25544  51.6401 357.0122 0004784  91.2694  52.9053 15.49425221434711',
        'ISS', prop.ts,
    )
    midnight = pd.Timestamp('2024-01-16T00:00Z')
    subpoint = wgs84.subpoint(sat.at(prop.ts.from_datetime(midnight)))
    gs = wgs84.latlon(subpoint.latitude.degrees, subpoint.longitude.degrees)
    prop._nearest_epoch_satellite = lambda time: sat
    frame = prop._station_samples(gs)
    times, events = sat.find_events(
        gs, prop.ts.from_datetime(prop.start_date), prop.ts.from_datetime(prop.end_date),
        altitude_degrees=prop.min_elevation_deg,
    )
    rises = [pd.Timestamp(t.utc_datetime()) for t, event in zip(times, events) if event == 0]
    sets = [pd.Timestamp(t.utc_datetime()) for t, event in zip(times, events) if event == 2]
    rise = max(t for t in rises if t < midnight)
    setting = min(t for t in sets if t > midnight)
    contact = frame[(frame['timestamp'] >= rise-pd.Timedelta(seconds=1)) & (frame['timestamp'] < setting)]
    assert contact['pass_id'].nunique() == 1
    assert contact['timestamp'].min() < midnight < contact['timestamp'].max()
    assert contact['sample_duration_s'].sum() == pytest.approx((setting-rise).total_seconds(), abs=1.)
    assert (contact['elevation_deg'] >= prop.min_elevation_deg - .05).all()

    # A stable, strong link isolates integration from the sensitivity threshold and fades.
    config = default_config()
    config['settings'].update(start_date='2024-01-15', end_date='2024-01-16', time_resolution_hz=hz)
    config['transmitter']['tx_power_dbm'] = 60
    config['link'].update(fade_model='mean_power', acquisition_time_s=0.)
    result = LinkBudget(config, 'vgo').evaluate(contact.assign(
        cloud_cover=40., visibility=50., wind_speed_10m=5.,
    ))
    assert result['Data_real_Mbps'].tolist() == pytest.approx([75.] * len(result))
    assert result['Data_real_Mbit'].sum() == pytest.approx(
        75 * (setting-rise).total_seconds(), abs=75.,
    )


def test_daily_orbital_model_is_the_epoch_nearest_to_the_chunk_centre():
    # Epochs 2.875 d before and 3 d after the first midnight: the midnight choice
    # (A) is 3.8 d from an evening pass, while the midday choice (B) is 2.1 d away.
    prop = propagator()
    window = [('2024-01-01T22:00Z', '2024-01-01T22:10Z')]
    first, second = SyntheticSatellite(prop.ts, window), SyntheticSatellite(prop.ts, window)
    first.epoch = prop.ts.from_datetime(pd.Timestamp('2023-12-29T03:00Z'))
    second.epoch = prop.ts.from_datetime(pd.Timestamp('2024-01-04T00:00Z'))
    prop.sat_history = [first, second]
    prop._epoch_tt = np.array([first.epoch.tt, second.epoch.tt])
    samples = prop._station_samples(None)
    assert len(samples) == 600
    assert second.requested_masks and not first.requested_masks


def passes_config(tmp_path):
    config = default_config(tmp_path)
    orbital_file = DataStore(config).orbital_file
    orbital_file.parent.mkdir(parents=True)
    orbital_file.write_text('[]')
    return config, orbital_file


def test_passes_are_shared_data_identified_by_geometry_only(tmp_path):
    config, orbital_file = passes_config(tmp_path)
    reference = DataStore(config).passes_file('vgo')
    assert reference.parent == tmp_path/'data/passes/25544/2024-01-01_2024-12-31'
    # Terminals, atmosphere and the other stations do not change the passes.
    changed = copy.deepcopy(config)
    changed['receiver']['sensitivity_w'] *= 2
    changed['atmosphere']['extinction']['model'] = 'none'
    changed['locations'].pop('iac_esa')
    assert DataStore(changed).passes_file('vgo') == reference
    for edit in [lambda c: c['locations']['vgo'].update(lat=42.2),
                 lambda c: c['locations']['vgo'].update(alt=10.),
                 lambda c: c['mission_logic'].update(min_elevation_deg=15),
                 lambda c: c['settings'].update(time_resolution_hz=2)]:
        changed = copy.deepcopy(config)
        edit(changed)
        assert DataStore(changed).passes_file('vgo') != reference
    orbital_file.write_text('[{}]')  # An updated archive invalidates the passes
    assert DataStore(config).passes_file('vgo') != reference


def test_stored_passes_are_reused_unless_refreshed(tmp_path, monkeypatch):
    config, _ = passes_config(tmp_path)
    target = DataStore(config).passes_file('vgo')
    target.parent.mkdir(parents=True)
    target.write_text('stored')
    computed = []
    monkeypatch.setattr(steps, 'run_station_jobs', lambda worker, jobs: computed.extend(job[0] for job in jobs))
    steps.run_passes_step(config, config['locations'])
    assert computed == ['iac_esa']
    computed.clear()
    steps.run_passes_step(config, config['locations'], refresh=True)
    assert computed == ['vgo', 'iac_esa']


def test_passes_follow_the_mask_where_the_event_search_is_off_by_minutes():
    # find_events put this pass's rise at 16° and its set at -12°: samples fell
    # below the horizon and broke the link budget (grid node 38.44° N, 4° W).
    prop = propagator()
    prop.start_date = pd.Timestamp('2024-05-14T00:00Z')
    prop.end_date = pd.Timestamp('2024-05-15T00:00Z')
    sat = EarthSatellite(
        '1 25544U 98067A   24135.83129568  .00019875  00000-0  33913-3 0  9999',
        '2 25544  51.6377 120.7390 0003280 166.5651 257.3857 15.51322185453378',
        'ISS', prop.ts,
    )
    gs = wgs84.latlon(38.4423, -4.0, elevation_m=769.)
    prop._nearest_epoch_satellite = lambda time: sat
    frame = prop._station_samples(gs)
    assert frame['elevation_deg'].min() >= prop.min_elevation_deg - 0.01
    contact = frame[frame['timestamp'].between('2024-05-14T03:00Z', '2024-05-14T03:30Z')]
    assert contact['pass_id'].nunique() == 1
    # Mask crossings from a dense 0.1 s elevation scan of the same model.
    stamps = pd.date_range('2024-05-14T03:05Z', '2024-05-14T03:30Z', freq='100ms')
    above = (sat - gs).at(prop.ts.from_datetimes(stamps.to_pydatetime())).altaz()[0].degrees >= 10
    rise, setting = stamps[np.argmax(above)], stamps[len(above) - np.argmax(above[::-1])]
    assert abs((contact['timestamp'].min() - rise).total_seconds()) < 0.2
    assert contact['sample_duration_s'].sum() == pytest.approx((setting - rise).total_seconds(), abs=0.2)


def test_grazing_pass_a_few_seconds_above_the_mask_is_kept():
    # Montsec: the ISS peaks at 10.001° for about 3 s; a 10 s search from the
    # set guess, already below the mask, stepped over it.
    prop = propagator()
    prop.start_date = pd.Timestamp('2024-03-08T00:00Z')
    prop.end_date = pd.Timestamp('2024-03-09T00:00Z')
    sat = EarthSatellite(
        '1 25544U 98067A   24068.54025358  .00015811  00000-0  28690-3 0  9996',
        '2 25544  51.6417  94.2056 0005970 341.8036 150.5040 15.49743686442949',
        'ISS', prop.ts,
    )
    gs = wgs84.latlon(42.051535, 0.729469, elevation_m=1570.)
    prop._nearest_epoch_satellite = lambda time: sat
    frame = prop._station_samples(gs)
    grazing = frame[frame['timestamp'].between('2024-03-08T20:19Z', '2024-03-08T20:20Z')]
    assert 0 < grazing['sample_duration_s'].sum() < 10
    assert frame['elevation_deg'].min() >= prop.min_elevation_deg - 0.01


def test_samples_match_skyfield_with_its_full_nutation_series():
    prop = propagator()
    prop.start_date = pd.Timestamp('2024-05-14T00:00Z')
    prop.end_date = pd.Timestamp('2024-05-15T00:00Z')
    sat = EarthSatellite(
        '1 25544U 98067A   24135.83129568  .00019875  00000-0  33913-3 0  9999',
        '2 25544  51.6377 120.7390 0003280 166.5651 257.3857 15.51322185453378',
        'ISS', prop.ts,
    )
    gs = wgs84.latlon(40.0, -4.0, elevation_m=700.)
    prop._nearest_epoch_satellite = lambda time: sat
    frame = prop._station_samples(gs)
    assert len(frame) > 1000
    times = prop.ts.from_datetimes(pd.DatetimeIndex(frame['timestamp']).to_pydatetime())  # IAU 2000A
    altitude, azimuth, distance = (sat - gs).at(times).altaz()
    assert np.abs(frame['elevation_deg'] - altitude.degrees).max() < 1e-9
    assert np.abs(frame['range_km'] - distance.km).max() < 1e-9
    assert np.abs(np.angle(np.exp(1j*np.radians(frame['azimuth_deg'] - azimuth.degrees)))).max() < 1e-9
