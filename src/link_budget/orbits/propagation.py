"""Passes of a satellite over a ground site, sampled at the configured rate."""

import logging

import numpy as np
import pandas as pd
from skyfield.api import EarthSatellite, load, wgs84
from skyfield.nutationlib import iau2000b_radians

from link_budget.core.config import simulation_bounds
from link_budget.sources.orbital import load_validated_history

# Skyfield's find_events only locates contacts: its rise/set times were seen up to
# minutes away from the mask crossing. Each crossing is searched outward from the
# contact's highest point in steps of MASK_SEARCH_STEP_S, at most
# MASK_SEARCH_LIMIT_S away, and interpolated.
MASK_SEARCH_STEP_S = 10.0
MASK_SEARCH_LIMIT_S = 900.0  # Longer than half of any LEO contact above the mask



def with_iau2000b(times):
    """Use the 77-term IAU 2000B nutation instead of Skyfield's 1365-term IAU 2000A.

    The full series took most of the propagation time. The two series differ
    by about 1 mas, and nutation enters both the satellite and the station
    positions, so topocentric samples moved by 1e-11 degrees at most.
    """
    times._nutation_angles_radians = iau2000b_radians(times)
    return times


class OrbitPropagator:
    def __init__(self, config):
        self.config = config

        # Load time settings
        self.ts = load.timescale()
        self.start_date, self.end_date = simulation_bounds(self.config)
        self.time_resolution = float(self.config['settings']['time_resolution_hz'])
        if not np.isfinite(self.time_resolution) or self.time_resolution <= 0:
            raise ValueError('time_resolution_hz must be finite and positive')
        self.sample_step = pd.Timedelta(seconds=1.0 / self.time_resolution)
        if self.sample_step <= pd.Timedelta(0):
            raise ValueError('time_resolution_hz exceeds timestamp precision')

        # Minimum elevation angle for visibility
        self.min_elevation_deg = self.config['mission_logic']['min_elevation_deg']

        # Load satellite TLE data
        self._load_satellite()


    def _load_satellite(self):
        """Reject stale/incomplete histories before constructing SGP4 satellites."""
        records, report = load_validated_history(self.config)
        self.max_tle_age_days = report['max_tle_age_days']
        self.sat_history = sorted(
            (EarthSatellite.from_omm(self.ts, fields) for fields in records),
            key=lambda satellite: satellite.epoch.tt,
        )
        self._epoch_tt = np.array([satellite.epoch.tt for satellite in self.sat_history])
        logging.debug('Loaded %d orbital epochs of NORAD %s', len(self.sat_history), report['norad_cat_id'])

    def _nearest_epoch_satellite(self, target_time):
        """Satellite model of the epoch nearest to target_time (binary search), within the freshness limit."""
        index = int(np.searchsorted(self._epoch_tt, target_time.tt))
        candidates = [i for i in (index-1, index) if 0 <= i < len(self.sat_history)]
        best = min(candidates, key=lambda i: abs(self._epoch_tt[i] - target_time.tt))
        if abs(self._epoch_tt[best] - target_time.tt) > self.max_tle_age_days:
            raise ValueError('No orbital epoch close enough to the requested propagation time')
        return self.sat_history[best]

    def _mask_crossing(self, satellite, gs, anchor, direction):
        """Mask crossing reached by stepping from an above-mask anchor (-1 back, +1 ahead).

        Elevation falls monotonically away from a pass maximum, so the first step
        below the mask brackets the crossing, which is interpolated linearly.
        All steps are evaluated in one call, which costs about as much as one.
        """
        # Offsets in seconds from the anchor keep microsecond precision, which a
        # single Julian date (about 40 µs resolution) would not.
        def at_offset(seconds):
            return with_iau2000b(self.ts.tt_jd(anchor.whole, anchor.tt_fraction + seconds/86400))

        steps = int(MASK_SEARCH_LIMIT_S/MASK_SEARCH_STEP_S)
        t = direction*MASK_SEARCH_STEP_S*np.arange(steps + 1)
        e = (satellite - gs).at(at_offset(t)).altaz()[0].degrees - self.min_elevation_deg
        below = np.flatnonzero(e < 0)
        if len(below):
            i = below[0]  # e[0] is above the mask, so i >= 1
            return at_offset(t[i-1] + (t[i]-t[i-1])*e[i-1]/(e[i-1]-e[i]))
        raise ValueError(f'No elevation-mask crossing within {MASK_SEARCH_LIMIT_S:.0f} s '
                         f'of the contact at {anchor.utc_iso()}')

    def _contact_bounds(self, satellite, gs, rise, peaks, setting, start, end):
        """Exact bounds of one contact located by find_events, or None if below the mask.

        rise/setting are find_events guesses, or the chunk bounds of an open contact.
        """
        candidates = [*peaks, rise, setting]
        elevations = [(satellite - gs).at(time).altaz()[0].degrees for time in candidates]
        best = int(np.argmax(elevations))
        if elevations[best] < self.min_elevation_deg:
            return None  # Grazing contact that never clears the mask
        anchor = candidates[best]
        if rise is not start:
            rise = self._mask_crossing(satellite, gs, anchor, -1)
            rise = start if rise.tt < start.tt else rise
        if setting is not end:
            setting = self._mask_crossing(satellite, gs, anchor, 1)
            setting = end if setting.tt > end.tt else setting
        return (rise, setting) if setting.tt > rise.tt else None

    def _visible_windows(self, satellite, gs, start, end):
        """Above-mask contacts within a daily chunk, including open contacts.

        find_events only locates each contact (its rise and set times were seen
        minutes off the mask); the bounds are the crossings found outward from the
        contact's highest known point.
        """
        elevation = (satellite - gs).at(start).altaz()[0].degrees
        rise, peaks = (start if elevation >= self.min_elevation_deg else None), []
        times, events = satellite.find_events(
            gs, start, end, altitude_degrees=self.min_elevation_deg,
        )
        for time, event in zip(times, events):
            if event == 0 and rise is None:
                rise, peaks = time, []
            elif event == 1 and rise is not None:
                peaks.append(time)
            elif event == 2 and rise is not None:
                window = self._contact_bounds(satellite, gs, rise, peaks, time, start, end)
                if window is not None:
                    yield window
                rise = None
        if rise is not None:
            window = self._contact_bounds(satellite, gs, rise, peaks, end, start, end)
            if window is not None:
                yield window

    def _station_samples(self, gs):
        """Sample daily orbit models, retaining pass IDs across midnight.

        A row represents [timestamp, timestamp + sample_duration_s). The final
        row is clipped to the mask crossing or chunk end, whichever comes first.
        """
        frames = []
        pass_id = -1
        previous_end = None
        for day in pd.date_range(self.start_date, self.end_date, freq='D', inclusive='left'):
            chunk_end = min(day + pd.Timedelta(days=1), self.end_date)
            start = self.ts.from_datetime(day)
            end = self.ts.from_datetime(chunk_end)
            # The epoch nearest to the chunk centre halves the worst extrapolation
            # within the chunk; the per-pass age check below still applies.
            satellite = self._nearest_epoch_satellite(self.ts.from_datetime(day + (chunk_end - day)/2))
            for rise, setting in self._visible_windows(satellite, gs, start, end):
                # Skyfield timestamps round to microseconds; clamp to exact UTC bounds.
                window_start = max(pd.Timestamp(rise.utc_datetime()), day)
                window_end = min(pd.Timestamp(setting.utc_datetime()), chunk_end)
                if window_end <= window_start:
                    continue
                if window_start != previous_end:
                    pass_id += 1
                timestamps = pd.date_range(
                    window_start, window_end, freq=self.sample_step, inclusive='left',
                )
                times = with_iau2000b(self.ts.from_datetimes(timestamps.to_pydatetime()))
                if np.max(np.abs(times.tt - satellite.epoch.tt)) > self.max_tle_age_days:
                    raise ValueError('Selected orbital epoch is too far from samples in this pass')
                elevation, azimuth, slant_range = (satellite - gs).at(times).altaz()
                durations = np.minimum(
                    self.sample_step.value / 1e9,
                    (window_end - timestamps).total_seconds(),
                )
                frames.append(pd.DataFrame({
                    'pass_id': pass_id,
                    'timestamp': timestamps,
                    'sample_duration_s': durations,
                    'range_km': slant_range.km,
                    'elevation_deg': elevation.degrees,
                    'azimuth_deg': azimuth.degrees,
                }))
                previous_end = window_end

        if frames:
            return pd.concat(frames, ignore_index=True)
        return pd.DataFrame({
            'pass_id': pd.Series(dtype='int64'),
            'timestamp': pd.Series(dtype='datetime64[ns, UTC]'),
            **{name: pd.Series(dtype='float64') for name in
               ('sample_duration_s', 'range_km', 'elevation_deg', 'azimuth_deg')},
        })

    def passes(self, lat, lon, alt):
        """Samples of every pass over a site; empty if none is visible."""
        return self._station_samples(wgs84.latlon(lat, lon, elevation_m=alt))
