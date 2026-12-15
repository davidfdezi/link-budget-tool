"""Acquire and validate historical SGP4 elements for the configured satellite."""

from bisect import bisect_left
from datetime import datetime, UTC
import hashlib
import json
import logging
import math
from typing import NamedTuple
from urllib.parse import urlparse

import pandas as pd
import requests

from link_budget.core.config import max_tle_age_days, simulation_bounds
from link_budget.core.datastore import atomic_write, DataStore
from link_budget.core.http import get_within_limits

PROVIDERS = {
    'satchecker': 'https://satchecker.cps.iau.org/tools/get-tle-data/',
    'eth': 'https://satdb.ethz.ch/api/satellitedata/',
}


class OrbitalRequest(NamedTuple):
    path: object
    start: pd.Timestamp
    end: pd.Timestamp
    cat_id: int
    max_age_days: float


def orbital_request(config):
    """Archive file, period and freshness limit of the configured satellite."""
    start, end = simulation_bounds(config)
    satellite = config['satellite']
    cat_id = int(satellite['cat_id'])
    max_age_days = max_tle_age_days(satellite)
    if cat_id <= 0 or not math.isfinite(max_age_days) or max_age_days <= 0:
        raise ValueError('cat_id and max_tle_age_days must be positive and finite')
    return OrbitalRequest(DataStore(config).orbital_file, start, end, cat_id, max_age_days)


def _epoch(record):
    value = pd.Timestamp(record['EPOCH'])
    if pd.isna(value):
        raise ValueError('Invalid orbital epoch')
    return value.tz_localize('UTC') if value.tzinfo is None else value.tz_convert('UTC')


def select_records(records, cat_id):
    if not isinstance(records, list):
        raise ValueError('Orbital JSON must contain a list of OMM records')
    selected = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Invalid OMM record')
        if int(record.get('NORAD_CAT_ID', -1)) == cat_id:
            _epoch(record)
            selected.append(record)
    if not selected:
        raise ValueError(f'No orbital records for NORAD {cat_id}')
    return sorted(selected, key=_epoch)


def validate_coverage(records, cat_id, start, end, max_age_days):
    """Bound nearest-epoch age over the entire interval, including internal gaps.

    The worst distance occurs at an interval endpoint or halfway between epochs.
    This is a freshness check, not a guarantee of SGP4 position accuracy.
    """
    if not math.isfinite(max_age_days) or max_age_days <= 0 or end <= start:
        raise ValueError('Invalid coverage interval or maximum TLE age')
    selected = select_records(records, cat_id)
    epochs = sorted(set(_epoch(record).value for record in selected))
    lo, hi = start.value, end.value
    candidates = [lo, hi]
    candidates.extend((a+b)//2 for a, b in zip(epochs, epochs[1:]) if lo < (a+b)//2 < hi)
    worst_age_ns, worst_time = -1, lo
    for value in candidates:
        i = bisect_left(epochs, value)
        age = min(abs(value-epochs[j]) for j in [i-1, i] if 0 <= j < len(epochs))
        if age > worst_age_ns:
            worst_age_ns, worst_time = age, value
    worst_days = worst_age_ns / pd.Timedelta(days=1).value
    if worst_days > max_age_days:
        raise ValueError(
            f'Insufficient orbital coverage for NORAD {cat_id}: nearest epoch is '
            f'{worst_days:.3f} days away at {pd.Timestamp(worst_time, tz="UTC")}; '
            f'limit {max_age_days:g} days. Archive epochs: '
            f'{_epoch(selected[0])} to {_epoch(selected[-1])}. '
            'Obtain historical elements for the configured period; do not use current TLEs.'
        )
    return {
        'norad_cat_id': cat_id, 'record_count': len(selected),
        'epoch_start': _epoch(selected[0]).isoformat(),
        'epoch_end': _epoch(selected[-1]).isoformat(),
        'simulation_start': start.isoformat(), 'simulation_end_exclusive': end.isoformat(),
        'max_tle_age_days': max_age_days, 'worst_nearest_epoch_age_days': worst_days,
    }


def load_validated_history(config):
    path, start, end, cat_id, max_age = orbital_request(config)
    with path.open() as f:
        records = select_records(json.load(f), cat_id)
    report = validate_coverage(records, cat_id, start, end, max_age)
    return records, report


def _tle_to_omm(name, line1, line2, cat_id):
    from sgp4.api import Satrec
    from sgp4.exporter import export_omm
    from sgp4.io import verify_checksum
    verify_checksum(line1, line2)
    satellite = Satrec.twoline2rv(line1, line2)
    if satellite.satnum != cat_id or int(line2[2:7]) != cat_id:
        raise ValueError(f'Unexpected satellite in archive, expected NORAD {cat_id}')
    error, _, _ = satellite.sgp4(satellite.jdsatepoch, satellite.jdsatepochF)
    if error:
        raise ValueError(f'Invalid SGP4 elements for NORAD {cat_id}: code {error}')
    return export_omm(satellite, name.strip())


def _fetch_provider(provider, cat_id, start, end, margin_days):
    url = PROVIDERS[provider]
    if provider == 'satchecker':
        params = {'id': cat_id, 'id_type': 'catalog',
                  'start_date_jd': (start - pd.Timedelta(days=margin_days)).to_julian_date(),
                  'end_date_jd': (end + pd.Timedelta(days=margin_days)).to_julian_date()}
        rows = get_within_limits(url, params).json()['data']
        return [_tle_to_omm(row['satellite_name'], row['tle_line1'], row['tle_line2'], cat_id)
                for row in rows]

    params = {'norad-id': cat_id, 'start-datetime': start.strftime('%Y%m%dT%H%M'),
              'end-datetime': end.strftime('%Y%m%dT%H%M'), 'before': margin_days,
              'after': margin_days, 'without-frequency-data': 'True'}
    records, visited = [], set()
    while url:
        if url in visited or urlparse(url).netloc != 'satdb.ethz.ch':
            raise ValueError('Invalid ETH archive pagination URL')
        visited.add(url)
        payload = get_within_limits(url, params).json()
        for row in payload['results']:
            lines = [line.rstrip() for line in row['norad_str'].splitlines() if line.strip()]
            line1 = next(line for line in lines if line.startswith('1 '))
            line2 = next(line for line in lines if line.startswith('2 '))
            name = lines[0] if not lines[0].startswith('1 ') else str(cat_id)
            records.append(_tle_to_omm(name, line1, line2, cat_id))
        url, params = payload.get('next'), None
    return records


def ensure_orbital_data(config, refresh=False):
    """Reuse a valid local archive or download historical elements before propagation."""
    path, start, end, cat_id, max_age = orbital_request(config)
    if path.exists() and not refresh:
        try:
            _, report = load_validated_history(config)
            logging.info('Validated cached orbital history: %s', path)
            return path, report
        except (ValueError, KeyError) as exc:
            logging.warning('Orbital cache cannot cover this simulation: %s', exc)

    providers = config['satellite'].get('orbital_sources', ['satchecker', 'eth'])
    if not isinstance(providers, list) or not providers or any(p not in PROVIDERS for p in providers):
        raise ValueError(f'orbital_sources must be a nonempty list from {list(PROVIDERS)}')
    records, provenance, failures = [], [], []
    for provider in providers:
        try:
            downloaded = _fetch_provider(provider, cat_id, start, end, math.ceil(max_age))
            records.extend(downloaded)
            provenance.append({'provider': provider, 'url': PROVIDERS[provider], 'record_count': len(downloaded)})
            logging.info('Retrieved %d historical records from %s', len(downloaded), provider)
        except (requests.RequestException, ValueError, KeyError, StopIteration) as exc:
            logging.warning('Orbital source %s failed: %s', provider, exc)
            failures.append(f'{provider}: {exc}')
    if not records:
        raise RuntimeError('No historical orbital data retrieved. ' + '; '.join(failures))
    # Deduplicate equivalent records from the two archives while preserving the elements.
    unique = {json.dumps(row, sort_keys=True): row for row in records}
    records = select_records(list(unique.values()), cat_id)
    report = validate_coverage(records, cat_id, start, end, max_age)
    payload = (json.dumps(records, indent=2) + '\n').encode()
    metadata = {**report, 'retrieved_at_utc': datetime.now(UTC).isoformat(),
                'sources': provenance, 'source_failures': failures,
                'sha256': hashlib.sha256(payload).hexdigest()}
    with atomic_write(path) as temporary:
        temporary.write_bytes(payload)
    with atomic_write(path.with_suffix('.metadata.json')) as temporary:
        temporary.write_text(json.dumps(metadata, indent=2) + '\n')
    logging.info('Saved %d validated orbital records to %s', len(records), path)
    return path, report
