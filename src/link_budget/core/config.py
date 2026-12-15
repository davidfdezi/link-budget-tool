"""YAML configuration files, their numeric values and UTC calendar bounds."""

from datetime import datetime
import math
from pathlib import Path
import re

import pandas as pd
import yaml

# Largest distance (days) from any instant of the period to the nearest orbital epoch, unless the catalog sets one.
MAX_TLE_AGE_DAYS = 3.0


class SimulationLoader(yaml.SafeLoader):
    """Safe YAML loader accepting scientific notation such as 100e6."""


SimulationLoader.add_implicit_resolver(
    'tag:yaml.org,2002:float',
    re.compile(r'''^(?:
        [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+][0-9]+)?
        |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
        |[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$''', re.X),
    list('-+0123456789.'),
)


def read_yaml(path):
    """Mapping stored in a YAML file."""
    with Path(path).open() as stream:
        content = yaml.load(stream, Loader=SimulationLoader)
    if not isinstance(content, dict):
        raise ValueError(f'{path} must contain a YAML mapping')
    return content


def number(section, name, owner, *, minimum=None, above=None, maximum=None):
    """Finite numeric value of section[name], within [minimum, maximum] and above `above` when given.

    A missing or non-numeric value is an error, never a default; `owner` names the
    configuration block in the message.
    """
    try:
        value = float(section[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{owner} requires explicit numeric {name}') from exc
    if (not math.isfinite(value) or (minimum is not None and value < minimum)
            or (above is not None and value <= above) or (maximum is not None and value > maximum)):
        raise ValueError(f'Invalid {owner} parameter {name}: {value}')
    return value


def simulation_bounds(config):
    """Return [start, end) in UTC, including the configured final calendar day."""
    settings = config['settings']
    start = pd.Timestamp(datetime.strptime(str(settings['start_date']), '%Y-%m-%d'), tz='UTC')
    last_day = pd.Timestamp(datetime.strptime(str(settings['end_date']), '%Y-%m-%d'), tz='UTC')
    if last_day < start:
        raise ValueError('end_date must not precede start_date')
    return start, last_day + pd.Timedelta(days=1)


def max_tle_age_days(satellite):
    """Freshness limit of the orbital elements of a catalog satellite (days)."""
    return float(satellite.get('max_tle_age_days', MAX_TLE_AGE_DAYS))
