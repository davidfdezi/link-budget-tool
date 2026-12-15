"""YAML configuration files."""

from pathlib import Path
import re

import yaml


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
