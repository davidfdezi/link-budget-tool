"""Configuration files: safe YAML, paths relative to the file, UTC bounds."""
import copy

import pytest
import yaml

from link_budget.core.config import read_yaml


def test_scientific_notation_and_safe_loader_isolation(tmp_path):
    original = copy.deepcopy(yaml.SafeLoader.yaml_implicit_resolvers)
    path = tmp_path/'config.yml'
    path.write_text('link:\n  data_rate_bps: 100e6\n  wavelength_m: 1550e-9\n')
    assert read_yaml(path)['link'] == {'data_rate_bps': 100e6, 'wavelength_m': 1550e-9}
    assert yaml.SafeLoader.yaml_implicit_resolvers == original


@pytest.mark.parametrize('text', ['', '- 1\n- 2\n', '42'])
def test_non_mapping_configuration_is_rejected(tmp_path, text):
    path = tmp_path/'config.yml'
    path.write_text(text)
    with pytest.raises(ValueError, match='mapping'):
        read_yaml(path)
