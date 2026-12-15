"""Acquisition time removed at the start of each pass in the real scenario."""

import numpy as np
import pandas as pd
import pytest

from link_budget.link.budget import LinkBudget
from support import default_config


def samples(stamp, count=1):
    return pd.DataFrame(dict(
        timestamp=pd.date_range(stamp, periods=count, freq='s', tz='UTC'), pass_id=0,
        sample_duration_s=1., range_km=480., elevation_deg=60., azimuth_deg=0.,
        visibility=50., wind_speed_10m=3., cloud_cover=0.))


def test_acquisition_time_is_removed_per_pass_including_partial_samples():
    config = default_config()
    config['link']['acquisition_time_s'] = 2.5
    frame = pd.concat([samples('2024-06-20T23:00:00', count=4),
                       samples('2024-06-20T23:10:00', count=4).assign(pass_id=1)], ignore_index=True)
    result = LinkBudget(config, 'vgo').evaluate(frame)
    np.testing.assert_allclose(result['Acquisition_fraction'], [0, 0, .5, 1]*2)
    np.testing.assert_allclose(result['Data_real_Mbps'],
                               125.*(1-result['Outage_real'])*result['Acquisition_fraction'])


@pytest.mark.parametrize('change', [lambda c: c['link'].pop('acquisition_time_s'),
                                    lambda c: c['link'].update(acquisition_time_s=-1.)])
def test_acquisition_time_is_explicit(change):
    config = default_config()
    change(config)
    with pytest.raises(ValueError, match='acquisition_time_s'):
        LinkBudget(config, 'vgo')


def test_acquisition_requires_pass_identifiers():
    frame = samples('2024-06-20T23:00:00').drop(columns='pass_id')
    with pytest.raises(ValueError, match='pass_id'):
        LinkBudget(default_config(), 'vgo').evaluate(frame)
