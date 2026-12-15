"""Reference coefficients, transition limits and atmospheric capacity effects."""

import numpy as np
import pytest

from link_budget.link.channel.atmosphere import kim_extinction_db_per_km
from link_budget.link.channel.turbulence import aperture_averaging_factor


@pytest.mark.parametrize('visibility, expected', [(.05, 340.), (.2, 85.), (.5, 34.)])
@pytest.mark.parametrize('wavelength', [785e-9, 1550e-9])
def test_dense_fog_matches_kim_table_4(visibility, expected, wavelength):
    assert kim_extinction_db_per_km(visibility, wavelength) == pytest.approx(expected, rel=.002)


@pytest.mark.parametrize('boundary', [.5, 1., 6.])
def test_low_visibility_transitions_are_continuous(boundary):
    values = kim_extinction_db_per_km([boundary-1e-8, boundary, boundary+1e-8], 1550e-9)
    assert values == pytest.approx([values[1]] * 3, rel=1e-6)


def test_high_visibility_regimes_preserve_published_step():
    # q=1.3 at 50 km, q=1.6 above it: the published empirical model jumps here.
    scale = (10 / np.log(10)) * 3.91
    assert kim_extinction_db_per_km([10., 50., 100.], 1550e-9) == pytest.approx([
        scale/10 * (1550/550)**(-1.3),
        scale/50 * (1550/550)**(-1.3),
        scale/100 * (1550/550)**(-1.6),
    ])


@pytest.mark.parametrize('visibility', [-1., np.nan, np.inf])
def test_invalid_visibility_is_rejected(visibility):
    with pytest.raises(ValueError, match='visibility'):
        kim_extinction_db_per_km(visibility, 1550e-9)


def test_aperture_averaging_matches_itu_formula_in_micrometres():
    ratio = .3**2*np.sin(np.radians(30))/(2000*1.55)
    expected = 1/(1+1.1e7*ratio**(7/6))
    assert aperture_averaging_factor(.3, 1550e-9, np.radians(30), 2000) == pytest.approx(expected)
