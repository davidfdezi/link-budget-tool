"""Short-exposure turbulent image capture derived from the Fried parameter."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import j0, j1

from link_budget.link.budget import LinkBudget
from link_budget.link.channel.seeing import D_OVER_R0_MAX, encircled_energy, fried_parameter_m, SeeingDetectorCapture
from support import default_config


@pytest.mark.parametrize('radius', [.61, 1., 5., 16.])
def test_diffraction_limited_capture_matches_airy_encircled_energy(radius):
    v = np.pi*radius
    assert encircled_energy(0., radius)[0] == pytest.approx(1-j0(v)**2-j1(v)**2, abs=1e-5)


def test_hufnagel_valley_5_7_gives_five_centimetre_r0_at_500_nm():
    def profile(h):
        return (8.148e-56*21**2*h**10*np.exp(-h/1000) + 2.7e-16*np.exp(-h/1500)
                + 1.7e-14*np.exp(-h/100))

    integral = quad(profile, 0, 20000, limit=300, points=[100, 1000, 10000])[0]
    assert fried_parameter_m(500e-9, integral, np.pi/2) == pytest.approx(.05, abs=.003)


def test_turbulence_and_rx_jitter_reduce_capture_monotonically():
    capture = SeeingDetectorCapture(1550e-9, 1., 100e-6, 2.305, 19.393e-6)
    aligned, pointing = capture.losses_db(np.array([1., .2, .05]))
    assert np.all(np.diff(aligned) > 0) and np.all(pointing > 0)
    still = SeeingDetectorCapture(1550e-9, 1., 100e-6, 2.305, 0.)
    assert still.losses_db(np.array([.2]))[1] == pytest.approx(0., abs=1e-12)
    with pytest.raises(ValueError, match='outside the tabulated'):
        capture.losses_db(1/(2*D_OVER_R0_MAX))


@pytest.mark.parametrize('change,match', [
    (lambda c: c['ground_optics']['small_aperture']['focal_plane'].update(spot_radius_1e2_m=1e-5),
     'derived from r0'),
    (lambda c: c['atmosphere']['scintillation'].update(model='none'), 'Cn²'),
])
def test_turbulent_image_settings_are_explicit(change, match):
    config = default_config()
    change(config)
    with pytest.raises(ValueError, match=match):
        LinkBudget(config, 'vgo')
