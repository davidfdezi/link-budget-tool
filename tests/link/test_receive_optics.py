"""Mean capture against independent offset-aperture integration and limits."""

import copy

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import ncx2

from link_budget.link.terminals.receive_optics import build_detector_collection, GaussianCircularDetector


def inputs():
    optics = dict(focal_plane=dict(image_model='gaussian', effective_focal_length_m=1.12,
                                  spot_radius_1e2_m=20e-6),
                  pointing=dict(radial_rms_rad=20e-6))
    receiver = dict(detector_geometry=dict(shape='circular', active_diameter_m=80e-6))
    return optics, receiver


@pytest.mark.parametrize('rms', [0., 10e-6, 20e-6, 100e-6])
def test_mean_capture_matches_integrated_offset_detector_probability(rms):
    optics, receiver = inputs()
    optics['pointing']['radial_rms_rad'] = rms
    model = GaussianCircularDetector(optics, receiver)
    # Offset Gaussian spot integrated over the circular detector is a noncentral
    # chi-square CDF. Average it over squared Rayleigh displacement independently.
    sigma = model.spot_radius_m/2
    radius_sq = (model.detector_radius_m/sigma)**2
    offset_sq = (model.focal_length_m*rms/sigma)**2
    expected, _ = quad(lambda t: np.exp(-t)*ncx2.cdf(radius_sq, 2, offset_sq*t),
                       0, np.inf, epsabs=1e-12)
    assert model.mean_fraction == pytest.approx(expected, rel=1e-10)
    total_loss = model.aligned_loss_db+model.pointing_loss_db
    assert 10**(-total_loss/10) == pytest.approx(expected, rel=1e-10)


def test_zero_jitter_retains_finite_detector_clipping():
    optics, receiver = inputs()
    optics['pointing']['radial_rms_rad'] = 0.
    receiver['detector_geometry']['active_diameter_m'] = 40e-6
    model = GaussianCircularDetector(optics, receiver)
    assert model.mean_fraction == pytest.approx(1-np.exp(-2))
    assert model.pointing_loss_db == 0.
    assert model.aligned_loss_db > 0


def test_capture_depends_on_relative_geometry_and_angular_error():
    optics, receiver = inputs()
    baseline = GaussianCircularDetector(optics, receiver)
    for change in ('larger_detector', 'smaller_focal_length', 'smaller_spot', 'smaller_jitter'):
        changed_optics, changed_receiver = copy.deepcopy((optics, receiver))
        if change == 'larger_detector':
            changed_receiver['detector_geometry']['active_diameter_m'] *= 2
        elif change == 'smaller_focal_length':
            changed_optics['focal_plane']['effective_focal_length_m'] /= 2
        elif change == 'smaller_spot':
            changed_optics['focal_plane']['spot_radius_1e2_m'] /= 2
        else:
            changed_optics['pointing']['radial_rms_rad'] /= 2
        assert GaussianCircularDetector(changed_optics, changed_receiver).mean_fraction > baseline.mean_fraction
    optics['focal_plane']['effective_focal_length_m'] *= 10
    optics['focal_plane']['spot_radius_1e2_m'] *= 10
    receiver['detector_geometry']['active_diameter_m'] *= 10
    assert GaussianCircularDetector(optics, receiver).mean_fraction == pytest.approx(baseline.mean_fraction)


@pytest.mark.parametrize('section,field,value', [
    ('detector_geometry', 'active_diameter_m', 0.),
    ('detector_geometry', 'active_diameter_m', np.nan),
    ('focal_plane', 'effective_focal_length_m', -1.),
    ('focal_plane', 'spot_radius_1e2_m', 0.),
    ('pointing', 'radial_rms_rad', -1.),
    ('pointing', 'radial_rms_rad', np.inf),
    ('pointing', 'radial_rms_rad', None),
])
def test_invalid_optical_inputs_are_rejected(section, field, value):
    optics, receiver = inputs()
    (receiver if section == 'detector_geometry' else optics)[section][field] = value
    with pytest.raises(ValueError, match=field):
        build_detector_collection(optics, receiver)


@pytest.mark.parametrize('section,field', [
    ('detector_geometry', 'active_diameter_m'), ('focal_plane', 'effective_focal_length_m'),
    ('focal_plane', 'spot_radius_1e2_m'), ('pointing', 'radial_rms_rad'),
])
def test_required_optical_inputs_are_not_guessed(section, field):
    optics, receiver = inputs()
    del (receiver if section == 'detector_geometry' else optics)[section][field]
    with pytest.raises(ValueError, match=field):
        build_detector_collection(optics, receiver)


@pytest.mark.parametrize('section', ['detector_geometry', 'focal_plane', 'pointing'])
def test_image_configuration_is_required(section):
    optics, receiver = inputs()
    del (receiver if section == 'detector_geometry' else optics)[section]
    with pytest.raises(ValueError, match=section):
        build_detector_collection(optics, receiver)


def test_unsupported_image_or_detector_shape_is_rejected():
    optics, receiver = inputs()
    receiver['detector_geometry']['shape'] = 'square'
    with pytest.raises(ValueError, match='shape'):
        build_detector_collection(optics, receiver)
    receiver['detector_geometry']['shape'] = 'circular'
    optics['focal_plane']['image_model'] = 'airy'
    with pytest.raises(ValueError, match='image_model'):
        build_detector_collection(optics, receiver)
