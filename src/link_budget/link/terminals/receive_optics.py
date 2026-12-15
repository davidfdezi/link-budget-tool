"""Mean image capture by a circular data detector.

Two image models: a fixed Gaussian image (circular aperture integration: Khwaja
and Reza, doi:10.1364/AO.58.001048) or the short-exposure turbulent image derived
from r0 (seeing.py). In both, the jitter convolution follows from unbiased
isotropic Gaussian displacement, and the image excludes this displacement.
See README for assumptions.
"""

import numpy as np

from link_budget.core.config import number
from link_budget.link.channel.seeing import SeeingDetectorCapture

OWNER = 'receive optics'


def _section(config, name):
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f'Receive optics requires explicit {name} mapping')
    return section


def _log_capture_fraction(radius_m, spot_radius_m):
    """Log of 1-exp(-2*a²/w²), retaining both small capture and tiny clipping."""
    exponent = 2*(radius_m/spot_radius_m)**2
    if exponent < np.log(2):
        return np.log(-np.expm1(-exponent))
    return np.log1p(-np.exp(-exponent))


class GaussianCircularDetector:
    """Analytical mean capture, independent of receiver noise and TX pointing.

    w is the image intensity 1/e² radius. For a focal length f and angular
    radial RMS r, convolution gives w_eff² = w² + 2*f²*r². Losses are positive
    magnitudes; pointing loss is additional to the aligned finite-detector loss.
    """

    def __init__(self, optics, receiver):
        detector = _section(receiver, 'detector_geometry')
        image = _section(optics, 'focal_plane')
        pointing = _section(optics, 'pointing')
        if detector.get('shape') != 'circular':
            raise ValueError('receiver.detector_geometry.shape must be circular')
        if image.get('image_model') != 'gaussian':
            raise ValueError('focal_plane.image_model must be gaussian or short_exposure_seeing')
        self.detector_radius_m = number(detector, 'active_diameter_m', OWNER, above=0)/2
        self.focal_length_m = number(image, 'effective_focal_length_m', OWNER, above=0)
        self.spot_radius_m = number(image, 'spot_radius_1e2_m', OWNER, above=0)
        self.radial_rms_rad = number(pointing, 'radial_rms_rad', OWNER, minimum=0)

        broadened_radius = np.hypot(self.spot_radius_m,
                                    np.sqrt(2)*self.focal_length_m*self.radial_rms_rad)
        aligned_log = _log_capture_fraction(self.detector_radius_m, self.spot_radius_m)
        mean_log = _log_capture_fraction(self.detector_radius_m, broadened_radius)
        if not np.isfinite(aligned_log) or not np.isfinite(mean_log):
            raise ValueError('Receive image capture is outside the numerical range')
        self.aligned_loss_db = float(-10/np.log(10)*aligned_log)
        self.pointing_loss_db = float(-10/np.log(10)*(mean_log-aligned_log))
        self.mean_fraction = float(np.exp(mean_log))

    requires_r0 = False

    def losses_db(self, r0_m=None):
        return self.aligned_loss_db, self.pointing_loss_db


class TurbulentCircularDetector:
    """Short-exposure image from the per-sample Fried parameter.

    The image size is derived from r0, so no fixed spot radius may be supplied.
    The aperture is treated as circular and unobscured for the image shape.
    """

    requires_r0 = True

    def __init__(self, optics, receiver, wavelength_m, aperture_diameter_m):
        detector = _section(receiver, 'detector_geometry')
        image = _section(optics, 'focal_plane')
        pointing = _section(optics, 'pointing')
        if detector.get('shape') != 'circular':
            raise ValueError('receiver.detector_geometry.shape must be circular')
        if 'spot_radius_1e2_m' in image:
            raise ValueError('focal_plane.spot_radius_1e2_m is derived from r0 with '
                             'short_exposure_seeing; remove it')
        self.capture = SeeingDetectorCapture(
            wavelength_m, aperture_diameter_m,
            number(detector, 'active_diameter_m', OWNER, above=0)/2,
            number(image, 'effective_focal_length_m', OWNER, above=0),
            number(pointing, 'radial_rms_rad', OWNER, minimum=0))

    def losses_db(self, r0_m):
        return self.capture.losses_db(r0_m)


def build_detector_collection(optics, receiver, wavelength_m=None, aperture_diameter_m=None):
    """Capture model of the configured focal-plane image; detector, image and RX pointing are required."""
    if _section(optics, 'focal_plane').get('image_model') == 'short_exposure_seeing':
        return TurbulentCircularDetector(optics, receiver, wavelength_m, aperture_diameter_m)
    return GaussianCircularDetector(optics, receiver)
