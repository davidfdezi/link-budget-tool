"""Visibility-based extinction of the atmosphere.

Extinction follows I. I. Kim, B. McArthur and E. J. Korevaar, "Comparison of
laser beam propagation at 785 nm and 1550 nm in fog and haze for optical
wireless communications", Proc. SPIE 4214, 26-37 (2001), doi:10.1117/12.417512,
equations 6 and 9.
"""

import numpy as np

# Kim et al. (2001), eq. 6: extinction 3.91/V (km^-1) at visibility V, scaled by (lambda/550 nm)**-q.
VISIBILITY_CONTRAST = 3.91  # -ln(0.02): visibility is the range at 2 % contrast
VISIBILITY_WAVELENGTH_M = 550e-9
# Power attenuation per unit of optical depth: 10*log10(e) = 4.3429 dB.
DB_PER_OPTICAL_DEPTH = 10 / np.log(10)


def kim_extinction_db_per_km(visibility_km, wavelength_m):
    """Kim et al. (2001), equations 6/9, converted from km^-1 to dB/km.

    https://www.ece.mcmaster.ca/faculty/hranilovic/woc/resources/local/spie2000b.pdf
    Zero visibility denotes an opaque medium. The empirical jump at 50 km is
    retained; the lower transitions at 0.5, 1 and 6 km are continuous.
    """
    visibility = np.asarray(visibility_km, dtype=float)
    if not np.isfinite(visibility).all() or np.any(visibility < 0):
        raise ValueError('visibility must be finite and nonnegative (km)')
    if not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError('wavelength_m must be finite and positive')
    # Eq. 9: size-distribution exponent q by visibility regime (km).
    q = np.select(
        [visibility > 50, visibility > 6, visibility > 1, visibility > .5],
        [1.6, 1.3, .16 * visibility + .34, visibility - .5],
        default=0.,
    )
    coefficient = np.divide(
        VISIBILITY_CONTRAST, visibility, out=np.full_like(visibility, np.inf), where=visibility > 0,
    )
    return DB_PER_OPTICAL_DEPTH * coefficient * (wavelength_m / VISIBILITY_WAVELENGTH_M)**(-q)
