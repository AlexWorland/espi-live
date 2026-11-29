"""The processing many engine checks were written for: no default noise pipeline.

The default Settings now start with processing off (Average N 1, a
one-frame reference, no speckle filter, Fixed gain), but still average
camera frames first, capture the reference automatically and name the
Oriented filter. Checks of one mechanism (one-frame references, difference
averaging, the speckle filter widths) pin those with CLASSIC_PIPELINE, so
they test exactly what they name; a check of Auto stretch passes
scale_range=True. test_noise_pipeline checks the defaults themselves.
"""

from espi_live.engine import Settings

CLASSIC_PIPELINE = {
    "average": 1,
    "average_frames_first": False,
    "ref_frames": 1,
    "smoothing": 0,
    "smoothing_method": "Gaussian",
    "auto_reference": False,
}


def classic_settings(**changes):
    """Build Settings without the default noise pipeline.

    Args: changes are further Settings fields to set.
    Returns: A Settings.
    """
    return Settings(**{**CLASSIC_PIPELINE, **changes})
