"""The processing many engine checks were written for: the classic pipeline.

Checks of one mechanism (one-frame references, difference averaging, the
speckle filter widths, Auto stretch) were written for this pipeline:
difference images averaged (not camera frames), a one-frame reference that
F captures (no automatic one), the Gaussian filter when a width is set, and
Auto stretch. The default Settings differ: they average camera frames when
Average N is above 1, capture a reference by themselves, name the Oriented
filter and use Fixed gain. CLASSIC_PIPELINE pins the classic choices, so
those checks test exactly what they name whatever the defaults become;
test_noise_pipeline checks the defaults themselves.
"""

from espi_live.engine import Settings

CLASSIC_PIPELINE = {
    "average": 1,
    "average_frames_first": False,
    "ref_frames": 1,
    "smoothing": 0,
    "smoothing_method": "Gaussian",
    "auto_reference": False,
    "scale_range": True,
}


def classic_settings(**changes):
    """Build Settings for the classic pipeline (CLASSIC_PIPELINE).

    Args: changes are further Settings fields to set.
    Returns: A Settings.
    """
    return Settings(**{**CLASSIC_PIPELINE, **changes})
