"""Software auto exposure: set each camera's exposure, then gain, from its own frames.

A camera's built-in auto exposure (FLIR `ExposureAuto` = Once, Basler
`ExposureAuto`) drives the image *mean* to a target grey value. That suits
photographs, but it does not suit a speckle field. Fully developed speckle
intensity is negative-exponential (P(I > t) = exp(-t / mean)), so a mean at
half of full scale leaves exp(-2), about 13 %, of the pixels clipped at 255.
A clipped pixel's interference term is lost, and its ESPI difference reads as
zero. This controller meters a high percentile instead: the brightest 1 % of
pixels should sit near 80 % of full scale, which caps clipping at about 1 %
whatever the beam ratio is.

The loop works like a camera's own: measure, scale the brightness by
target / measured (the sensor is linear), clamp each step, wait for the new
setting to reach the frames, and repeat until the level falls in a tolerance
band. Exposure moves first, up to the frame period at the requested rate, so
auto exposure never lowers the frame rate. Gain is used only when exposure is
already at that cap, and it comes down first when the image is too bright
(gain adds noise, as with Basler's "minimize gain" profile). The frame rate is
never changed.

The same code runs for every camera kind whose exposure the viewer sets
(FLIR, the iPhone, the synthetic camera), because it uses only the frames and
the settings. It has no GUI or camera imports, so the engine's worker thread
owns it.
"""

import math
from dataclasses import dataclass

import numpy as np

from .processing import polygon_region

FULL_SCALE = 255.0            # grey levels; deep frames use the same 8-bit scale
METER_PERCENTILE = 99.0       # the level that "the brightest 1 % of pixels" starts at
TARGET_FRACTION = 0.80        # that level's goal, as a fraction of full scale (204)
TOLERANCE = 0.06              # within ±6 % of the goal counts as settled
CLIPPED_LEVEL = 254.5         # a pixel at or above this is saturated
MAX_CLIPPED = 0.01            # more clipped than this: the percentile is not trusted
CLIPPED_RATIO = 0.5           # so halve the brightness instead
MAX_STEP = 4.0                # one step changes the brightness at most 4x either way
FRAME_MARGIN = 0.95           # exposure stays within 95 % of the frame period
SETTLE_FRAMES = 3             # frames dropped after a change (camera pipeline)
SETTLE_S = 0.15               # and at least this long (the iPhone applies later)
MAX_STEPS = 15                # changes before giving up
MAX_SECONDS = 10.0            # time before giving up
METER_PIXELS = 250_000        # frames larger than this are subsampled for speed
EXPOSURE_STEP_US = 1.0        # the Exposure slider's step
GAIN_STEP_DB = 0.1            # the Gain slider's step


@dataclass(frozen=True)
class AutoExposureStep:
    """One auto-exposure decision, sent to the window as an "auto_exposure" event.

    exposure_us and gain_db are the settings now requested; level is the
    metered percentile in grey levels (None when nothing was metered) and
    clipped the fraction of saturated pixels; done is True on the last step,
    ok whether it ended on target; message describes the result.
    """

    exposure_us: float
    gain_db: float
    level: float | None
    clipped: float
    done: bool
    ok: bool
    message: str


def meter(frame, mask=None):
    """Measure a frame's bright-pixel level and clipped fraction.

    Args: frame is a 2-D uint8 or float32 (8-bit-scale) image; mask, when
        given, is a boolean or uint8 array of the same shape selecting the
        pixels to meter (an empty selection meters the whole frame).
    Returns: (level, clipped): the METER_PERCENTILE grey level (0–255) and
        the fraction of metered pixels at or above CLIPPED_LEVEL.
    """
    step = max(1, int(math.sqrt(frame.size / METER_PIXELS)))
    sample = frame[::step, ::step]
    if mask is not None:
        chosen = np.asarray(mask)[::step, ::step] != 0
        if chosen.any():
            sample = sample[chosen]
    if sample.dtype != np.uint8:
        sample = np.rint(np.clip(sample, 0.0, FULL_SCALE)).astype(np.uint8)
    counts = np.bincount(sample.ravel(), minlength=256)
    total = int(counts.sum())
    index = int(np.searchsorted(np.cumsum(counts), total * METER_PERCENTILE / 100.0))
    return float(min(index, 255)), float(counts[255]) / total


def exposure_cap(limits, fps):
    """The longest exposure auto exposure may choose.

    Args: limits is the ExposureTime (low, high) in µs; fps is the requested
        frame rate (0 or less: no frame-period cap).
    Returns: The cap in µs: the device maximum, or FRAME_MARGIN of the frame
        period when that is shorter, but never below the device minimum.
    """
    low, high = limits
    if fps > 0:
        high = min(high, FRAME_MARGIN * 1e6 / fps)
    return max(low, high)


class AutoExposure:
    """A one-shot auto-exposure run for one camera (worker thread only)."""

    def __init__(self, exposure_limits, gain_limits, fps, now, polygon=()):
        """Start a run.

        Args: exposure_limits is the camera's ExposureTime (low, high) in µs;
            gain_limits its Gain (low, high) in dB, or None when gain cannot
            be set; fps is the requested frame rate; now is time.monotonic();
            polygon is the camera's drawn region (normalized vertices), so
            only the sample is metered; empty meters the whole frame.
        Returns: None.
        """
        self.exposure_low = float(exposure_limits[0])
        # Whole slider steps, so the slider shows exactly what was chosen.
        self.exposure_high = max(self.exposure_low, math.floor(
            exposure_cap(exposure_limits, fps) / EXPOSURE_STEP_US) * EXPOSURE_STEP_US)
        self.gain_limits = None if gain_limits is None else (
            float(gain_limits[0]), float(gain_limits[1]))
        self.polygon = tuple(polygon)
        self.mask = None  # the polygon's full-frame mask, built for the frame shape
        self.started = now
        self.steps = 0
        self.wait_frames = 0
        self.wait_until = now

    def _mask(self, shape):
        """The metering mask for a frame shape.

        Args: shape is the frame's (height, width).
        Returns: A boolean array of that shape selecting the drawn region,
            or None when no region is drawn.
        """
        if len(self.polygon) < 3:
            return None
        if self.mask is None or self.mask.shape != shape:
            (left, top, right, bottom), crop = polygon_region(shape, self.polygon, 0, "")
            self.mask = np.zeros(shape, bool)
            self.mask[top:bottom, left:right] = crop != 0
        return self.mask

    def _choose(self, exposure_us, gain_db, ratio):
        """Spread a brightness change over exposure first, then gain.

        Args: exposure_us and gain_db are the settings in force; ratio is the
            wanted brightness change (new / old).
        Returns: (exposure_us, gain_db), rounded to the sliders' steps and
            kept inside the limits.
        """
        # From at least one slider step, so an exposure of 0 can still grow.
        brightness = max(exposure_us, EXPOSURE_STEP_US) * 10.0 ** (gain_db / 20.0) * ratio
        exposure = min(max(brightness, self.exposure_low), self.exposure_high)
        exposure = min(max(round(exposure / EXPOSURE_STEP_US) * EXPOSURE_STEP_US,
                           self.exposure_low), self.exposure_high)
        if self.gain_limits is None:
            return exposure, gain_db
        low, high = self.gain_limits
        gain = 20.0 * math.log10(brightness / max(exposure, EXPOSURE_STEP_US))
        gain = min(max(round(gain / GAIN_STEP_DB) * GAIN_STEP_DB, low), high)
        return exposure, round(gain, 1)

    def _finish(self, exposure_us, gain_db, level, clipped, ok, why):
        """Build the last step of the run.

        Args: exposure_us and gain_db are the final settings; level and
            clipped the last measurement; ok whether it is on target; why
            is the reason text.
        Returns: An AutoExposureStep with done=True.
        """
        reading = ("" if level is None else
                   f"; brightest 1 % of pixels from {level:.0f} of 255, "
                   f"{clipped:.1%} clipped")
        return AutoExposureStep(exposure_us, gain_db, level, clipped, True, ok,
                                f"Auto exposure {why}: {exposure_us:.0f} µs, "
                                f"gain {gain_db:.1f} dB{reading}")

    def feed(self, frame, exposure_us, gain_db, pending, now):
        """Meter one frame and decide the next settings.

        Args: frame is the raw camera frame (before any processing);
            exposure_us and gain_db are the settings now requested; pending
            is True while they have not yet been written to the camera;
            now is time.monotonic().
        Returns: None while waiting for a change to reach the frames,
            otherwise an AutoExposureStep (done=True ends the run).
        """
        if now - self.started > MAX_SECONDS:
            return self._finish(exposure_us, gain_db, None, 0.0, False,
                                f"stopped after {MAX_SECONDS:.0f} s")
        if pending:
            return None
        if self.wait_frames > 0:
            self.wait_frames -= 1
            return None
        if now < self.wait_until:
            return None
        level, clipped = meter(frame, self._mask(frame.shape))
        target = TARGET_FRACTION * FULL_SCALE
        if clipped <= MAX_CLIPPED and abs(level - target) <= TOLERANCE * target:
            return self._finish(exposure_us, gain_db, level, clipped, True, "done")
        ratio = CLIPPED_RATIO if clipped > MAX_CLIPPED else target / max(level, 1.0)
        ratio = min(max(ratio, 1.0 / MAX_STEP), MAX_STEP)
        exposure, gain = self._choose(exposure_us, gain_db, ratio)
        if (abs(exposure - exposure_us) < EXPOSURE_STEP_US / 2 and
                abs(gain - gain_db) < GAIN_STEP_DB / 2):
            why = ("stopped: too bright at the shortest exposure" if ratio < 1 else
                   "stopped: too dark at the longest exposure the frame rate "
                   "allows" + ("" if self.gain_limits is None else " and the most gain"))
            return self._finish(exposure_us, gain_db, level, clipped, False, why)
        self.steps += 1
        if self.steps > MAX_STEPS:
            return self._finish(exposure_us, gain_db, level, clipped, False,
                                f"stopped: not settled after {MAX_STEPS} changes")
        self.wait_frames = SETTLE_FRAMES
        self.wait_until = now + SETTLE_S
        return AutoExposureStep(exposure, gain, level, clipped, False, False,
                                f"Auto exposure: {exposure:.0f} µs, gain {gain:.1f} dB "
                                f"(brightest 1 % from {level:.0f} of 255)")
