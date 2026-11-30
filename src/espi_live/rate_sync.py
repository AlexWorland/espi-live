"""Keep every synced camera at one frame rate that processing keeps up with.

Two FLIR cameras that look at one ESPI setup run at the same frame rate, so
one piezo triangle frequency on the NI DAQ's single clock gives both of them
the same phase step between successive frames. That rate must be one the
processing sustains: a camera's frame queue (camera.configure_buffers) only
absorbs a slow moment, not a steady shortfall.

RateMatch measures it: after the cameras settle at the highest rate they all
reach (ceiling), it samples each camera's processing capacity (the engine's
capacity_fps) for a few seconds and proposes matched_rate. Behind watches the
rate afterwards: a camera whose capacity stays below the rate, or whose
stream starts losing frames, is falling behind, and the front end lowers the
rate. Nothing here raises the rate on its own.

GUI-free and camera-free: the front end feeds it numbers from Engine.status()
and the cameras' limits.
"""

import math
import statistics

SETTLE_S = 1.5  # seconds at the ceiling before measuring starts
MEASURE_S = 5.0  # seconds of capacity samples
MARGIN = 0.9  # the matched rate leaves this much of the capacity in use
MIN_RATE = 1.0  # fps: never lower than this
BEHIND_RATIO = 0.98  # capacity below rate x this counts as not keeping up
BEHIND_S = 3.0  # ... for this long


def synced(kind, demo):
    """Tell whether a camera takes the shared frame rate.

    FLIR cameras and dummy-mode cameras do; analog capture adapters run at
    their own fixed rate and an iPhone paces its own frames.

    Args: kind is the camera's CameraInfo kind ("spinnaker", "capture",
        "iphone"), or None; demo is True for a dummy-mode camera.
    Returns: True when the camera follows the shared rate.
    """
    return bool(demo) or kind == "spinnaker"


def ceiling(limits):
    """Find the highest frame rate every synced camera reaches.

    Args: limits is a list of camera limit dicts ({node name: (low, high)}),
        one per synced camera; a dict without AcquisitionFrameRate is skipped.
    Returns: The lowest AcquisitionFrameRate maximum, or None when none is known.
    """
    highs = [entry["AcquisitionFrameRate"][1] for entry in limits
             if entry and "AcquisitionFrameRate" in entry]
    return min(highs) if highs else None


def round_down(rate):
    """Round a frame rate down to a tenth of a frame per second.

    Args: rate is in fps.
    Returns: The rounded rate.
    """
    return math.floor(rate * 10 + 1e-9) / 10


def matched_rate(top, capacities):
    """Choose the shared rate from the measured processing capacities.

    Args: top is the cameras' ceiling in fps (None: no ceiling known);
        capacities are the cameras' measured capacities in fps (at least one).
    Returns: The rate in fps: MARGIN of the slowest capacity, rounded down to
        0.1 fps, at most top and at least MIN_RATE.
    """
    rate = round_down(min(capacities) * MARGIN)
    if top is not None:
        rate = min(rate, top)
    return max(MIN_RATE, rate)


class RateMatch:
    """One measurement of the rate every synced camera's processing sustains.

    The front end sets every synced camera to the ceiling, creates a
    RateMatch and calls feed() from its status timer until done is True,
    then applies result().
    """

    def __init__(self, now, top, keys):
        """Start a match.

        Args: now is the monotonic time; top is the ceiling in fps (None when
            unknown); keys name the synced cameras (any hashable values).
        Returns: None.
        """
        self.started = now
        self.top = top
        self.keys = tuple(keys)
        self.samples = {key: [] for key in self.keys}
        self.phase = "settle"  # "settle", then "measure", then "done"
        self.measure_started = None
        self.capacity = None  # the slowest camera's median capacity, when done
        self._result = None

    @property
    def done(self):
        """Tell whether the measurement has finished.

        Args: None.
        Returns: True once result() is final.
        """
        return self.phase == "done"

    def feed(self, now, capacities):
        """Take the cameras' current capacities.

        Args: now is the monotonic time; capacities maps a key to the
            camera's capacity_fps (0 or None while it has none).
        Returns: None.
        """
        if self.phase == "settle":
            if now - self.started < SETTLE_S:
                return
            self.phase, self.measure_started = "measure", now
        if self.phase != "measure":
            return
        for key in self.keys:
            value = capacities.get(key)
            if value and value > 0:
                self.samples[key].append(float(value))
        if now - self.measure_started < MEASURE_S:
            return
        self.phase = "done"
        medians = [statistics.median(values) for values in self.samples.values() if values]
        if medians:
            self.capacity = min(medians)
            self._result = matched_rate(self.top, medians)

    def remaining(self, now):
        """Seconds until the measurement ends.

        Args: now is the monotonic time.
        Returns: Seconds, 0 when done.
        """
        if self.done:
            return 0.0
        return max(0.0, self.started + SETTLE_S + MEASURE_S - now)

    def result(self):
        """The rate the measurement chose.

        Args: None.
        Returns: fps, or None before it is done or when no camera processed
            a frame.
        """
        return self._result

    def describe(self, now):
        """Say what the match is doing, for the window and the control server.

        Args: now is the monotonic time.
        Returns: One sentence.
        """
        if not self.done:
            return f"Matching the frame rate: measuring processing, {self.remaining(now):.0f} s left"
        if self._result is None:
            return "Frame-rate match failed: no camera processed a frame"
        top = f", camera max {self.top:.1f}" if self.top is not None else ""
        return (f"Matched {self._result:.1f} fps (processing {self.capacity:.1f} fps"
                f"{top})")


class Behind:
    """Notice a synced camera whose processing no longer keeps up with the rate."""

    def __init__(self):
        """Start with nothing seen.

        Args: None.
        Returns: None.
        """
        self.reset()

    def reset(self):
        """Forget what was seen (after the rate changed or the queue was flushed).

        Args: None.
        Returns: None.
        """
        self.below_since = {}  # key -> when its capacity first fell below the rate
        self.dropped = {}  # key -> the dropped count last seen

    def update(self, now, key, capacity, rate, dropped):
        """Check one camera.

        Args: now is the monotonic time; key names the camera; capacity is
            its capacity_fps (0 or None while unknown); rate is the shared
            rate in fps; dropped is its stream's dropped count.
        Returns: True when it is falling behind: its capacity has stayed below
            rate x BEHIND_RATIO for BEHIND_S, or its dropped count rose.
        """
        last = self.dropped.get(key)
        self.dropped[key] = dropped
        if last is not None and dropped > last:
            return True
        if not capacity or capacity >= rate * BEHIND_RATIO:
            self.below_since.pop(key, None)
            return False
        since = self.below_since.setdefault(key, now)
        return now - since >= BEHIND_S
