"""Camera-free checks for the software auto exposure (auto_exposure.py).

Run from the project root:  PYTHONPATH=src python -m unittest discover -s tests
"""

import unittest
from unittest import mock

import numpy as np

from espi_live import auto_exposure
from espi_live.auto_exposure import (AutoExposure, AutoExposureStep, exposure_cap,
                                     meter)

TARGET = auto_exposure.TARGET_FRACTION * auto_exposure.FULL_SCALE


def speckle_scene(shape=(120, 160), mean=40.0, seed=3):
    """Make a fully developed speckle intensity field at 8000 µs and 0 dB.

    Args: shape is (height, width); mean is the mean grey level at the
        reference settings; seed fixes the random field.
    Returns: A float64 array of negative-exponential intensities.
    """
    return np.random.default_rng(seed).exponential(mean, shape)


def expose(scene, exposure_us, gain_db):
    """Render what a linear 8-bit sensor records for a scene.

    Args: scene is the intensity at 8000 µs and 0 dB; exposure_us and
        gain_db are the camera settings.
    Returns: A uint8 frame, saturated at 255.
    """
    scale = exposure_us / 8000.0 * 10.0 ** (gain_db / 20.0)
    return np.clip(scene * scale, 0, 255).astype(np.uint8)


def run(ae, scene, exposure_us=8000.0, gain_db=0.0, frames=400):
    """Drive a run to its end with a camera that applies settings at once.

    Args: ae is the AutoExposure; scene the speckle field; exposure_us and
        gain_db the starting settings; frames the most frames to feed.
    Returns: The list of AutoExposureStep decisions; the last has done=True.
    """
    steps = []
    now = ae.started
    for _ in range(frames):
        now += 0.05
        step = ae.feed(expose(scene, exposure_us, gain_db), exposure_us, gain_db,
                       False, now)
        if step is None:
            continue
        steps.append(step)
        exposure_us, gain_db = step.exposure_us, step.gain_db
        if step.done:
            return steps
    raise AssertionError("auto exposure never finished")


class MeterTests(unittest.TestCase):
    """The bright-pixel measurement."""

    def test_percentile_and_clipped_fraction(self):
        """A ramp's 99th percentile and its saturated share are read from the histogram.

        Args: None.
        Returns: None.
        """
        frame = np.tile(np.arange(256, dtype=np.uint8), (4, 1))
        level, clipped = meter(frame)
        self.assertEqual(level, 253.0)
        self.assertAlmostEqual(clipped, 1 / 256)

    def test_deep_frames_use_the_same_scale(self):
        """A float frame is clipped and rounded onto the 8-bit histogram.

        Args: None.
        Returns: None.
        """
        frame = np.full((10, 10), 300.0, np.float32)
        frame[0, 0] = -5.0
        level, clipped = meter(frame)
        self.assertEqual(level, 255.0)
        self.assertAlmostEqual(clipped, 0.99)

    def test_mask_selects_pixels_and_an_empty_mask_meters_everything(self):
        """Only masked pixels count; a mask with none selected is ignored.

        Args: None.
        Returns: None.
        """
        frame = np.zeros((10, 10), np.uint8)
        frame[:, 5:] = 200
        mask = np.zeros((10, 10), bool)
        mask[:, :5] = True
        self.assertEqual(meter(frame, mask)[0], 0.0)
        self.assertEqual(meter(frame, np.zeros((10, 10), bool))[0], 200.0)

    def test_large_frames_are_subsampled(self):
        """A frame above METER_PIXELS is read on a coarser grid, same answer.

        Args: None.
        Returns: None.
        """
        frame = np.full((1000, 1000), 120, np.uint8)
        with mock.patch("numpy.bincount", wraps=np.bincount) as counted:
            self.assertEqual(meter(frame), (120.0, 0.0))
        self.assertLess(counted.call_args.args[0].size, frame.size)


class ExposureCapTests(unittest.TestCase):
    """The longest exposure a run may choose."""

    def test_frame_period_caps_the_device_maximum(self):
        """At 100 fps the cap is 95 % of 10 ms; without a rate it is the device's.

        Args: None.
        Returns: None.
        """
        self.assertAlmostEqual(exposure_cap((10.0, 50000.0), 100.0), 9500.0)
        self.assertEqual(exposure_cap((10.0, 50000.0), 0.0), 50000.0)
        self.assertEqual(exposure_cap((20000.0, 50000.0), 100.0), 20000.0)


class AutoExposureTests(unittest.TestCase):
    """Whole runs against a simulated linear sensor."""

    def assert_on_target(self, step):
        """Check a finished step ended on target.

        Args: step is the last AutoExposureStep.
        Returns: None.
        """
        self.assertTrue(step.done)
        self.assertTrue(step.ok, step.message)
        self.assertLessEqual(abs(step.level - TARGET), auto_exposure.TOLERANCE * TARGET)
        self.assertLessEqual(step.clipped, auto_exposure.MAX_CLIPPED)
        self.assertIn("Auto exposure done", step.message)

    def test_dim_scene_lengthens_exposure_without_gain(self):
        """A dim field is brightened with exposure alone, in at most 4x steps.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                    speckle_scene(mean=20.0), exposure_us=1000.0)
        self.assert_on_target(steps[-1])
        self.assertEqual(steps[-1].gain_db, 0.0)
        self.assertEqual(steps[0].exposure_us, 4000.0)  # one step is at most 4x
        self.assertFalse(steps[0].done)
        self.assertIn("brightest 1 % from", steps[0].message)

    def test_clipped_scene_is_halved_until_it_can_be_metered(self):
        """A saturated field halves the brightness, then settles on target.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                    speckle_scene(mean=200.0))
        self.assertEqual(steps[0].exposure_us, 4000.0)
        self.assert_on_target(steps[-1])

    def test_on_target_finishes_at_once_without_a_change(self):
        """Already on target: one done step with the settings unchanged.

        Args: None.
        Returns: None.
        """
        scene = speckle_scene(mean=40.0)
        level = meter(expose(scene, 8000.0, 0.0))[0]
        steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                    scene, exposure_us=8000.0 * TARGET / level)
        self.assertEqual(len(steps), 1)
        self.assert_on_target(steps[0])

    def test_gain_rises_only_above_the_frame_period(self):
        """At 100 fps exposure stops at 9500 µs and gain makes up the rest.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 100.0, 0.0),
                    speckle_scene(mean=3.0))
        self.assert_on_target(steps[-1])
        self.assertEqual(steps[-1].exposure_us, 9500.0)
        self.assertGreater(steps[-1].gain_db, 0.0)

    def test_gain_comes_down_before_exposure(self):
        """Too bright with gain on: gain drops while exposure stays at the cap.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 100.0, 0.0),
                    speckle_scene(mean=3.0), exposure_us=9500.0, gain_db=30.0)
        self.assertEqual(steps[0].exposure_us, 9500.0)
        self.assertLess(steps[0].gain_db, 30.0)
        self.assert_on_target(steps[-1])

    def test_zero_exposure_can_still_grow(self):
        """From an exposure of 0 µs the run still brightens the image.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((0.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                    speckle_scene(mean=40.0), exposure_us=0.0)
        self.assert_on_target(steps[-1])

    def test_too_dark_at_every_limit_stops(self):
        """A black frame ends at the longest exposure and the most gain.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                    np.zeros((40, 40)))
        self.assertFalse(steps[-1].ok)
        self.assertIn("too dark", steps[-1].message)
        self.assertIn("and the most gain", steps[-1].message)
        self.assertEqual((steps[-1].exposure_us, steps[-1].gain_db),
                         (31666.0, 30.0))

    def test_without_gain_control_gain_is_left_alone(self):
        """A camera without a gain range keeps its gain and says so on failure.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((10.0, 50000.0), None, 30.0, 0.0),
                    np.zeros((40, 40)), gain_db=2.0)
        self.assertEqual(steps[-1].gain_db, 2.0)
        self.assertIn("too dark", steps[-1].message)
        self.assertNotIn("gain", steps[-1].message.split("stopped:")[1].split(":")[0])

    def test_too_bright_at_the_shortest_exposure_stops(self):
        """Saturated at the minimum exposure: the run reports it.

        Args: None.
        Returns: None.
        """
        steps = run(AutoExposure((8000.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                    np.full((40, 40), 255.0))
        self.assertFalse(steps[-1].ok)
        self.assertIn("too bright at the shortest exposure", steps[-1].message)

    def test_waits_for_pending_writes_and_settling(self):
        """Nothing is decided while a change is unwritten, nor for the settle frames and time.

        Args: None.
        Returns: None.
        """
        ae = AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0)
        dark = np.full((20, 20), 10, np.uint8)
        self.assertIsNone(ae.feed(dark, 1000.0, 0.0, True, 0.01))
        first = ae.feed(dark, 1000.0, 0.0, False, 0.02)
        self.assertIsInstance(first, AutoExposureStep)
        for index in range(auto_exposure.SETTLE_FRAMES):
            self.assertIsNone(ae.feed(dark, first.exposure_us, 0.0, False, 0.03 + index / 100))
        self.assertIsNone(ae.feed(dark, first.exposure_us, 0.0, False, 0.1))  # too soon
        self.assertIsNotNone(ae.feed(dark, first.exposure_us, 0.0, False, 0.5))

    def test_gives_up_after_max_seconds(self):
        """A run that never sees its change applied ends after MAX_SECONDS.

        Args: None.
        Returns: None.
        """
        ae = AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0)
        frame = np.zeros((4, 4), np.uint8)
        step = ae.feed(frame, 8000.0, 0.0, True, auto_exposure.MAX_SECONDS + 1)
        self.assertTrue(step.done)
        self.assertFalse(step.ok)
        self.assertIsNone(step.level)
        self.assertIn("stopped after", step.message)
        self.assertNotIn("brightest", step.message)

    def test_gives_up_after_max_steps(self):
        """More changes than MAX_STEPS end the run unsettled.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(auto_exposure, "MAX_STEPS", 0):
            steps = run(AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0),
                        speckle_scene(mean=4.0))
        self.assertEqual(len(steps), 1)
        self.assertIn("not settled after 0 changes", steps[0].message)

    def test_region_is_metered_and_rebuilt_for_a_new_shape(self):
        """With a polygon only its pixels are metered; a new frame shape remakes the mask.

        Args: None.
        Returns: None.
        """
        polygon = ((0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.0, 1.0))
        ae = AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0, polygon)
        frame = np.full((20, 20), 255, np.uint8)
        frame[:, :10] = round(TARGET)  # the region (columns 0–8) is on target, the rest clipped
        step = ae.feed(frame, 8000.0, 0.0, False, 0.01)
        self.assertTrue(step.ok)
        self.assertEqual(ae.mask.shape, (20, 20))
        wide = np.full((20, 30), round(TARGET), np.uint8)
        self.assertTrue(ae.feed(wide, 8000.0, 0.0, False, 0.02).ok)
        self.assertEqual(ae.mask.shape, (20, 30))

    def test_short_polygon_meters_the_whole_frame(self):
        """Fewer than three vertices is no region.

        Args: None.
        Returns: None.
        """
        ae = AutoExposure((10.0, 50000.0), (0.0, 30.0), 30.0, 0.0, ((0.1, 0.1),))
        self.assertIsNone(ae._mask((10, 10)))


if __name__ == "__main__":
    unittest.main()
