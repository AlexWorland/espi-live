"""Camera-free checks that a drawn region is used by every processing
pipeline: Raw difference, the Phase view, Auto stretch and the measured
levels, the comparison window's single difference, noise calibration and the
beam-brightness correction, while Raw view keeps the whole frame.

Run from the project root:
    PYTHONPATH=src:tests QT_QPA_PLATFORM=offscreen python -m unittest test_region_pipelines

Engines use their demo source with frames replaced by test patterns; pixels
are checked below the dummy-mode banner (the top 42 rows).
"""

import queue
import tempfile
import unittest
from unittest import mock

import numpy as np

from espi_live import engine as engine_module
from espi_live import paths
from espi_live.engine import (Engine, condition_difference, finish_difference,
                              range_text, region_text)
from espi_live.processing import (NoiseCalibration, crop_region, embed_region,
                                  even_out_brightness, keep_region, polygon_region)
from espi_live.engine import Settings
from list_log import ListLog
from test_qt_app import wait_for

SHAPE = (120, 160)
# Columns 40-119 and rows 60-107: no pixel of its box lies outside it.
RECTANGLE = ((0.25, 0.5), (0.75, 0.5), (0.75, 0.9), (0.25, 0.9))
# Its box spans columns 16-143 and rows 54-113; the lower right is outside.
TRIANGLE = ((0.1, 0.45), (0.9, 0.45), (0.1, 0.95))
INSIDE, LEFT, BELOW = (80, 80), (80, 10), (115, 80)
TRIANGLE_IN, TRIANGLE_OUT = (60, 30), (110, 130)  # both inside the triangle's box


def inside_mask(polygon):
    """Mark a polygon's pixels on a full test frame.

    Args: polygon contains normalized corners.
    Returns: A boolean SHAPE array, True inside.
    """
    bounds, mask = polygon_region(SHAPE, polygon, 0, "Gaussian")
    return embed_region(mask, bounds, SHAPE) > 0


class RegionHelperTests(unittest.TestCase):
    """crop_region, keep_region and the masked measurements in processing."""

    def test_crop_and_keep_without_a_region_return_the_frame(self):
        """No region: both give back the very same array.

        Args: None.
        Returns: None.
        """
        image = np.arange(12, dtype=np.uint8).reshape(3, 4)
        self.assertIs(crop_region(image, None), image)
        self.assertIs(keep_region(image, None, None), image)

    def test_keep_region_blacks_out_only_the_outside(self):
        """The triangle keeps its pixels and dtype; the rest of its box is zero.

        Args: None.
        Returns: None.
        """
        image = np.full(SHAPE, 7.5, np.float32)
        bounds, mask = polygon_region(SHAPE, TRIANGLE, 0, "Gaussian")
        self.assertEqual(crop_region(image, bounds).shape, mask.shape)
        kept = keep_region(image, bounds, mask)
        self.assertEqual(kept.dtype, np.float32)
        self.assertEqual(kept[TRIANGLE_IN], 7.5)
        self.assertEqual(kept[TRIANGLE_OUT], 0.0)
        self.assertEqual(kept[10, 10], 0.0)
        np.testing.assert_array_equal(kept > 0, inside_mask(TRIANGLE))

    def test_noise_calibration_measures_inside_the_mask_only(self):
        """Loud pixels outside the region do not raise the noise peak.

        Args: None.
        Returns: None.
        """
        image = np.full((10, 10), 100, np.uint8)
        image[:, :5] = 3
        mask = np.zeros((10, 10), np.uint8)
        mask[:, :5] = 255
        masked, whole = NoiseCalibration(0.0), NoiseCalibration(0.0)
        masked.add(image, mask)
        whole.add(image)
        self.assertEqual(masked.peaks, [3])
        self.assertEqual(whole.peaks, [100])

    def test_beam_brightness_target_comes_from_inside_the_mask(self):
        """With the dim half masked in, it keeps its level and the bright half drops.

        Args: None.
        Returns: None.
        """
        frame = np.full((64, 128), 50, np.uint8)
        frame[:, :64] = 200
        difference = np.full((64, 128), 40, np.uint8)
        mask = np.zeros((64, 128), np.uint8)
        mask[:, 96:] = 255  # well away from the bright half's blurred edge
        out = even_out_brightness(difference, frame, sigma=4, mask=mask)
        self.assertAlmostEqual(int(out[32, 120]), 40, delta=1)
        self.assertAlmostEqual(int(out[32, 4]), 10, delta=1)
        whole = even_out_brightness(difference, frame, sigma=4)
        self.assertGreater(int(whole[32, 120]), 60)  # the target was the mean of both
        dark = np.zeros((64, 128), np.uint8)
        self.assertFalse(even_out_brightness(difference, frame, sigma=4,
                                             mask=dark).any())

    def test_conditioning_and_local_normalization_use_the_mask(self):
        """The beam-brightness target and the measured levels come from inside.

        Args: None.
        Returns: None.
        """
        frame = np.full((64, 128), 50, np.uint8)
        frame[:, :64] = 200
        difference = np.full((64, 128), 40, np.uint8)
        difference[:, :8] = 90  # loud, but outside the mask
        mask = np.zeros((64, 128), np.uint8)
        mask[:, 96:] = 255
        s = Settings(even_brightness=True)
        out, labview_order = condition_difference(difference, frame, s, mask)
        np.testing.assert_array_equal(
            out, even_out_brightness(difference, frame, mask=mask))
        self.assertFalse(labview_order)
        _, levels = finish_difference(difference, Settings(normalize_window=15),
                                      mask=mask)
        self.assertEqual(levels, (40, 40, None, None))
        _, whole = finish_difference(difference, Settings(normalize_window=15))
        self.assertEqual(whole, (40, 90, None, None))

    def test_texts_name_the_region(self):
        """The levels say they were measured in the region; the log explains it.

        Args: None.
        Returns: None.
        """
        region = Settings(polygon=TRIANGLE, normalize_window=15)
        self.assertEqual(range_text((0, 6, 0, 255), region),
                         "Input (region): 0–6    Scaled: 0–255")
        self.assertEqual(range_text((0, 6, None, None), region),
                         "Input (region): 0–6    Local normalization 15 px")
        self.assertEqual(range_text((0, 6, 0, 255), Settings()),
                         "Input: 0–6    Scaled: 0–255")
        self.assertIn("3 corners", region_text(TRIANGLE))
        self.assertIn("Raw view still shows the whole frame", region_text(TRIANGLE))
        self.assertEqual(region_text(()),
                         "Region cleared: processing uses the whole frame.")


class RegionPipelineTests(unittest.TestCase):
    """The worker using a region in every view, on synthetic frames."""

    def setUp(self):
        """Prepare a demo engine whose frames come from self.frame.

        Args: None.
        Returns: None.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(paths, "OUTPUT_DIR", tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.log = ListLog()
        self.engine = Engine(self.log)
        self.engine.use_demo()
        self.frame = np.full(SHAPE, 10, np.uint8)
        self.frames = 0
        self.engine.demo_source.next_frame = self.next_frame
        # The Phase view's dummy interferograms come from these frames too.
        self.engine._interferometer = mock.MagicMock()
        self.engine._interferometer.frame.side_effect = (
            lambda phase, now: self.next_frame(0.0, 0.0, 0.0))

    def start(self, **settings):
        """Apply settings and start the worker (Fixed gain x1, no filters).

        Args: settings are Settings fields to set first.
        Returns: None.
        """
        self.engine.update_settings(**{
            "fps": 120, "auto_reference": True, "ref_frames": 1, "average": 1,
            "smoothing": 0, "scale_range": False, "difference_gain": 1.0, **settings})
        self.engine.start()
        self.addCleanup(self.stop_engine)

    def stop_engine(self):
        """Stop the engine and check that its thread ended.

        Args: None.
        Returns: None.
        """
        self.engine.stop()
        self.assertTrue(self.engine.wait(10))

    def next_frame(self, exposure_us, gain_db, fps):
        """Hand the worker a copy of the current test frame.

        Args: exposure_us, gain_db and fps are the demo source arguments.
        Returns: A Mono8 frame; a callable self.frame is called with the count.
        """
        self.frames += 1
        frame = self.frame(self.frames) if callable(self.frame) else self.frame
        return frame.copy()

    def shows(self, mode, pixels):
        """Wait for a packet of a view with these pixel values.

        Args: mode is the packet's mode; pixels maps (row, column) to a value.
        Returns: True when such a packet arrived within the timeout.
        """
        def ready():
            """True once the newest packet matches.

            Args: None.
            Returns: True or False.
            """
            packet = self.engine.latest_packet()
            return (packet is not None and packet.mode == mode and
                    all(int(packet.image[point]) == value
                        for point, value in pixels.items()))
        return wait_for(ready)

    def test_raw_view_keeps_the_whole_frame(self):
        """Raw view is the camera picture: the region does not black it out.

        Args: None.
        Returns: None.
        """
        self.frame = np.full(SHAPE, 40, np.uint8)
        self.start(mode="Raw", polygon=RECTANGLE)
        self.assertTrue(self.shows("Raw", {INSIDE: 40, LEFT: 40, BELOW: 40}))
        self.assertTrue(self.log.has("Region: 4 corners."))

    def test_raw_difference_is_black_outside_the_region(self):
        """|live - previous| shows only inside; clearing brings back the rest.

        Args: None.
        Returns: None.
        """
        self.frame = lambda count: np.full(SHAPE, 10 if count % 2 else 30, np.uint8)
        self.start(mode="Raw", raw_difference=True, polygon=RECTANGLE)
        self.assertTrue(self.shows("RawDiff", {INSIDE: 20, LEFT: 0, BELOW: 0}))
        self.engine.update_settings(polygon=())
        self.assertTrue(self.shows("RawDiff", {INSIDE: 20, LEFT: 20, BELOW: 20}))
        self.assertTrue(wait_for(lambda: self.log.has(
            "Region cleared: processing uses the whole frame.")))

    def test_phase_view_works_inside_the_region(self):
        """Without a piezo the Phase view shows the camera, inside the region only.

        Args: None.
        Returns: None.
        """
        self.frame = np.full(SHAPE, 40, np.uint8)
        self.start(mode="Phase", polygon=RECTANGLE)
        self.assertTrue(self.shows("Phase", {INSIDE: 40, LEFT: 0, BELOW: 0}))
        self.engine.update_settings(polygon=())
        self.assertTrue(self.shows("Phase", {INSIDE: 40, LEFT: 40, BELOW: 40}))

    def test_a_new_outline_restarts_the_phase_but_the_speckle_filter_does_not(self):
        """The phase reference is cleared when the outline changes, only then.

        Args: None.
        Returns: None.
        """
        self.frame = np.full(SHAPE, 40, np.uint8)
        self.start(mode="Phase")
        self.assertTrue(self.shows("Phase", {INSIDE: 40}))
        phase = self.engine._phase
        with mock.patch.object(phase, "clear_reference",
                               wraps=phase.clear_reference) as cleared:
            self.engine.update_settings(polygon=RECTANGLE)
            self.assertTrue(wait_for(lambda: cleared.call_count == 1))
            self.assertTrue(self.shows("Phase", {LEFT: 0}))
            self.engine.update_settings(smoothing=5)
            seen = self.frames
            self.assertTrue(wait_for(lambda: self.frames > seen + 5))
            self.assertEqual(cleared.call_count, 1)
            self.engine.update_settings(polygon=())
            self.assertTrue(wait_for(lambda: cleared.call_count == 2))

    def test_auto_stretch_measures_its_range_inside_the_region(self):
        """Loud pixels outside the triangle (in its box) do not set the stretch.

        Inside, the difference is 6 on even rows and 0 on odd ones; outside it
        is 100. Measured inside, 6 stretches to white.

        Args: None.
        Returns: None.
        """
        inside = inside_mask(TRIANGLE)
        live = np.where(inside, 10, 110).astype(np.uint8)
        live[0::2][inside[0::2]] = 16
        self.start(mode="Reference", scale_range=True, clip_percent=0.0,
                   min_range=0, steady_range_s=0.0, polygon=TRIANGLE)
        self.assertTrue(self.shows("Reference", {TRIANGLE_IN: 0}))  # reference = frame
        self.frame = live
        self.assertTrue(self.shows("Reference", {TRIANGLE_IN: 255, (61, 30): 0,
                                                 TRIANGLE_OUT: 0, LEFT: 0}))
        self.assertTrue(wait_for(lambda: self.engine.status().get("range") ==
                                 "Input (region): 0–6    Scaled: 0–255"))

    def test_the_comparison_difference_in_raw_view_uses_the_region(self):
        """Raw view's comparison panel is processed inside the region only.

        Args: None.
        Returns: None.
        """
        self.start(mode="Raw", polygon=RECTANGLE)
        self.assertTrue(self.shows("Raw", {INSIDE: 10}))
        self.engine.request("reference")
        self.assertTrue(wait_for(lambda: self.log.has("Captured reference")))
        self.frame = np.full(SHAPE, 40, np.uint8)
        self.engine.set_compare(True)

        def panel_ready():
            """True once the difference panel shows the live frame's change.

            Args: None.
            Returns: True or False.
            """
            compare = self.engine.latest_compare()
            difference = None if compare is None else compare.difference
            return (difference is not None and int(difference.image[INSIDE]) == 30
                    and int(difference.image[LEFT]) == 0
                    and int(difference.image[BELOW]) == 0)
        self.assertTrue(wait_for(panel_ready))

    def test_noise_calibration_samples_only_inside_the_region(self):
        """A still triangle with a loud outside gives a low sensitivity floor.

        Args: None.
        Returns: None.
        """
        inside = inside_mask(TRIANGLE)
        short = lambda now: NoiseCalibration(now, duration_s=0.3)  # noqa: E731
        patcher = mock.patch.object(engine_module, "NoiseCalibration", short)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.start(mode="Reference", polygon=TRIANGLE)
        self.assertTrue(self.shows("Reference", {TRIANGLE_IN: 0}))
        self.frame = np.where(inside, 14, 110).astype(np.uint8)
        self.assertTrue(self.shows("Reference", {TRIANGLE_IN: 4}))
        self.engine.request("calibrate_noise")
        floors = []

        def calibrated():
            """Collect events until the calibration result arrives.

            Args: None.
            Returns: True once a noise_calibrated event was seen.
            """
            try:
                while True:
                    kind, payload = self.engine.events.get_nowait()
                    if kind == "noise_calibrated":
                        floors.append(payload)
            except queue.Empty:
                return bool(floors)
        self.assertTrue(wait_for(calibrated))
        self.assertLess(floors[0], 20)  # 100 outside would give a floor over 100
        self.assertEqual(self.engine.settings().min_range, floors[0])


if __name__ == "__main__":
    unittest.main()
