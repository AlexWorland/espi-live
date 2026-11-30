"""Camera-free checks for region (polygon) drawing: the image views, the
main window's Draw region controls (one camera and split view) and the
engine measuring only inside a region.

Run from the project root:
    PYTHONPATH=src:tests QT_QPA_PLATFORM=offscreen python -m unittest test_qt_regions

Engines use their demo source (with frames replaced by flat test frames), the
window gets the faked settings, dialogs and updater of test_qt_app's
WindowTestCase, and outputs go to a temporary folder.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import unittest
from unittest import mock

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage

from espi_live import paths, qt_app
from espi_live.camera import CameraInfo
from espi_live.channels import Channel
from espi_live.engine import Engine
from list_log import ListLog
from test_qt_app import WindowTestCase, click_event, make_packet, wait_for

BLACK = np.zeros((256, 3), np.uint8)
OUTLINE = (255, 230, 0)  # the region outline's color in paint_polygon
TRIANGLE = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5))


def click_image(view, fx, fy, button=Qt.LeftButton):
    """Press and release the mouse on a point of the displayed image.

    Args: view is the image view (showing a frame); fx and fy place the
        point as fractions of the drawn image's width and height; button is
        the Qt button.
    Returns: None.
    """
    x, y, width, height, _ = view.display_rect()
    event = click_event(x + fx * width, y + fy * height, button)
    view.mousePressEvent(event)
    view.mouseReleaseEvent(event)


def outline_pixels(view):
    """Render a view offscreen and count the pixels in the outline color.

    Args: view is the image view.
    Returns: The number of pixels painted exactly in OUTLINE.
    """
    image = view.grab().toImage().convertToFormat(QImage.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    data = np.frombuffer(image.constBits(), np.uint8, stride * height)
    rgb = data.reshape(height, stride)[:, :3 * width].reshape(height, width, 3)
    return int(np.all(rgb == OUTLINE, axis=2).sum())


def corners_near(test, points, expected):
    """Check normalized corners against expected fractions.

    Args: test is the TestCase; points and expected are sequences of (x, y).
    Returns: None; fails the test when a coordinate differs by 0.002 or more.
    """
    test.assertEqual(len(points), len(expected))
    for (x, y), (ex, ey) in zip(points, expected):
        test.assertAlmostEqual(x, ex, delta=0.002)
        test.assertAlmostEqual(y, ey, delta=0.002)


class RegionDrawingViewTests(unittest.TestCase):
    """Drawing a region on the CPU image view: corners, finishing, outline."""

    def setUp(self):
        """Create a 400x300 CPU view showing a 2000x1500 image (scale 0.2).

        Args: None.
        Returns: None.
        """
        self.view = qt_app.CpuImageView()
        self.view.resize(400, 300)
        self.view.show_packet(make_packet(width=2000, height=1500), BLACK, None)
        self.corners = []
        self.view.cornerAdded.connect(lambda: self.corners.append(True))
        self.finished = []
        self.view.polygonChanged.connect(self.finished.append)
        self.clicks = []
        self.view.imageClicked.connect(lambda x, y: self.clicks.append((x, y)))
        self.addCleanup(self.view.deleteLater)

    def test_clicks_while_drawing_add_normalized_corners(self):
        """Each left click adds the image point as a 0..1 corner, not a pixel click.

        A click on the last pixel maps to exactly 1.0.

        Args: None.
        Returns: None.
        """
        self.view.start_polygon()
        self.assertEqual(self.view.polygon_draft, [])
        self.view.mousePressEvent(click_event(100, 60))  # image pixel (500, 300)
        self.view.mouseReleaseEvent(click_event(100, 60))
        self.view.mousePressEvent(click_event(399.9, 299.9))  # the last pixel
        corners_near(self, self.view.polygon_draft,
                     [(500 / 1999, 300 / 1499), (1.0, 1.0)])
        self.assertEqual(self.view.polygon_draft[1], (1.0, 1.0))
        self.assertEqual(len(self.corners), 2)
        self.assertEqual(self.clicks, [])
        self.assertIsNone(self.view.press_point)

    def test_clicks_off_the_image_or_other_buttons_add_no_corner(self):
        """Outside the drawn image, a right click, or no image: no corner.

        Args: None.
        Returns: None.
        """
        self.view.start_polygon()
        self.view.mousePressEvent(click_event(100, 60, Qt.RightButton))
        self.view.resize(800, 300)  # the image is drawn from x = 200 to 600
        self.view.mousePressEvent(click_event(5, 100))
        self.view.mousePressEvent(click_event(700, 100))
        empty = qt_app.CpuImageView()
        self.addCleanup(empty.deleteLater)
        empty.cornerAdded.connect(lambda: self.corners.append(True))
        empty.start_polygon()
        empty.mousePressEvent(click_event(10, 10))  # no image shown yet
        self.assertEqual((self.view.polygon_draft, empty.polygon_draft), ([], []))
        self.assertEqual(self.corners, [])

    def test_start_keeps_the_committed_region_until_finished(self):
        """A new draft leaves the saved region in place; finishing replaces it.

        Args: None.
        Returns: None.
        """
        self.view.set_polygon(TRIANGLE)
        self.view.start_polygon()
        self.assertEqual(self.view.polygon, TRIANGLE)
        for fx, fy in ((0.25, 0.25), (0.75, 0.25), (0.5, 0.75)):
            click_image(self.view, fx, fy)
        self.assertTrue(self.view.finish_polygon())
        corners_near(self, self.view.polygon, [(0.25, 0.25), (0.75, 0.25), (0.5, 0.75)])
        self.assertIsInstance(self.view.polygon, tuple)
        self.assertIsNone(self.view.polygon_draft)
        self.assertEqual(self.finished, [self.view.polygon])

    def test_finish_refuses_too_few_or_collinear_corners(self):
        """Without a draft, with two corners or three on a line, nothing commits.

        The draft is kept so more corners can be added.

        Args: None.
        Returns: None.
        """
        self.assertFalse(self.view.finish_polygon())  # not drawing
        self.view.start_polygon()
        click_image(self.view, 0.1, 0.5)
        click_image(self.view, 0.5, 0.5)
        self.assertFalse(self.view.finish_polygon())
        click_image(self.view, 0.9, 0.5)  # on the same row: no area
        self.assertFalse(self.view.finish_polygon())
        self.assertEqual(len(self.view.polygon_draft), 3)
        self.assertEqual(self.view.polygon, ())
        self.assertEqual(self.finished, [])

    def test_a_committed_region_is_drawn_closed_at_its_image_position(self):
        """The saved region is a closed outline with a dot on each corner.

        Args: None.
        Returns: None.
        """
        self.view.set_polygon(TRIANGLE)
        painter = mock.MagicMock()
        self.view.paint_polygon(painter)
        painter.drawPolyline.assert_not_called()
        vertices = painter.drawPolygon.call_args[0][0]
        corners_near(self, [(p.x(), p.y()) for p in vertices],
                     [(0.0, 0.0), (1999 * 0.1, 0.0), (1999 * 0.1, 1499 * 0.1)])
        self.assertEqual(painter.drawEllipse.call_count, 3)

    def test_a_draft_is_drawn_open_even_with_three_corners(self):
        """Corners being drawn show as an open line until the region is applied.

        Args: None.
        Returns: None.
        """
        self.view.set_polygon(TRIANGLE)
        self.view.start_polygon()
        for fx, fy in ((0.25, 0.25), (0.75, 0.25), (0.5, 0.75)):
            click_image(self.view, fx, fy)
        painter = mock.MagicMock()
        self.view.paint_polygon(painter)
        painter.drawPolygon.assert_not_called()
        self.assertEqual(len(painter.drawPolyline.call_args[0][0]), 3)
        self.assertEqual(painter.drawEllipse.call_count, 3)

    def test_nothing_is_drawn_without_corners_or_an_image(self):
        """No region, an empty draft, or no image paints no outline.

        Args: None.
        Returns: None.
        """
        painter = mock.MagicMock()
        self.view.paint_polygon(painter)  # no region
        self.view.start_polygon()
        self.view.paint_polygon(painter)  # an empty draft
        empty = qt_app.CpuImageView()
        self.addCleanup(empty.deleteLater)
        empty.set_polygon(TRIANGLE)
        empty.paint_polygon(painter)  # no image
        self.assertEqual(painter.method_calls, [])

    def test_the_outline_appears_on_screen_only_with_a_region(self):
        """A rendered view shows the yellow outline once a region is set.

        Args: None.
        Returns: None.
        """
        self.assertEqual(outline_pixels(self.view), 0)
        self.view.set_polygon(((0.25, 0.25), (0.75, 0.25), (0.5, 0.75)))
        self.assertGreater(outline_pixels(self.view), 300)
        self.view.set_polygon(())
        self.assertEqual(outline_pixels(self.view), 0)


class RegionWindowTests(WindowTestCase):
    """The Draw region, Apply and Clear controls, on one camera and in split view."""

    def setUp(self):
        """Build the window and show a 2000x1500 frame in both panes.

        Args: None.
        Returns: None.
        """
        super().setUp()
        for view in (self.window.view, self.window.second_view):
            view.resize(400, 300)
            view.show_packet(make_packet(width=2000, height=1500), BLACK, None)

    def add_second_camera(self, serial="DEMO2"):
        """Give the window a second camera and show it in split view.

        Args: serial is the synthetic camera's serial.
        Returns: The new Channel (with a demo engine).
        """
        engine = Engine(self.log)
        engine.use_demo(serial)
        channel = Channel(self.log, CameraInfo(serial, "Synthetic camera"),
                          demo=True, engine=engine)
        self.window.channels.append(channel)
        self.window._rebuild_cameras()
        self.addCleanup(self.cleanup_second, channel)
        self.window.set_display_mode("split")
        self.assertIs(self.window._split_second(), channel)
        return channel

    def cleanup_second(self, channel):
        """Close the window first, then stop a second camera's engine.

        Args: channel is the second Channel.
        Returns: None.
        """
        if not self.window.closing:
            self.window.close()
            self.window.deleteLater()
        channel.stop()
        channel.wait(5.0)

    def draw(self, view, corners):
        """Click corners on a pane while Draw region is on.

        Args: view is the pane; corners are (x, y) fractions of the image.
        Returns: None.
        """
        for fx, fy in corners:
            click_image(view, fx, fy)

    def test_draw_region_starts_a_draft_and_cancelling_keeps_the_saved_region(self):
        """Draw region enables Apply and counts corners; unchecking cancels.

        Args: None.
        Returns: None.
        """
        window = self.window
        self.assertFalse(window.region_apply.isEnabled())
        window.region_draw.setChecked(True)
        self.assertTrue(window.region_apply.isEnabled())
        self.assertEqual(window.view.polygon_draft, [])
        self.assertEqual(window.region_note.text(),
                         "Click at least 3 corners on the image, then Apply")
        self.draw(window.view, [(0.5, 0.5)])
        self.assertEqual(window.region_note.text(),
                         f"Region for {window.current.label}: 1 corner(s), Apply at 3+")
        window.region_draw.setChecked(False)
        self.assertFalse(window.region_apply.isEnabled())
        self.assertIsNone(window.view.polygon_draft)
        self.assertEqual(window.view.polygon, ())
        self.assertEqual(window.region_note.text(), "Full frame (Previous/Reference)")
        self.assertEqual(self.engine.settings().polygon, ())

    def test_apply_with_too_few_corners_explains_and_keeps_drawing(self):
        """Apply with two corners asks for more and changes no setting.

        Args: None.
        Returns: None.
        """
        window = self.window
        window.region_draw.setChecked(True)
        self.draw(window.view, [(0.25, 0.25), (0.75, 0.25)])
        window.region_apply.click()
        self.assertEqual(window.region_note.text(),
                         "Select at least 3 non-collinear corners")
        self.assertTrue(window.region_draw.isChecked())
        self.assertEqual(len(window.view.polygon_draft), 2)
        self.assertEqual(self.engine.settings().polygon, ())

    def test_apply_saves_the_region_to_the_displayed_camera(self):
        """Three corners and Apply set the engine's region and end drawing.

        Args: None.
        Returns: None.
        """
        window = self.window
        window.region_draw.setChecked(True)
        self.draw(window.view, [(0.25, 0.25), (0.75, 0.25), (0.5, 0.75)])
        window.region_apply.click()
        polygon = self.engine.settings().polygon
        corners_near(self, polygon, [(0.25, 0.25), (0.75, 0.25), (0.5, 0.75)])
        self.assertEqual(window.view.polygon, polygon)
        self.assertIsNone(window.view.polygon_draft)
        self.assertFalse(window.region_draw.isChecked())
        self.assertFalse(window.region_apply.isEnabled())
        self.assertTrue(window.region_clear.isEnabled())
        self.assertEqual(window.region_note.text(), "Region active for Previous/Reference")

    def test_clear_cancels_drawing_and_returns_to_the_whole_frame(self):
        """Clear removes the saved region, even in the middle of a new draft.

        Args: None.
        Returns: None.
        """
        window = self.window
        self.engine.update_settings(polygon=TRIANGLE)
        window._show_polygon(TRIANGLE)
        self.assertTrue(window.region_clear.isEnabled())
        window.region_draw.setChecked(True)
        self.draw(window.view, [(0.5, 0.5)])
        window.region_clear.click()
        self.assertEqual(self.engine.settings().polygon, ())
        self.assertEqual(window.view.polygon, ())
        self.assertIsNone(window.view.polygon_draft)
        self.assertFalse(window.region_draw.isChecked())
        self.assertFalse(window.region_clear.isEnabled())
        self.assertEqual(window.region_note.text(), "Full frame (Previous/Reference)")

    def test_split_view_takes_corners_on_one_pane_at_a_time(self):
        """Both panes take corners; a click on one restarts the other's draft.

        Args: None.
        Returns: None.
        """
        second = self.add_second_camera()
        window = self.window
        window.region_draw.setChecked(True)
        self.assertEqual((window.view.polygon_draft, window.second_view.polygon_draft),
                         ([], []))
        self.assertEqual(window.region_note.text(),
                         "Click at least 3 corners on either camera's image, then Apply")
        self.draw(window.second_view, [(0.25, 0.25), (0.75, 0.25)])
        self.assertEqual(window.region_note.text(),
                         f"Region for {second.label}: 2 corner(s), Apply at 3+")
        self.draw(window.view, [(0.5, 0.5)])
        self.assertEqual(window.second_view.polygon_draft, [])
        self.assertEqual(len(window.view.polygon_draft), 1)
        self.assertEqual(window.region_note.text(),
                         f"Region for {window.current.label}: 1 corner(s), Apply at 3+")

    def test_a_region_drawn_on_the_second_pane_goes_to_that_camera(self):
        """Apply on the right-hand pane sets the second camera's region only.

        Args: None.
        Returns: None.
        """
        second = self.add_second_camera()
        window = self.window
        window.region_draw.setChecked(True)
        self.draw(window.second_view, [(0.25, 0.25), (0.75, 0.25), (0.5, 0.75)])
        window.region_apply.click()
        polygon = second.engine.settings().polygon
        corners_near(self, polygon, [(0.25, 0.25), (0.75, 0.25), (0.5, 0.75)])
        self.assertEqual(self.engine.settings().polygon, ())
        self.assertTrue(self.log.has(f"Region set for {second.label}."))
        self.assertFalse(window.region_draw.isChecked())
        self.assertEqual(window.second_view.polygon, polygon)
        self.assertIsNone(window.second_view.polygon_draft)
        self.assertEqual(window.view.polygon, ())

    def test_a_region_from_the_second_pane_without_split_view_is_ignored(self):
        """With no camera in a split pane, a finished second-pane region sets nothing.

        Args: None.
        Returns: None.
        """
        window = self.window
        window.region_draw.setChecked(True)
        window.second_view.polygonChanged.emit(TRIANGLE)
        self.assertEqual(self.engine.settings().polygon, ())
        self.assertFalse(self.log.has("Region set for"))
        self.assertFalse(window.region_draw.isChecked())

    def test_the_second_view_buttons_change_only_the_second_camera(self):
        """A button in the second set switches the second camera's view.

        Args: None.
        Returns: None.
        """
        second = self.add_second_camera()
        buttons = {button.text(): button
                   for button in self.window.second_mode_group.buttons()}
        self.assertEqual(set(buttons), set(qt_app.SECOND_VIEW_MODES))
        buttons["Previous"].click()
        self.assertEqual(second.engine.settings().mode, "Previous")
        self.assertEqual(self.engine.settings().mode, "Raw")

    def test_without_a_second_camera_its_controls_do_nothing(self):
        """The second view buttons and pane do nothing with one camera.

        Args: None.
        Returns: None.
        """
        window = self.window
        self.assertIsNone(window.second_channel)
        window._second_mode_clicked(window.second_mode_group.buttons()[1])
        self.assertEqual(self.engine.settings().mode, "Raw")
        with mock.patch.object(window.second_view, "show_packet") as show:
            window._draw_second()
        show.assert_not_called()
        self.assertIsNone(window.second_packet)


class RegionEngineTests(unittest.TestCase):
    """The worker measuring inside a region, on flat demo frames."""

    def setUp(self):
        """Start a Fixed gain (x1) Reference view engine on flat frames.

        The reference is the first frame (automatic, one frame); outputs go
        to a temporary folder.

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
        self.frame = ((120, 160), 10)  # the next demo frame's (shape, grey level)
        self.engine.demo_source.next_frame = self.next_frame
        self.engine.update_settings(fps=120, mode="Reference", auto_reference=True,
                                    ref_frames=1, average=1, smoothing=0,
                                    scale_range=False, difference_gain=1.0)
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
        """Return a flat frame of the size and level in self.frame.

        Args: exposure_us, gain_db and fps are the demo source arguments.
        Returns: A Mono8 frame.
        """
        shape, value = self.frame
        return np.full(shape, value, np.uint8)

    def packet_shows(self, shape, pixels):
        """Wait for a Reference packet of this size with these pixel values.

        Args: shape is the (height, width); pixels maps (row, column) below
            the dummy-mode banner to the expected value.
        Returns: True when such a packet arrived within the timeout.
        """
        def ready():
            """True once the newest packet matches.

            Args: None.
            Returns: True or False.
            """
            packet = self.engine.latest_packet()
            return (packet is not None and packet.mode == "Reference" and
                    packet.image.shape == shape and
                    all(int(packet.image[point]) == value
                        for point, value in pixels.items()))
        return wait_for(ready)

    def automatic_captures(self):
        """Count the automatic reference captures logged so far.

        Args: None.
        Returns: The number of "Captured reference frame (automatic)." lines.
        """
        return self.log.lines.count("Captured reference frame (automatic).")

    def test_a_region_limits_the_difference_to_its_inside(self):
        """Outside the region the difference is zero; Clear brings it back.

        The rectangle covers columns 40-119 and rows 60-107 of the 160x120
        frame; the reference is 10 and the live frames 40.

        Args: None.
        Returns: None.
        """
        self.assertTrue(wait_for(lambda: self.automatic_captures() == 1))
        self.frame = ((120, 160), 40)
        inside, left, below = (80, 80), (80, 10), (115, 80)
        self.assertTrue(self.packet_shows((120, 160), {inside: 30, left: 30, below: 30}))
        self.engine.update_settings(
            polygon=((0.25, 0.5), (0.75, 0.5), (0.75, 0.9), (0.25, 0.9)))
        self.assertTrue(self.packet_shows((120, 160), {inside: 30, left: 0, below: 0}))
        self.engine.update_settings(polygon=())
        self.assertTrue(self.packet_shows((120, 160), {inside: 30, left: 30, below: 30}))
        self.assertEqual(self.automatic_captures(), 1)  # the reference was kept

    def test_a_new_frame_size_drops_the_reference(self):
        """A reference of another size is discarded, so a new one is captured.

        Args: None.
        Returns: None.
        """
        self.assertTrue(wait_for(lambda: self.automatic_captures() == 1))
        self.frame = ((120, 160), 40)
        self.assertTrue(self.packet_shows((120, 160), {(80, 80): 30}))
        self.frame = ((100, 140), 40)  # the new reference is this frame
        self.assertTrue(wait_for(lambda: self.automatic_captures() == 2))
        self.frame = ((100, 140), 55)
        self.assertTrue(self.packet_shows((100, 140), {(80, 70): 15}))


if __name__ == "__main__":
    unittest.main()
