"""Camera-free checks for drawing a region: corners shown as dots joined by a
path, Undo point, Clear points and Use full frame, on one camera and in split
view, and the GPU view painting the outline.

Run from the project root:
    PYTHONPATH=src:tests QT_QPA_PLATFORM=offscreen python -m unittest test_region_drawing
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
from unittest import mock

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent

from espi_live import qt_app
from espi_live.camera import CameraInfo
from espi_live.channels import Channel
from espi_live.engine import Engine
from test_qt_app import WindowTestCase, click_event, make_packet

BLACK = np.zeros((256, 3), np.uint8)
YELLOW = (255, 230, 0)  # qt_app.REGION_COLOR
TRIANGLE = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5))


def click_image(view, fx, fy):
    """Press and release the left button on a point of the displayed image.

    Args: view is an image view showing a frame; fx and fy place the point as
        fractions of the drawn image's width and height.
    Returns: None.
    """
    x, y, width, height, _ = view.display_rect()
    event = click_event(x + fx * width, y + fy * height)
    view.mousePressEvent(event)
    view.mouseReleaseEvent(event)


def key(code, modifiers=Qt.NoModifier):
    """Build a real key press event.

    Args: code is a Qt.Key value; modifiers are the Qt keyboard modifiers.
    Returns: A QKeyEvent, accepted until a handler ignores it.
    """
    return QKeyEvent(QEvent.KeyPress, code, modifiers)


def yellow_pixels(view):
    """Render a view offscreen and count the pixels in the region color.

    Args: view is the image view.
    Returns: The number of pixels painted exactly in YELLOW.
    """
    image = view.grab().toImage().convertToFormat(QImage.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    data = np.frombuffer(image.constBits(), np.uint8, stride * height)
    rgb = data.reshape(height, stride)[:, :3 * width].reshape(height, width, 3)
    return int(np.all(rgb == YELLOW, axis=2).sum())


class CornerEditingTests(unittest.TestCase):
    """Undo, clear, the keyboard and the line to the cursor on a CPU view."""

    def setUp(self):
        """Create a 400x300 CPU view showing a 2000x1500 image (scale 0.2).

        Args: None.
        Returns: None.
        """
        self.view = qt_app.CpuImageView()
        self.view.resize(400, 300)
        self.view.show_packet(make_packet(width=2000, height=1500), BLACK, None)
        self.changes = []
        self.view.draftChanged.connect(lambda: self.changes.append(
            list(self.view.polygon_draft)))
        self.addCleanup(self.view.deleteLater)

    def draw(self, *corners):
        """Start drawing and click corners.

        Args: corners are (x, y) fractions of the image.
        Returns: None.
        """
        self.view.start_polygon()
        for fx, fy in corners:
            click_image(self.view, fx, fy)

    def test_undo_removes_the_last_corner_and_reports_it(self):
        """Each undo drops the newest corner and emits draftChanged.

        Args: None.
        Returns: None.
        """
        self.draw((0.25, 0.25), (0.75, 0.25), (0.5, 0.75))
        first = list(self.view.polygon_draft[:2])
        self.assertTrue(self.view.undo_corner())
        self.assertEqual(self.view.polygon_draft, first)
        self.assertTrue(self.view.undo_corner())
        self.assertTrue(self.view.undo_corner())
        self.assertEqual(self.view.polygon_draft, [])
        self.assertEqual([len(draft) for draft in self.changes], [2, 1, 0])

    def test_undo_and_clear_do_nothing_without_corners(self):
        """Not drawing, or drawing with no corner: nothing changes or is emitted.

        Args: None.
        Returns: None.
        """
        self.assertFalse(self.view.undo_corner())
        self.assertFalse(self.view.clear_corners())
        self.assertIsNone(self.view.polygon_draft)
        self.view.start_polygon()
        self.assertFalse(self.view.undo_corner())
        self.assertFalse(self.view.clear_corners())
        self.assertEqual(self.changes, [])

    def test_clear_corners_keeps_drawing_and_the_saved_region(self):
        """Clear points empties the draft; the committed region stays.

        Args: None.
        Returns: None.
        """
        self.view.set_polygon(TRIANGLE)
        self.draw((0.25, 0.25), (0.75, 0.25))
        self.assertTrue(self.view.clear_corners())
        self.assertEqual(self.view.polygon_draft, [])
        self.assertEqual(self.view.polygon, TRIANGLE)
        self.assertEqual(self.changes, [[]])
        click_image(self.view, 0.5, 0.5)  # still drawing
        self.assertEqual(len(self.view.polygon_draft), 1)

    def test_backspace_delete_and_undo_keys_remove_corners(self):
        """While drawing, Backspace, Delete and Ctrl+Z each undo one corner.

        Args: None.
        Returns: None.
        """
        self.draw((0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.4, 0.4))
        for event in (key(Qt.Key_Backspace), key(Qt.Key_Delete),
                      key(Qt.Key_Z, Qt.ControlModifier)):
            self.view.keyPressEvent(event)
            self.assertTrue(event.isAccepted())
        self.assertEqual(len(self.view.polygon_draft), 1)
        empty = key(Qt.Key_Backspace)
        self.view.undo_corner()
        self.view.keyPressEvent(empty)  # nothing left: still handled, no error
        self.assertEqual(self.view.polygon_draft, [])

    def test_other_keys_and_keys_while_not_drawing_pass_through(self):
        """Unrelated keys, and Backspace with no draft, reach the widget.

        Args: None.
        Returns: None.
        """
        idle = key(Qt.Key_Backspace)
        self.view.keyPressEvent(idle)
        self.assertFalse(idle.isAccepted())  # QWidget ignores it
        self.draw((0.5, 0.5))
        other = key(Qt.Key_A)
        self.view.keyPressEvent(other)
        self.assertFalse(other.isAccepted())
        self.assertEqual(len(self.view.polygon_draft), 1)

    def test_the_cursor_line_follows_the_mouse_only_after_a_corner(self):
        """The cursor point is tracked from the first corner and cleared on leave.

        Args: None.
        Returns: None.
        """
        self.view.mouseMoveEvent(click_event(100, 100))
        self.assertIsNone(self.view.cursor_point)  # not drawing
        self.view.start_polygon()
        self.view.mouseMoveEvent(click_event(100, 100))
        self.assertIsNone(self.view.cursor_point)  # no corner yet
        click_image(self.view, 0.25, 0.25)
        self.assertAlmostEqual(self.view.cursor_point[0], 500, delta=1)
        self.view.mouseMoveEvent(click_event(200, 150))  # image pixel (1000, 750)
        self.assertEqual(self.view.cursor_point, (1000.0, 750.0))
        self.view.leaveEvent(None)
        self.assertIsNone(self.view.cursor_point)
        self.view.leaveEvent(None)  # already cleared: nothing to do
        self.view.start_polygon()
        self.assertIsNone(self.view.cursor_point)

    def test_a_draft_shows_dots_the_path_and_dashed_closing_and_cursor_lines(self):
        """Dots on every corner (the first larger), the path, two dashed lines.

        Args: None.
        Returns: None.
        """
        self.draw((0.25, 0.25), (0.75, 0.25), (0.5, 0.75))
        self.view.mouseMoveEvent(click_event(200, 150))
        painter = mock.MagicMock()
        self.view.paint_polygon(painter)
        painter.drawPolygon.assert_not_called()
        self.assertEqual(painter.drawPolyline.call_count, 2)  # dark border, then yellow
        self.assertEqual(len(painter.drawPolyline.call_args[0][0]), 3)
        radii = [call.args[1] for call in painter.drawEllipse.call_args_list]
        self.assertEqual(radii, [qt_app.REGION_FIRST_DOT, qt_app.REGION_DOT,
                                 qt_app.REGION_DOT])
        lines = [(call.args[0], call.args[1]) for call in painter.drawLine.call_args_list]
        self.assertEqual(len(lines), 4)  # closing and cursor lines, twice each
        last, first = lines[0]
        self.assertAlmostEqual(first.x(), 0.25 * 1999 * 0.2, delta=0.5)
        self.assertAlmostEqual(last.y(), 0.75 * 1499 * 0.2, delta=0.5)
        self.assertEqual(lines[1][1], QPointF(200, 150))

    def test_one_corner_is_a_plain_dot_with_no_dashed_lines(self):
        """A single corner without a cursor line draws one ordinary dot.

        Args: None.
        Returns: None.
        """
        self.draw((0.5, 0.5))
        self.view.leaveEvent(None)
        painter = mock.MagicMock()
        self.view.paint_polygon(painter)
        painter.drawLine.assert_not_called()
        painter.drawEllipse.assert_called_once()
        self.assertEqual(painter.drawEllipse.call_args.args[1], qt_app.REGION_DOT)

    def test_a_saved_region_is_closed_with_equal_dots_and_no_dashes(self):
        """The committed region draws a closed outline only.

        Args: None.
        Returns: None.
        """
        self.view.set_polygon(TRIANGLE)
        self.view.cursor_point = (10.0, 10.0)  # a stale cursor is ignored
        painter = mock.MagicMock()
        self.view.paint_polygon(painter)
        painter.drawPolyline.assert_not_called()
        painter.drawLine.assert_not_called()
        self.assertEqual(painter.drawPolygon.call_count, 2)
        radii = {call.args[1] for call in painter.drawEllipse.call_args_list}
        self.assertEqual(radii, {qt_app.REGION_DOT})
        painter.setBrush.assert_any_call(Qt.NoBrush)  # the outline is never filled

    def test_clicked_corners_appear_on_screen_and_the_path_grows(self):
        """A rendered view shows a dot for one corner and more with a path.

        Args: None.
        Returns: None.
        """
        self.assertEqual(yellow_pixels(self.view), 0)
        self.draw((0.25, 0.5))
        dot = yellow_pixels(self.view)
        self.assertGreater(dot, 20)
        click_image(self.view, 0.75, 0.5)
        self.assertGreater(yellow_pixels(self.view), dot + 100)
        self.view.undo_corner()
        self.view.undo_corner()
        self.assertEqual(yellow_pixels(self.view), 0)


class GLRegionPaintTests(unittest.TestCase):
    """The GPU view paints a region or a draft without a pixel square."""

    def test_paint_opens_a_painter_for_a_region_or_corners(self):
        """paintGL overlays the region whenever there is something to show.

        It used to paint the outline only together with the Pixels square, so
        clicked corners were invisible in the GPU view.

        Args: None.
        Returns: None.
        """
        view = qt_app.GLImageView()
        self.addCleanup(view.deleteLater)
        view.context = mock.MagicMock()
        view.program, view.vao = mock.MagicMock(), mock.MagicMock()
        view.image_texture, view.lut_texture = 7, 9
        view.show_packet(make_packet(), BLACK, "k")
        view.texture_shape, view.pending = (48, 64), None
        with mock.patch.object(qt_app, "QPainter") as painter, \
                mock.patch.object(view, "paint_polygon") as paint_polygon:
            view.start_polygon()
            view.paintGL()
            painter.assert_not_called()  # drawing, but no corner yet
            view.polygon_draft.append((0.5, 0.5))
            view.paintGL()
            view.set_polygon(TRIANGLE)
            view.paintGL()
        self.assertEqual(paint_polygon.call_count, 2)
        paint_polygon.assert_called_with(painter.return_value)


class RegionButtonsTests(WindowTestCase):
    """Undo point, Clear points and Use full frame in the main window."""

    def setUp(self):
        """Build the window and show a 2000x1500 frame in both panes.

        Args: None.
        Returns: None.
        """
        super().setUp()
        for view in (self.window.view, self.window.second_view):
            view.resize(400, 300)
            view.show_packet(make_packet(width=2000, height=1500), BLACK, None)

    def add_second_camera(self):
        """Give the window a second demo camera and show it in split view.

        Args: None.
        Returns: The new Channel.
        """
        engine = Engine(self.log)
        engine.use_demo("DEMO2")
        channel = Channel(self.log, CameraInfo("DEMO2", "Synthetic camera"),
                          demo=True, engine=engine)
        self.window.channels.append(channel)
        self.window._rebuild_cameras()
        self.addCleanup(self.cleanup_second, channel)
        self.window.set_display_mode("split")
        self.assertIs(self.window._split_second(), channel)
        return channel

    def cleanup_second(self, channel):
        """Close the window first, then stop the second camera's engine.

        Args: channel is the second Channel.
        Returns: None.
        """
        if not self.window.closing:
            self.window.close()
            self.window.deleteLater()
        channel.stop()
        channel.wait(5.0)

    def draw(self, view, *corners):
        """Click corners on a pane while Draw region is on.

        Args: view is the pane; corners are (x, y) fractions of the image.
        Returns: None.
        """
        for fx, fy in corners:
            click_image(view, fx, fy)

    def enabled(self):
        """Read which region buttons are enabled.

        Args: None.
        Returns: (Apply, Undo point, Clear points, Use full frame) booleans.
        """
        window = self.window
        return (window.region_apply.isEnabled(), window.region_undo.isEnabled(),
                window.region_clear_points.isEnabled(), window.region_clear.isEnabled())

    def test_the_buttons_are_labelled_for_what_they_do(self):
        """The row reads Draw region, Apply, Use full frame, Undo point, Clear points.

        Args: None.
        Returns: None.
        """
        window = self.window
        self.assertEqual([window.region_draw.text(), window.region_apply.text(),
                          window.region_clear.text(), window.region_undo.text(),
                          window.region_clear_points.text()],
                         ["Draw region", "Apply", "Use full frame", "Undo point",
                          "Clear points"])
        self.assertIn("Backspace", window.region_undo.toolTip())
        self.assertIn("Auto stretch", window.region_draw.toolTip())
        self.assertEqual(self.enabled(), (False, False, False, False))
        self.assertEqual(window.region_note.text(), "Full frame (no region)")

    def test_undo_point_follows_the_corner_count(self):
        """Undo point and Clear points need a corner; the note counts them.

        Args: None.
        Returns: None.
        """
        window = self.window
        window.region_draw.setChecked(True)
        self.assertEqual(self.enabled(), (True, False, False, False))
        self.draw(window.view, (0.25, 0.25), (0.75, 0.25))
        self.assertEqual(self.enabled(), (True, True, True, False))
        label = window.current.label
        self.assertEqual(window.region_note.text(),
                         f"Region for {label}: 2 corner(s), Apply at 3+")
        window.region_undo.click()
        self.assertEqual(len(window.view.polygon_draft), 1)
        self.assertEqual(window.region_note.text(),
                         f"Region for {label}: 1 corner(s), Apply at 3+")
        window.region_undo.click()
        self.assertEqual(window.view.polygon_draft, [])
        self.assertEqual(window.region_note.text(),
                         "Click at least 3 corners on the image, then Apply")
        self.assertEqual(self.enabled(), (True, False, False, False))

    def test_backspace_on_the_image_updates_the_note_and_buttons(self):
        """A key undo on the view is reported to the window like the button.

        Args: None.
        Returns: None.
        """
        window = self.window
        window.region_draw.setChecked(True)
        self.draw(window.view, (0.5, 0.5))
        window.view.keyPressEvent(key(Qt.Key_Backspace))
        self.assertEqual(window.view.polygon_draft, [])
        self.assertFalse(window.region_undo.isEnabled())
        self.assertEqual(window.region_note.text(),
                         "Click at least 3 corners on the image, then Apply")

    def test_clear_points_keeps_drawing_and_the_saved_region(self):
        """Clear points removes the draft only; Apply then replaces the region.

        Args: None.
        Returns: None.
        """
        window = self.window
        self.engine.update_settings(polygon=TRIANGLE)
        window._show_polygon(TRIANGLE)
        window.region_draw.setChecked(True)
        self.draw(window.view, (0.25, 0.25), (0.75, 0.25), (0.5, 0.75))
        window.region_clear_points.click()
        self.assertTrue(window.region_draw.isChecked())
        self.assertEqual(window.view.polygon_draft, [])
        self.assertEqual(window.view.polygon, TRIANGLE)
        self.assertEqual(self.engine.settings().polygon, TRIANGLE)
        self.assertEqual(self.enabled(), (True, False, False, True))
        self.draw(window.view, (0.2, 0.5), (0.8, 0.5), (0.5, 0.9))
        window.region_apply.click()
        self.assertNotEqual(self.engine.settings().polygon, TRIANGLE)
        self.assertEqual(window.region_note.text(), "Region active in every processed view")
        self.assertEqual(self.enabled(), (False, False, False, True))

    def test_use_full_frame_removes_the_region(self):
        """Use full frame clears the camera's region and ends drawing.

        Args: None.
        Returns: None.
        """
        window = self.window
        window.region_draw.setChecked(True)
        self.draw(window.view, (0.25, 0.25), (0.75, 0.25), (0.5, 0.75))
        window.region_apply.click()
        self.assertTrue(window.region_clear.isEnabled())
        window.region_draw.setChecked(True)
        self.draw(window.view, (0.5, 0.5))
        window.region_clear.click()
        self.assertEqual(self.engine.settings().polygon, ())
        self.assertEqual(window.view.polygon, ())
        self.assertIsNone(window.view.polygon_draft)
        self.assertFalse(window.region_draw.isChecked())
        self.assertEqual(self.enabled(), (False, False, False, False))
        self.assertEqual(window.region_note.text(), "Full frame (no region)")

    def test_undo_and_clear_points_work_on_the_pane_being_drawn(self):
        """In split view the right-hand pane's corners are undone and cleared.

        Args: None.
        Returns: None.
        """
        second = self.add_second_camera()
        window = self.window
        window.region_draw.setChecked(True)
        self.draw(window.second_view, (0.25, 0.25), (0.75, 0.25))
        self.assertTrue(window.region_undo.isEnabled())
        window.region_undo.click()
        self.assertEqual(len(window.second_view.polygon_draft), 1)
        self.assertEqual(window.region_note.text(),
                         f"Region for {second.label}: 1 corner(s), Apply at 3+")
        window.region_clear_points.click()
        self.assertEqual((window.view.polygon_draft, window.second_view.polygon_draft),
                         ([], []))
        self.assertEqual(window.region_note.text(),
                         "Click at least 3 corners on either camera's image, then Apply")
        self.draw(window.second_view, (0.25, 0.25), (0.75, 0.25), (0.5, 0.75))
        window.region_apply.click()
        self.assertTrue(second.engine.settings().polygon)
        self.assertEqual(self.engine.settings().polygon, ())

    def test_use_full_frame_clears_both_cameras_in_split_view(self):
        """Every pane shown goes back to the whole frame, and the log says so.

        Args: None.
        Returns: None.
        """
        second = self.add_second_camera()
        window = self.window
        second.engine.update_settings(polygon=TRIANGLE)
        window._show_polygon(())
        self.assertEqual(window.second_view.polygon, TRIANGLE)
        self.assertTrue(window.region_clear.isEnabled())  # only the right pane has one
        window.region_clear.click()
        self.assertEqual(second.engine.settings().polygon, ())
        self.assertEqual(window.second_view.polygon, ())
        self.assertTrue(self.log.has(f"Region cleared for {second.label}."))
        self.assertFalse(window.region_clear.isEnabled())
        window.region_clear.setEnabled(True)
        window.region_clear.click()  # nothing left on the right: no second log line
        self.assertEqual(sum(f"Region cleared for {second.label}." in line
                             for line in self.log.lines), 1)

    def test_a_draft_note_without_a_camera_gives_just_the_count(self):
        """Corners on a pane with no camera behind it are still counted.

        Args: None.
        Returns: None.
        """
        view = self.window.second_view
        view.start_polygon()
        view.polygon_draft.append((0.5, 0.5))
        self.assertEqual(self.window._draft_note(view), "1 corner(s), Apply at 3+")


if __name__ == "__main__":
    unittest.main()
