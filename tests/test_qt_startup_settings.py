"""Camera-free checks for the startup frame-rate and resolution dialog.

Run from the project root:
    PYTHONPATH=src:tests QT_QPA_PLATFORM=offscreen python -m unittest test_qt_startup_settings

The dialog is driven directly: the tests set its widgets and exec() is
patched, so no window ever waits for input and no camera opens.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
import unittest
from dataclasses import replace
from unittest import mock

from PySide6.QtWidgets import QApplication, QDialog, QLabel

from espi_live import qt_app
from espi_live.camera import CameraInfo
from espi_live.channels import Channel
from list_log import ListLog

APP = QApplication.instance() or QApplication(sys.argv)

BFS_63 = "Blackfly S BFS-U3-63S4M"


class StartupDialogTestCase(unittest.TestCase):
    """Base class: a log and builders for startup channels and the dialog."""

    def setUp(self):
        """Create the shared log.

        Args: None.
        Returns: None.
        """
        self.log = ListLog()

    def flir(self, serial="1", model=BFS_63, **settings):
        """Build an idle FLIR channel, optionally with saved settings.

        Args: serial and model fill the CameraInfo; settings are Settings
            fields that replace the channel's defaults.
        Returns: The Channel.
        """
        channel = Channel(self.log, CameraInfo(serial, model))
        if settings:
            channel.settings = replace(channel.settings, **settings)
        return channel

    def iphone(self):
        """Build an idle iPhone channel (its resolution is set on the phone).

        Args: None.
        Returns: The Channel.
        """
        return Channel(self.log, CameraInfo("00008110-A", "iPhone 15 Pro", kind="iphone",
                                            path="00008110-A", lens="wide"))

    def adapter(self):
        """Build an idle USB-Live2 capture-adapter channel.

        Args: None.
        Returns: The Channel.
        """
        return Channel(self.log, CameraInfo("video 1", "Hauppauge USB-Live2", kind="capture",
                                            vid=0x2040, pid=0xC200))

    def demo(self):
        """Build a synthetic demo channel.

        Args: None.
        Returns: The Channel.
        """
        return Channel(self.log, CameraInfo("DEMO1", "Synthetic camera"), demo=True)

    def dialog(self, channels):
        """Build the dialog for a list of channels, deleted after the test.

        Args: channels is the list of startup Channel objects.
        Returns: The StartupCameraDialog (never shown).
        """
        dialog = qt_app.StartupCameraDialog(channels)
        self.addCleanup(dialog.deleteLater)
        return dialog


def combo_items(combo):
    """List a resolution combo box's entries.

    Args: combo is a row's QComboBox.
    Returns: A list of (text, factor) pairs.
    """
    return [(combo.itemText(index), combo.itemData(index)) for index in range(combo.count())]


class StartupCameraDialogTests(StartupDialogTestCase):
    """StartupCameraDialog: rows, the USB estimate and apply."""

    def test_only_flir_cameras_and_iphones_get_a_row(self):
        """Capture adapters and demo sources are left out, in order otherwise.

        Args: None.
        Returns: None.
        """
        flir, adapter, demo, phone = self.flir(), self.adapter(), self.demo(), self.iphone()
        found = [flir, adapter, demo, phone]
        self.assertEqual(qt_app.StartupCameraDialog.choosable(found), [flir, phone])
        dialog = self.dialog(found)
        self.assertEqual([row[0] for row in dialog.rows], [flir, phone])

    def test_a_known_flir_model_lists_each_resolution_with_its_size(self):
        """A BFS-U3-63S4M offers full, half and quarter size with the pixel counts.

        Args: None.
        Returns: None.
        """
        _channel, _fps, resolution, size, _rate = self.dialog([self.flir()]).rows[0]
        self.assertEqual(size, (3072, 2048))
        self.assertEqual(combo_items(resolution), [
            ("Full · 3072 × 2048", 1),
            ("Half (2 × 2 binning) · 1536 × 1024", 2),
            ("Quarter (4 × 4 binning) · 768 × 512", 4)])

    def test_an_unknown_flir_model_is_flagged_in_the_total(self):
        """A model of unknown size offers bare resolutions and no estimate.

        Args: None.
        Returns: None.
        """
        dialog = self.dialog([self.flir(model="Blackfly S BFS-U3-51S5M")])
        _channel, _fps, resolution, size, rate = dialog.rows[0]
        self.assertIsNone(size)
        self.assertEqual([text for text, _factor in combo_items(resolution)],
                         ["Full", "Half (2 × 2 binning)", "Quarter (4 × 4 binning)"])
        self.assertEqual(rate.text(), "—")
        self.assertEqual(dialog.total.text(),
                         "Total: about 0 MB/s (plus cameras of unknown size)")

    def test_an_iphone_row_has_a_rate_but_no_resolution_choice(self):
        """An iPhone's resolution is set on the phone and is not counted as unknown.

        Args: None.
        Returns: None.
        """
        dialog = self.dialog([self.iphone()])
        _channel, _fps, resolution, size, rate = dialog.rows[0]
        self.assertIsNone(resolution)
        self.assertIsNone(size)
        self.assertEqual(dialog.binning(resolution), 1)
        self.assertIn("set on the phone", [label.text() for label in dialog.findChildren(QLabel)])
        self.assertEqual(rate.text(), "—")
        self.assertEqual(dialog.total.text(), "Total: about 0 MB/s")

    def test_rows_start_from_each_cameras_saved_settings(self):
        """Saved rate and binning are shown; unusable values fall back to valid ones.

        Args: None.
        Returns: None.
        """
        dialog = self.dialog([self.flir(fps=12.0, binning=2),
                              self.flir(serial="2", fps=0.0, binning=3)])
        (_, saved_fps, saved_resolution, _, _), (_, low_fps, odd_resolution, _, _) = dialog.rows
        self.assertEqual((saved_fps.value(), dialog.binning(saved_resolution)), (12.0, 2))
        self.assertEqual((low_fps.value(), dialog.binning(odd_resolution)), (1.0, 1))

    def test_one_full_rate_camera_shows_its_usb_data_without_a_warning(self):
        """A single full-size camera at 30 fps fits on one controller.

        Args: None.
        Returns: None.
        """
        dialog = self.dialog([self.flir()])
        self.assertEqual(dialog.rows[0][4].text(), "189 MB/s")
        self.assertEqual(dialog.total.text(), "Total: about 189 MB/s")
        self.assertEqual(dialog.total.styleSheet(), "")

    def test_two_full_rate_cameras_warn_until_one_is_binned(self):
        """Two full-size cameras exceed the warning level; binning one clears it.

        Args: None.
        Returns: None.
        """
        dialog = self.dialog([self.flir(), self.flir(serial="2")])
        self.assertTrue(dialog.total.text().startswith(
            "Total: about 377 MB/s. That is close to or over what one USB 3 "
            "controller carries (~380 MB/s)"))
        self.assertIn("#c62828", dialog.total.styleSheet())
        dialog.rows[1][2].setCurrentIndex(1)
        self.assertEqual(dialog.rows[1][4].text(), "47 MB/s")
        self.assertEqual(dialog.total.text(), "Total: about 236 MB/s")
        self.assertEqual(dialog.total.styleSheet(), "")

    def test_lowering_a_frame_rate_updates_the_estimate(self):
        """Changing a frame rate recomputes that camera's data and the total.

        Args: None.
        Returns: None.
        """
        dialog = self.dialog([self.flir(), self.flir(serial="2")])
        dialog.rows[0][1].setValue(10.0)
        self.assertEqual(dialog.rows[0][4].text(), "63 MB/s")
        self.assertEqual(dialog.total.text(), "Total: about 252 MB/s")
        self.assertEqual(dialog.total.styleSheet(), "")

    def test_apply_writes_each_choice_and_logs_it(self):
        """apply stores rate and binning per camera, keeps the rest, and logs both.

        Args: None.
        Returns: None.
        """
        flir, phone = self.flir(), self.iphone()
        exposure = flir.settings.exposure_us
        dialog = self.dialog([flir, phone])
        dialog.rows[0][1].setValue(15.0)
        dialog.rows[0][2].setCurrentIndex(2)
        dialog.rows[1][1].setValue(24.0)
        dialog.apply(self.log)
        self.assertEqual((flir.settings.fps, flir.settings.binning), (15.0, 4))
        self.assertEqual(flir.settings.exposure_us, exposure)
        self.assertEqual((phone.settings.fps, phone.settings.binning), (24.0, 1))
        self.assertEqual(self.log.lines, [
            f"{BFS_63} (1): starting at 15 fps, Quarter (4 × 4 binning) · 768 × 512.",
            "iPhone 15 Pro (00008110-A): starting at 24 fps."])


class ChooseStartupSettingsTests(StartupDialogTestCase):
    """choose_startup_settings: show the dialog (patched) and keep its values."""

    def run_choice(self, found, answer, choose=None):
        """Run choose_startup_settings with exec() replaced by a fake.

        Args: found is the list of channels; answer is what exec returns;
            choose is called with the dialog first, as the user would act.
        Returns: The list of dialogs whose exec() was called.
        """
        shown = []

        def fake_exec(dialog):
            """Stand in for QDialog.exec without blocking.

            Args: dialog is the StartupCameraDialog being shown.
            Returns: answer.
            """
            shown.append(dialog)
            if choose is not None:
                choose(dialog)
            return answer

        with mock.patch.object(qt_app.StartupCameraDialog, "exec", fake_exec):
            qt_app.choose_startup_settings(found, self.log)
        return shown

    def test_accepted_dialog_writes_the_chosen_values(self):
        """Values chosen before Start cameras become the camera's settings.

        Args: None.
        Returns: None.
        """
        flir = self.flir()

        def choose(dialog):
            """Pick 20 fps at half resolution.

            Args: dialog is the shown StartupCameraDialog.
            Returns: None.
            """
            dialog.rows[0][1].setValue(20.0)
            dialog.rows[0][2].setCurrentIndex(1)

        shown = self.run_choice([flir], QDialog.Accepted, choose)
        self.assertEqual(len(shown), 1)
        self.assertEqual((flir.settings.fps, flir.settings.binning), (20.0, 2))
        self.assertEqual(self.log.lines, [
            f"{BFS_63} (1): starting at 20 fps, Half (2 × 2 binning) · 1536 × 1024."])

    def test_closed_dialog_still_writes_the_values_it_showed(self):
        """Closing the dialog keeps what it displayed, not unseen saved values.

        Args: None.
        Returns: None.
        """
        flir = self.flir(fps=0.0, binning=3)
        shown = self.run_choice([flir], QDialog.Rejected)
        self.assertEqual(len(shown), 1)
        self.assertEqual((flir.settings.fps, flir.settings.binning), (1.0, 1))
        self.assertEqual(self.log.lines,
                         [f"{BFS_63} (1): starting at 1 fps, Full · 3072 × 2048."])

    def test_no_dialog_without_a_flir_camera_or_iphone(self):
        """Only capture adapters and demo sources: nothing is shown or changed.

        Args: None.
        Returns: None.
        """
        adapter, demo = self.adapter(), self.demo()
        before = (adapter.settings, demo.settings)
        self.assertEqual(self.run_choice([adapter, demo], QDialog.Accepted), [])
        self.assertEqual((adapter.settings, demo.settings), before)
        self.assertEqual(self.log.lines, [])


if __name__ == "__main__":
    unittest.main()
