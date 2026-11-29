"""Checks for espi_live.headless: the --headless batch run, from config to upload.

Run from the project root:  PYTHONPATH=src:tests python -m unittest tests.test_headless

No camera, display, network or real output folder is used: cameras are demo
sources or in-memory doubles, the output folder is a temporary one, the GitHub
Contents API is a fake urlopen that records each request, and signal handlers
are called directly (no signal is ever sent) and put back afterwards.
"""

import base64
import contextlib
import io
import json
import os
import queue
import signal
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
from dataclasses import asdict
from datetime import datetime
from unittest import mock

import cv2
import numpy as np

from espi_live import (capture_uploads, channels, cli, headless, headless_control, log_uploads,
                       paths, updater)
from espi_live.camera import CameraInfo
from espi_live.feedback import FeedbackError
from list_log import ListLog
from source_fixtures import FakeResponse
from test_snapshots import write_avi

REPO = "owner/captures"


def headless_args(*argv):
    """Parse a --headless command line with the real cli parser.

    Args: argv are the options after --headless.
    Returns: The argparse namespace cli hands to headless.main.
    """
    with mock.patch.object(headless, "main", return_value=0) as main, \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            cli.cli(["--headless", *argv])
        except SystemExit:
            pass
    return main.call_args.args[0]


def stop_channels(made):
    """Stop real channels and wait for their engines, as a test cleanup.

    Args: made is the list of Channel.
    Returns: None.
    """
    for channel in made:
        channel.stop()
    for channel in made:
        channel.wait(5)


def png_bytes(shape=(8, 8), seed=0):
    """Encode a noisy grayscale PNG.

    Args: shape is (height, width); seed picks the noise.
    Returns: The PNG file's bytes.
    """
    image = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


class FakeEngine:
    """An Engine double: an event queue, recorded calls, scripted status."""

    def __init__(self, status=None, settings=None):
        """Create the double.

        Args: status is what status() returns (default {}); settings is what
            settings() returns.
        Returns: None.
        """
        self.events = queue.SimpleQueue()
        self.status_values = status or {}
        self.final = settings
        self.started = False
        self.updates = []
        self.requests = []

    def start(self):
        """Record that the worker was started.

        Args: None.
        Returns: None.
        """
        self.started = True

    def update_settings(self, **fields):
        """Record a settings change.

        Args: fields are the changed Settings fields.
        Returns: None.
        """
        self.updates.append(fields)

    def request(self, action, **payload):
        """Record a queued action.

        Args: action is the action name; payload its fields.
        Returns: None.
        """
        self.requests.append((action, payload))

    def status(self):
        """Report the scripted status.

        Args: None.
        Returns: A copy of the status dict.
        """
        return dict(self.status_values)

    def settings(self):
        """Report the scripted settings.

        Args: None.
        Returns: The Settings given at creation.
        """
        return self.final


class FakeChannel:
    """A Channel double with the parts the headless run uses."""

    def __init__(self, serial="SER1", model="Blackfly S", engine=None, supported=True,
                 finishes=True):
        """Create the double.

        Args: serial and model name the camera; engine is its FakeEngine or
            None while idle; supported is what the supported property says;
            finishes is what wait() returns.
        Returns: None.
        """
        self.info = CameraInfo(serial, model)
        self.engine = engine
        self.supported = supported
        self.finishes = finishes
        self.started = False
        self.stopped = False
        self.waits = []

    @property
    def label(self):
        """Name the camera as a Channel does.

        Args: None.
        Returns: The CameraInfo label.
        """
        return self.info.label

    @property
    def active(self):
        """Report whether the channel is processing.

        Args: None.
        Returns: True while it has an engine.
        """
        return self.engine is not None

    def start(self):
        """Turn processing on with a new FakeEngine.

        Args: None.
        Returns: None.
        """
        self.started = True
        self.engine = FakeEngine()

    def stop(self):
        """Turn processing off.

        Args: None.
        Returns: None.
        """
        self.stopped = True
        self.engine = None

    def wait(self, timeout):
        """Record a wait for the stopped engines.

        Args: timeout is the wait in seconds.
        Returns: The finishes flag given at creation.
        """
        self.waits.append(timeout)
        return self.finishes


class FakeClock:
    """A monotonic clock that moves only when told to."""

    def __init__(self, now=1000.0):
        """Start the clock.

        Args: now is the first reading in seconds.
        Returns: None.
        """
        self.now = now

    def __call__(self):
        """Read the clock.

        Args: None.
        Returns: The current reading.
        """
        return self.now


class FakeStop:
    """A stop event whose waits advance a FakeClock instead of sleeping."""

    def __init__(self, clock, set_after=None):
        """Create an unset event.

        Args: clock is the FakeClock to advance; set_after sets the event at
            that many waits (None: never, as with no signal).
        Returns: None.
        """
        self.clock = clock
        self.set_after = set_after
        self.waits = 0
        self.flag = False

    def is_set(self):
        """Report whether a stop was requested.

        Args: None.
        Returns: The flag.
        """
        return self.flag

    def wait(self, seconds):
        """Pass time without sleeping.

        Args: seconds is how far to move the clock.
        Returns: The flag after the wait.
        """
        self.waits += 1
        self.clock.now += seconds
        if self.set_after is not None and self.waits >= self.set_after:
            self.flag = True
        return self.flag


class FakeSession:
    """A ControlSession double that counts its ticks and closes."""

    def __init__(self, channels, log, allow_arm=False, refuse=None):
        """Create the double the way ControlSession is created.

        Args: channels and log are as ControlSession takes them; allow_arm
            is the --daq-checklist-done flag; refuse is an exception that
            configure_daq raises, or None.
        Returns: None.
        """
        self.channels = channels
        self.log = log
        self.allow_arm = allow_arm
        self.refuse = refuse
        self.blocks = []
        self.heard = []
        self.ticks = 0
        self.closed = False

    def configure_daq(self, block):
        """Record the config file's DAQ block, or refuse it.

        Args: block is the "daq" dict.
        Returns: None. Raises the refuse exception when one was given.
        """
        self.blocks.append(block)
        if self.refuse is not None:
            raise self.refuse

    def note_event(self, kind, payload, channel):
        """Record an engine event the run passed on.

        Args: kind, payload and channel are as pump_events reports them.
        Returns: None.
        """
        self.heard.append((kind, payload, channel))

    def tick(self):
        """Count one housekeeping pass.

        Args: None.
        Returns: None.
        """
        self.ticks += 1

    def close(self):
        """Record that the outputs were set to 0 V, and which cameras still ran.

        Args: None.
        Returns: None.
        """
        self.closed = True
        self.running_at_close = [channel.active for channel in self.channels]


class FakeGitHub:
    """A urlopen stand-in for the Contents API: records PUTs, scripts failures."""

    def __init__(self, failures=None):
        """Create the fake.

        Args: failures maps an ending of the repository path to the HTTP
            status that request fails with (default: every request succeeds).
        Returns: None.
        """
        self.failures = failures or {}
        self.calls = []
        self.errors = []

    def __call__(self, request, timeout=None, context=None):
        """Answer one request.

        Args: request is the urllib Request; timeout and context are as
            urlopen takes them.
        Returns: A FakeResponse with an empty JSON object. Raises HTTPError
            when the path ends with a scripted failure.
        """
        repository, remote = request.full_url.split("/repos/", 1)[1].split("/contents/", 1)
        body = json.loads(request.data)
        self.calls.append({"method": request.get_method(), "repository": repository,
                           "remote": remote, "branch": body["branch"],
                           "data": base64.b64decode(body["content"]),
                           "authorization": request.get_header("Authorization")})
        for ending, status in self.failures.items():
            if remote.endswith(ending):
                self.errors.append(urllib.error.HTTPError(request.full_url, status, "scripted",
                                                          {}, io.BytesIO()))
                raise self.errors[-1]
        return FakeResponse(b"{}")

    def close(self):
        """Close the error responses raised so far, as urlopen's caller should.

        Args: None.
        Returns: None.
        """
        for error in self.errors:
            error.close()

    def remotes(self):
        """List the repository paths requested so far.

        Args: None.
        Returns: The paths, in request order.
        """
        return [call["remote"] for call in self.calls]

    def sent(self, ending):
        """Find the bytes of the request whose path ends a given way.

        Args: ending is the end of the repository path.
        Returns: The uploaded bytes.
        """
        return next(call["data"] for call in self.calls if call["remote"].endswith(ending))


class FakeUploader:
    """A CaptureUploader double: records puts, raises a scripted error."""

    def __init__(self, error=None):
        """Create the double.

        Args: error is the FeedbackError every put raises, or None.
        Returns: None.
        """
        self.error = error
        self.stopped = False
        self.puts = []

    def put(self, path, data):
        """Record one upload, or fail it.

        Args: path is the repository path; data is the content.
        Returns: None. Raises the scripted error when there is one.
        """
        self.puts.append((path, data))
        if self.error is not None:
            raise self.error


class OutputCase(unittest.TestCase):
    """Base class: a temporary output folder and an in-memory log."""

    def setUp(self):
        """Redirect the output folder and make the log.

        Args: None.
        Returns: None.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        patcher = mock.patch.object(paths, "OUTPUT_DIR", tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.log = ListLog()

    def write_output(self, folder, name, data, age_s=0.0):
        """Write one file into an output subfolder.

        Args: folder is "recordings" or "frames"; name is the file name; data
            is its bytes; age_s backdates its modification time.
        Returns: The file's path.
        """
        path = os.path.join(paths.output_folder(folder), name)
        with open(path, "wb") as handle:
            handle.write(data)
        if age_s:
            moment = time.time() - age_s
            os.utime(path, (moment, moment))
        return path


class ConfigTests(unittest.TestCase):
    """Reading the JSON config file and merging the command line."""

    def config_file(self, text):
        """Write a config file.

        Args: text is the file's content.
        Returns: The file's path.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "run.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def test_no_file_gives_the_defaults(self):
        """Without --config the run uses DEFAULTS, as a copy.

        Args: None.
        Returns: None.
        """
        config = headless.load_config(None)
        self.assertEqual(config, headless.DEFAULTS)
        config["record"] = True
        self.assertFalse(headless.DEFAULTS["record"])

    def test_file_values_replace_the_defaults_and_unknown_keys_are_reported(self):
        """Known keys are taken; unknown ones are named on stderr and dropped.

        Args: None.
        Returns: None.
        """
        path = self.config_file(json.dumps({"duration_s": 600, "record": True,
                                            "settings": {"mode": "Previous"},
                                            "zoom": 2, "colour": "red"}))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            config = headless.load_config(path)
        self.assertEqual(config["duration_s"], 600)
        self.assertTrue(config["record"])
        self.assertEqual(config["settings"], {"mode": "Previous"})
        self.assertEqual(config["upload_clip_mb"], headless.DEFAULTS["upload_clip_mb"])
        self.assertNotIn("zoom", config)
        self.assertIn("ignoring unknown keys colour, zoom", err.getvalue())

    def test_a_file_that_cannot_be_read_stops_with_a_message(self):
        """A missing file or invalid JSON exits with the reason.

        Args: None.
        Returns: None.
        """
        missing = os.path.join(tempfile.gettempdir(), "espi-no-such-config.json")
        for path in (missing, self.config_file("{nope")):
            with self.subTest(path=path), self.assertRaises(SystemExit) as caught:
                headless.load_config(path)
            self.assertIn(f"Cannot read config {path}", str(caught.exception))

    def test_a_file_that_is_not_an_object_stops_with_a_message(self):
        """A JSON list is refused rather than half-used.

        Args: None.
        Returns: None.
        """
        path = self.config_file("[1, 2]")
        with self.assertRaises(SystemExit) as caught:
            headless.load_config(path)
        self.assertIn("must be a JSON object", str(caught.exception))

    def test_command_line_options_override_the_file(self):
        """Every --headless option given replaces the file's value.

        Args: None.
        Returns: None.
        """
        path = self.config_file(json.dumps({"duration_s": 600, "save_interval_s": 60,
                                            "demo_cameras": 3}))
        args = headless_args("--config", path, "--duration", "5", "--record", "--demo",
                             "--demo-cameras", "2", "--save-interval", "1.5", "--no-upload")
        config = headless.build_config(args)
        self.assertEqual(config["duration_s"], 5.0)
        self.assertTrue(config["record"])
        self.assertTrue(config["demo"])
        self.assertEqual(config["demo_cameras"], 2)
        self.assertEqual(config["save_interval_s"], 1.5)
        self.assertFalse(config["upload"])

    def test_options_left_out_keep_the_files_values(self):
        """Flags that are off do not switch off what the file turned on.

        Args: None.
        Returns: None.
        """
        path = self.config_file(json.dumps({"duration_s": 600, "record": True, "demo": True,
                                            "demo_cameras": 3, "save_interval_s": 60,
                                            "upload": True}))
        config = headless.build_config(headless_args("--config", path))
        self.assertEqual((config["duration_s"], config["record"], config["demo"],
                          config["demo_cameras"], config["save_interval_s"], config["upload"]),
                         (600, True, True, 3, 60, True))

    def test_main_runs_the_merged_config_with_the_flags(self):
        """main passes the config, log level and control flags to run.

        Args: None.
        Returns: None.
        """
        args = headless_args("--demo", "--log-level", "debug", "--control",
                             "--daq-checklist-done")
        with mock.patch.object(headless, "run", return_value=3) as run:
            self.assertEqual(headless.main(args), 3)
        config = run.call_args.args[0]
        self.assertTrue(config["demo"])
        self.assertEqual(run.call_args.args[1], "debug")
        self.assertEqual(run.call_args.kwargs, {"control": True, "checklist_done": True})

    def test_the_command_line_reaches_main(self):
        """espi_live --headless exits with headless.main's code.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(headless, "main", return_value=3) as main, \
                self.assertRaises(SystemExit) as caught:
            cli.cli(["--headless", "--duration", "2"])
        self.assertEqual(caught.exception.code, 3)
        self.assertEqual(main.call_args.args[0].duration, 2.0)


class SignalTests(unittest.TestCase):
    """Ctrl+C and SIGTERM ask for a clean stop; the old handlers come back."""

    def install(self):
        """Install the run's handlers, restored when the test ends.

        Args: None.
        Returns: (stop event, ListLog, previous handlers).
        """
        stop, log = threading.Event(), ListLog()
        previous = headless.install_signals(stop, log)
        self.addCleanup(headless.restore_signals, previous)
        return stop, log, previous

    def test_a_signal_requests_a_stop(self):
        """The first SIGTERM sets the stop event and says why.

        Args: None.
        Returns: None.
        """
        stop, log, _ = self.install()
        handler = signal.getsignal(signal.SIGTERM)
        handler(int(signal.SIGTERM), None)
        self.assertTrue(stop.is_set())
        self.assertTrue(log.has("Signal 15 received: stopping, recordings will be finished."))

    def test_a_second_signal_stops_waiting(self):
        """Another Ctrl+C while stopping raises KeyboardInterrupt.

        Args: None.
        Returns: None.
        """
        _, log, _ = self.install()
        handler = signal.getsignal(signal.SIGINT)
        handler(int(signal.SIGINT), None)
        with self.assertRaises(KeyboardInterrupt):
            handler(int(signal.SIGINT), None)
        self.assertEqual(len(log.lines), 1)

    def test_both_signals_share_the_handler_and_are_restored(self):
        """SIGINT and SIGTERM get one handler; restore_signals puts the old ones back.

        Args: None.
        Returns: None.
        """
        before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
        stop, log = threading.Event(), ListLog()
        previous = headless.install_signals(stop, log)
        try:
            self.assertEqual(previous, before)
            self.assertIs(signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
            self.assertIsNot(signal.getsignal(signal.SIGTERM), before[signal.SIGTERM])
        finally:
            headless.restore_signals(previous)
        for number, handler in before.items():
            self.assertIs(signal.getsignal(number), handler)

    def test_outside_the_main_thread_nothing_is_installed(self):
        """A run started off the main thread keeps the handlers it found.

        Args: None.
        Returns: None.
        """
        before = signal.getsignal(signal.SIGTERM)
        result = []
        worker = threading.Thread(
            target=lambda: result.append(headless.install_signals(threading.Event(), ListLog())))
        worker.start()
        worker.join(5)
        self.assertEqual(result, [{}])
        self.assertIs(signal.getsignal(signal.SIGTERM), before)


class CameraSetupTests(unittest.TestCase):
    """Opening, configuring and starting the cameras."""

    def demo(self, count):
        """Create demo channels, stopped when the test ends.

        Args: count is how many synthetic cameras.
        Returns: (channel list, ListLog).
        """
        log = ListLog()
        made = channels.demo_channels(log, count)
        self.addCleanup(stop_channels, made)
        return made, log

    def test_demo_config_opens_the_demo_cameras(self):
        """demo_cameras synthetic cameras are made; the first is opened.

        Args: None.
        Returns: None.
        """
        config = dict(headless.DEFAULTS, demo=True, demo_cameras=2)
        log = ListLog()
        opened = headless.open_channels(config, log)
        self.addCleanup(stop_channels, opened)
        self.assertEqual([channel.info.serial for channel in opened], ["DEMO1", "DEMO2"])
        self.assertTrue(opened[0].active)
        self.assertFalse(opened[1].active)

    def test_real_cameras_are_detected(self):
        """Without demo the camera detection's channels are used.

        Args: None.
        Returns: None.
        """
        found = [FakeChannel()]
        log = ListLog()
        with mock.patch.object(headless, "open_camera_channels", return_value=found) as opener:
            self.assertIs(headless.open_channels(dict(headless.DEFAULTS), log), found)
        opener.assert_called_once_with(log)

    def test_no_camera_gives_an_empty_list_and_a_reason(self):
        """A detection failure is logged and means no channels.

        Args: None.
        Returns: None.
        """
        log = ListLog()
        failure = RuntimeError("No FLIR camera or recognised capture adapter detected.")
        with mock.patch.object(headless, "open_camera_channels", side_effect=failure):
            self.assertEqual(headless.open_channels(dict(headless.DEFAULTS), log), [])
        self.assertEqual(log.at("ERROR"), ["No camera could be opened: No FLIR camera or "
                                           "recognised capture adapter detected."])

    def test_settings_apply_to_every_camera_and_per_camera_entries_win(self):
        """Shared settings, then entries matched by serial or index, reach each camera.

        Args: None.
        Returns: None.
        """
        made, log = self.demo(2)
        config = dict(headless.DEFAULTS,
                      settings={"mode": "Previous", "exposure_us": 9000.0},
                      cameras=[{"serial": "DEMO2", "settings": {"gain_db": 3.0}},
                               {"index": 0, "settings": {"average": 4}},
                               {"serial": "OTHER", "settings": {"average": 9}}])
        headless.configure(made, config, log)
        first, second = made[0].engine.settings(), made[1].settings
        self.assertEqual((first.mode, first.exposure_us, first.average, first.gain_db),
                         ("Previous", 9000.0, 4, 0.0))
        self.assertEqual((second.mode, second.exposure_us, second.average, second.gain_db),
                         ("Previous", 9000.0, 1, 3.0))
        self.assertEqual([channel.log.prefix for channel in made],
                         [f"[{made[0].label}] ", f"[{made[1].label}] "])

    def test_one_camera_with_no_settings_is_left_alone(self):
        """Nothing is applied, and a single camera's lines get no prefix.

        Args: None.
        Returns: None.
        """
        made, log = self.demo(1)
        before, logged = made[0].engine.settings(), len(log.lines)
        headless.configure(made, dict(headless.DEFAULTS), log)
        self.assertEqual(made[0].engine.settings(), before)
        self.assertEqual(made[0].log.prefix, "")
        self.assertEqual(len(log.lines), logged)

    def test_unknown_settings_are_reported_and_bad_values_keep_the_current_ones(self):
        """Typos are named; a wrong value falls back with a log line, as a profile does.

        Args: None.
        Returns: None.
        """
        made, log = self.demo(1)
        channel = made[0]
        headless.apply_settings(channel, {"exposure_us": 9000.0}, log)
        headless.apply_settings(channel, {"exposure_us": "fast", "gain_db": 2.0,
                                          "zoom": 2, "shutter": 1}, log)
        settings = channel.engine.settings()
        self.assertEqual((settings.exposure_us, settings.gain_db), (9000.0, 2.0))
        self.assertEqual(log.at("WARNING"),
                         [f"{channel.label}: unknown settings ignored: shutter, zoom"])
        self.assertTrue(log.has(f"{channel.label} config: exposure_us = 'fast' is not a number"))

    def test_start_runs_the_opened_camera_and_records_when_asked(self):
        """The opened camera starts; idle ones only with all_cameras and support.

        Args: None.
        Returns: None.
        """
        opened = FakeChannel("SER1", engine=FakeEngine())
        idle = FakeChannel("SER2")
        unsupported = FakeChannel("SER3", supported=False)
        log = ListLog()
        headless.start_channels([opened, idle, unsupported],
                                dict(headless.DEFAULTS, record=True), log)
        self.assertTrue(opened.engine.started)
        self.assertEqual(opened.engine.updates, [{"record": True}])
        self.assertFalse(idle.started)
        self.assertEqual(log.at("INFO"), ["Blackfly S (SER1): running, recording."])
        log = ListLog()
        headless.start_channels([idle, unsupported], dict(headless.DEFAULTS, all_cameras=True),
                                log)
        self.assertTrue(idle.started)
        self.assertEqual(idle.engine.updates, [])
        self.assertFalse(unsupported.started)
        self.assertEqual(log.at("INFO"), ["Blackfly S (SER2): running."])


class EventTests(unittest.TestCase):
    """Engine events, status lines and the stop at the end."""

    def test_events_are_reported_and_ended_cameras_are_stopped(self):
        """Failures are counted, ended cameras stop, every event reaches on_event.

        Args: None.
        Returns: None.
        """
        healthy = FakeChannel("SER1", engine=FakeEngine())
        healthy.engine.events.put(("record_off", None))
        healthy.engine.events.put(("camera_limits", {"Gain": (0.0, 24.0)}))
        fatal = FakeChannel("SER2", engine=FakeEngine())
        fatal.engine.events.put(("fatal", ("Camera unplugged", "traceback")))
        refused = FakeChannel("SER3", engine=FakeEngine())
        refused.engine.events.put(("open_failed", "Could not open the camera"))
        finished = FakeChannel("SER4", engine=FakeEngine())
        finished.engine.events.put(("stopped", None))
        idle = FakeChannel("SER5")
        log, failures, heard = ListLog(), [], []
        alive = headless.pump_events([healthy, fatal, refused, finished, idle], log, failures,
                                     lambda kind, payload, channel: heard.append(
                                         (kind, channel.info.serial)))
        self.assertEqual(alive, 1)
        self.assertEqual(failures, [fatal.label, refused.label])
        self.assertEqual([channel.stopped for channel in (healthy, fatal, refused, finished)],
                         [False, True, True, True])
        self.assertEqual(heard, [("record_off", "SER1"), ("camera_limits", "SER1"),
                                 ("fatal", "SER2"), ("open_failed", "SER3"),
                                 ("stopped", "SER4")])
        self.assertEqual(log.at("WARNING"), ["Blackfly S (SER1): recording stopped by the "
                                             "engine (see the log)."])
        self.assertEqual(log.at("ERROR"), ["Blackfly S (SER2): Camera unplugged",
                                           "Blackfly S (SER3): Could not open the camera"])

    def test_status_lines_describe_each_running_camera(self):
        """Known rates are shown; missing ones are '?' and recording is off.

        Args: None.
        Returns: None.
        """
        busy = FakeChannel("SER1", engine=FakeEngine(status={
            "camera_fps": 30.0, "processed_fps": 29.5, "record": "Recording: 12 s"}))
        quiet = FakeChannel("SER2", engine=FakeEngine())
        log = ListLog()
        headless.log_status([busy, quiet, FakeChannel("SER3")], log)
        self.assertEqual(log.lines, [
            "Blackfly S (SER1): camera 30.0 fps, processed 29.5 fps, Recording: 12 s",
            "Blackfly S (SER2): camera ? fps, processed ? fps, Recording: off"])

    def test_shutdown_keeps_the_final_settings_and_reports_a_slow_stop(self):
        """Settings are taken before the stop; a camera that does not finish is named.

        Args: None.
        Returns: None.
        """
        settings = channels.default_settings(CameraInfo("SER1"))
        running = FakeChannel("SER1", engine=FakeEngine(settings=settings))
        stuck = FakeChannel("SER2", engine=FakeEngine(), finishes=False)
        idle = FakeChannel("SER3")
        log = ListLog()
        final = headless.shutdown([running, stuck, idle], log)
        self.assertEqual(final, {running.label: settings, stuck.label: None})
        self.assertTrue(running.stopped and stuck.stopped)
        self.assertFalse(idle.stopped)
        self.assertEqual([channel.waits for channel in (running, stuck, idle)],
                         [[headless.STOP_WAIT_S]] * 3)
        self.assertEqual(log.at("WARNING"), ["Blackfly S (SER2): did not stop within 20 s."])


class LoopTests(unittest.TestCase):
    """The run loop, on a fake clock so no test waits in real time."""

    def setUp(self):
        """Put the loop on a fake clock.

        Args: None.
        Returns: None.
        """
        self.clock = FakeClock()
        patcher = mock.patch.object(headless, "time",
                                    types.SimpleNamespace(monotonic=self.clock, time=time.time))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.log = ListLog()

    def test_the_duration_ends_the_run_after_saves_and_status_lines(self):
        """Saves come every interval, status every STATUS_EVERY_S, the DAQ ticks each pass.

        Args: None.
        Returns: None.
        """
        busy = FakeChannel("SER1", engine=FakeEngine(status={
            "camera_fps": 30.0, "processed_fps": 30.0, "record": "Recording: on"}))
        quiet = FakeChannel("SER2", engine=FakeEngine())
        idle = FakeChannel("SER3")
        stop, session = FakeStop(self.clock), FakeSession([], self.log)
        config = dict(headless.DEFAULTS, duration_s=61, save_interval_s=20)
        headless.loop([busy, quiet, idle], config, stop, self.log, [], session)
        self.assertTrue(self.log.has("Duration of 61 s reached."))
        save = ("save", {"title": "headless", "notes": "Headless run"})
        self.assertEqual(busy.engine.requests, [save] * 3)  # at 20, 40 and 60 s
        self.assertEqual(quiet.engine.requests, [save] * 3)
        status = [line for line in self.log.lines if line.startswith("Blackfly S (SER1): camera")]
        self.assertEqual(len(status), 2)  # at 30 and 60 s
        self.assertEqual(session.ticks, stop.waits)
        self.assertEqual(stop.waits, int(61 / headless.POLL_S))

    def test_a_stop_request_ends_an_open_ended_run(self):
        """With no duration the loop runs until the stop event is set.

        Args: None.
        Returns: None.
        """
        camera = FakeChannel("SER1", engine=FakeEngine())
        stop, session = FakeStop(self.clock, set_after=5), FakeSession([], self.log)
        headless.loop([camera], dict(headless.DEFAULTS), stop, self.log, [], session)
        self.assertEqual((stop.waits, session.ticks), (5, 5))
        self.assertEqual(camera.engine.requests, [])
        self.assertEqual(self.log.lines, [])

    def test_the_loop_ends_when_no_camera_is_running(self):
        """When the last engine stops the run ends without waiting.

        Args: None.
        Returns: None.
        """
        camera = FakeChannel("SER1", engine=FakeEngine())
        camera.engine.events.put(("stopped", None))
        stop = FakeStop(self.clock)
        headless.loop([camera], dict(headless.DEFAULTS, duration_s=60), stop, self.log, [])
        self.assertTrue(camera.stopped)
        self.assertEqual(stop.waits, 0)
        self.assertEqual(self.log.lines, ["No camera is running any more."])


class DaqSessionTests(unittest.TestCase):
    """The NI DAQ session a config file's "daq" block makes."""

    def test_no_block_means_no_session(self):
        """Without a "daq" block no session (and no DAQ thread) is made.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(headless_control, "ControlSession") as session:
            for config in (dict(headless.DEFAULTS), {"daq": None}, {}):
                self.assertIsNone(headless.daq_session([], config, ListLog(), True))
        session.assert_not_called()

    def test_a_block_configures_a_session(self):
        """The block goes to configure_daq; the checklist flag allows arming.

        Args: None.
        Returns: None.
        """
        cameras, log, block = [FakeChannel()], ListLog(), {"device": "Simulated"}
        with mock.patch.object(headless_control, "ControlSession", FakeSession):
            session = headless.daq_session(cameras, dict(headless.DEFAULTS, daq=block), log,
                                           checklist_done=True)
        self.assertEqual((session.channels, session.log, session.allow_arm), (cameras, log, True))
        self.assertEqual(session.blocks, [block])
        self.assertFalse(session.closed)

    def test_a_refused_block_closes_the_session_and_raises(self):
        """The DAQ thread is not left running when the block is refused.

        Args: None.
        Returns: None.
        """
        made = []

        def refusing(channels_, log, allow_arm=False):
            """Make a session that refuses its block.

            Args: channels_, log and allow_arm are as ControlSession takes them.
            Returns: The FakeSession.
            """
            made.append(FakeSession(channels_, log, allow_arm, refuse=ValueError("bad block")))
            return made[-1]

        with mock.patch.object(headless_control, "ControlSession", refusing), \
                self.assertRaisesRegex(ValueError, "bad block"):
            headless.daq_session([], {"daq": {"device": "Dev1"}}, ListLog(), False)
        self.assertTrue(made[0].closed)


class NewOutputsTests(OutputCase):
    """Finding the recordings and frames a run wrote."""

    def test_only_this_runs_camera_files_are_listed(self):
        """New AVI and PNG files count; demo, old and other files do not.

        Args: None.
        Returns: None.
        """
        since = time.time()
        clip = self.write_output("recordings", "espi_raw_SER1_20261129_120000.avi", b"a")
        self.write_output("recordings", "dummy_espi_raw_DEMO1_20261129_120000.avi", b"a")
        self.write_output("recordings", "espi_raw_SER1_20261128_120000.avi", b"a", age_s=3600)
        self.write_output("recordings", "notes.txt", b"a")
        still = self.write_output("frames", "frame_SER1_20261129_120001.png", b"p")
        loud = self.write_output("frames", "frame_SER2_20261129_120002.PNG", b"p")
        self.write_output("frames", "frame_SER1_20261129_120001.txt", b"t")
        self.write_output("frames", "dummy_frame_DEMO1_20261129_120001.png", b"p")
        self.assertEqual(headless.new_outputs(since),
                         [("rec", clip), ("frame", still), ("frame", loud)])

    def test_an_empty_output_folder_lists_nothing(self):
        """A run that wrote nothing has nothing to upload.

        Args: None.
        Returns: None.
        """
        self.assertEqual(headless.new_outputs(time.time()), [])


class PrepareUploadTests(OutputCase):
    """Reading a file for upload, shrinking a copy when it is too big."""

    def config(self, still_bytes=3 * 1024 * 1024, clip_bytes=20 * 1024 * 1024):
        """Make a run config with the given upload budgets.

        Args: still_bytes and clip_bytes are the budgets in bytes.
        Returns: The config dict.
        """
        return dict(headless.DEFAULTS, upload_still_mb=still_bytes / 1024 / 1024,
                    upload_clip_mb=clip_bytes / 1024 / 1024)

    def work(self):
        """Make the scratch folder an upload uses.

        Args: None.
        Returns: The folder's path.
        """
        work = os.path.join(self.tmp, "work")
        os.makedirs(work)
        return work

    def test_a_still_within_its_budget_is_sent_as_it_is(self):
        """The original bytes go up unchanged.

        Args: None.
        Returns: None.
        """
        data = png_bytes()
        path = self.write_output("frames", "frame_SER1.png", data)
        self.assertEqual(headless.prepare_upload("frame", path, self.config(), self.work()),
                         data)

    def test_an_oversized_still_is_downscaled_and_the_original_kept(self):
        """A still over budget is sent as a smaller PNG; the file is untouched.

        Args: None.
        Returns: None.
        """
        data = png_bytes((256, 256))
        path = self.write_output("frames", "frame_SER1.png", data)
        sent = headless.prepare_upload("frame", path, self.config(still_bytes=40_000),
                                       self.work())
        self.assertLessEqual(len(sent), 40_000)
        image = cv2.imdecode(np.frombuffer(sent, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertLess(image.shape[0], 256)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), data)

    def test_a_still_that_cannot_fit_or_be_read_is_not_sent(self):
        """Too big at the smallest scale, or not an image at all: None.

        Args: None.
        Returns: None.
        """
        noise = self.write_output("frames", "noise.png", png_bytes((256, 256)))
        garbage = self.write_output("frames", "garbage.png", b"x" * 200)
        work = self.work()
        for path in (noise, garbage):
            with self.subTest(path=os.path.basename(path)):
                self.assertIsNone(headless.prepare_upload(
                    "frame", path, self.config(still_bytes=100), work))
                self.assertTrue(os.path.exists(path))

    def test_a_clip_within_its_budget_is_sent_as_it_is(self):
        """A small clip goes up byte for byte, read from a copy.

        Args: None.
        Returns: None.
        """
        path = os.path.join(paths.output_folder("recordings"), "espi_raw_SER1.avi")
        write_avi(path, frames=5, size=(64, 48))
        with open(path, "rb") as handle:
            data = handle.read()
        work = self.work()
        self.assertEqual(headless.prepare_upload("rec", path, self.config(), work), data)
        self.assertEqual(os.listdir(work), ["espi_raw_SER1.avi"])

    def test_an_oversized_clip_is_re_encoded_in_a_copy(self):
        """A clip over budget is sent smaller; the recording keeps its size.

        Args: None.
        Returns: None.
        """
        path = os.path.join(paths.output_folder("recordings"), "espi_raw_SER1.avi")
        write_avi(path)
        size = os.path.getsize(path)
        sent = headless.prepare_upload("rec", path, self.config(clip_bytes=size // 2),
                                       self.work())
        self.assertLessEqual(len(sent), size // 2)
        self.assertEqual(os.path.getsize(path), size)

    def test_a_clip_that_cannot_fit_is_not_sent_and_the_recording_stays(self):
        """No re-encode fits a tiny budget: None, and the original is kept.

        Args: None.
        Returns: None.
        """
        path = os.path.join(paths.output_folder("recordings"), "espi_raw_SER1.avi")
        write_avi(path, frames=5)
        size = os.path.getsize(path)
        self.assertIsNone(headless.prepare_upload("rec", path, self.config(clip_bytes=100),
                                                  self.work()))
        self.assertEqual(os.path.getsize(path), size)


class SendTests(OutputCase):
    """Uploading one file and one blob of bytes."""

    def test_a_prepared_file_is_uploaded(self):
        """The file's bytes go to the repository path.

        Args: None.
        Returns: None.
        """
        data = png_bytes()
        path = self.write_output("frames", "frame_SER1.png", data)
        uploader = FakeUploader()
        self.assertTrue(headless._send(uploader, "frame", path, "captures/x.png",
                                       dict(headless.DEFAULTS), self.tmp, self.log))
        self.assertEqual(uploader.puts, [("captures/x.png", data)])

    def test_a_file_that_cannot_be_read_is_skipped(self):
        """A vanished file is a warning, not an upload or a crash.

        Args: None.
        Returns: None.
        """
        uploader = FakeUploader()
        missing = os.path.join(self.tmp, "gone.avi")
        for kind in ("frame", "rec"):
            with self.subTest(kind=kind):
                self.assertFalse(headless._send(uploader, kind, missing, "captures/x",
                                                dict(headless.DEFAULTS), self.tmp, self.log))
        self.assertEqual(uploader.puts, [])
        self.assertEqual(len(self.log.at("WARNING")), 2)
        self.assertTrue(all(line.startswith(f"Could not read {missing}: ")
                            for line in self.log.at("WARNING")))

    def test_a_file_too_large_even_when_shrunk_is_skipped(self):
        """It stays in the output folder with a warning.

        Args: None.
        Returns: None.
        """
        path = self.write_output("frames", "frame_SER1.png", b"x" * 200)
        uploader = FakeUploader()
        config = dict(headless.DEFAULTS, upload_still_mb=100 / 1024 / 1024)
        self.assertFalse(headless._send(uploader, "frame", path, "captures/x.png", config,
                                        self.tmp, self.log))
        self.assertEqual(uploader.puts, [])
        self.assertEqual(self.log.at("WARNING"), [
            "frame_SER1.png is too large to upload even when shrunk; "
            "it stays in the output folder."])

    def test_an_upload_is_logged_with_its_size(self):
        """A successful put says what went where.

        Args: None.
        Returns: None.
        """
        uploader = FakeUploader()
        self.assertTrue(headless._send_bytes(uploader, b"x" * 1_500_000, "captures/a.avi",
                                             self.log))
        self.assertEqual(self.log.lines, ["Uploaded captures/a.avi (1.5 MB)."])

    def test_a_file_already_there_counts_as_uploaded(self):
        """A 422 (a lost reply to an earlier put) is success, silently.

        Args: None.
        Returns: None.
        """
        uploader = FakeUploader(FeedbackError("exists", 422))
        self.assertTrue(headless._send_bytes(uploader, b"x", "captures/a.avi", self.log))
        self.assertEqual(self.log.lines, [])
        self.assertFalse(uploader.stopped)

    def test_a_rejected_token_or_missing_repository_stops_the_uploads(self):
        """A 401 or 404 fails and marks the uploader stopped.

        Args: None.
        Returns: None.
        """
        for status in (401, 404):
            with self.subTest(status=status):
                uploader = FakeUploader(FeedbackError(f"HTTP {status}", status))
                self.assertFalse(headless._send_bytes(uploader, b"x", "captures/a.avi",
                                                      self.log))
                self.assertTrue(uploader.stopped)
                self.assertEqual(self.log.at("ERROR")[-1],
                                 f"Upload of captures/a.avi failed: HTTP {status}")

    def test_other_failures_leave_the_uploader_running(self):
        """A server error or no network fails this file only.

        Args: None.
        Returns: None.
        """
        for status in (500, None):
            with self.subTest(status=status):
                uploader = FakeUploader(FeedbackError("trouble", status))
                self.assertFalse(headless._send_bytes(uploader, b"x", "captures/a.avi",
                                                      self.log))
                self.assertFalse(uploader.stopped)


class UploadOutputsTests(OutputCase):
    """Copying a run's outputs to the captures repository through a fake GitHub."""

    def setUp(self):
        """Give the run a token, a repository, three cameras and a fake GitHub.

        Args: None.
        Returns: None.
        """
        super().setUp()
        for patcher in (mock.patch.dict(os.environ, {capture_uploads.REPO_ENV: REPO}),
                        mock.patch.object(capture_uploads, "captures_token",
                                          return_value="test-token")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.cameras = [FakeChannel("SER1", "Blackfly S"), FakeChannel("SER2", "Blackfly S"),
                        FakeChannel("SER3", "")]
        self.settings = {self.cameras[0].label: channels.default_settings(
            self.cameras[0].info)}
        self.started = time.time() - 2
        self.ended = self.started + 12.34
        self.work_folders = []

    def upload(self, failures=None, config=None):
        """Run upload_outputs against a fake GitHub.

        Args: failures is as FakeGitHub takes it; config is the run config
            (default DEFAULTS).
        Returns: (result, FakeGitHub).
        """
        github = FakeGitHub(failures)
        real_mkdtemp = tempfile.mkdtemp

        def tracked_mkdtemp(**options):
            """Make the scratch folder and remember it.

            Args: options are as tempfile.mkdtemp takes them.
            Returns: The folder's path.
            """
            self.work_folders.append(real_mkdtemp(**options))
            return self.work_folders[-1]

        self.addCleanup(github.close)
        with mock.patch("urllib.request.urlopen", github), \
                mock.patch.object(headless.tempfile, "mkdtemp", tracked_mkdtemp):
            result = headless.upload_outputs(self.cameras, config or dict(headless.DEFAULTS),
                                             self.started, self.ended, self.settings, self.log)
        for folder in self.work_folders:
            self.assertFalse(os.path.exists(folder), "the scratch folder is left behind")
        return result, github

    def stem(self, camera):
        """Name a camera's captures in the repository.

        Args: camera is the camera label, such as "Blackfly_S-0".
        Returns: The repository path before "-headless...".
        """
        when = datetime.fromtimestamp(self.started)
        machine = log_uploads.machine_id(paths.output_folder("logs"))
        return f"captures/{when:%Y-%m-%d}/{when:%H%M%S}-{machine}-{camera}"

    def write_run(self):
        """Write the outputs of a two-camera run, plus files that are not this run's.

        Args: None.
        Returns: {name: bytes} of the run's files: "clip", "still" (SER1), "other" (SER2).
        """
        files = {"clip": b"RIFF-clip-SER1", "still": png_bytes(seed=1),
                 "other": png_bytes(seed=2)}
        self.write_output("recordings", "espi_raw_SER1_20261129_120000_000000.avi",
                          files["clip"])
        self.write_output("frames", "frame_SER1_20261129_120001_000000_headless.png",
                          files["still"])
        self.write_output("frames", "frame_SER2_20261129_120002_000000_headless.png",
                          files["other"])
        self.write_output("recordings", "dummy_espi_raw_DEMO1_20261129_120000_000000.avi", b"d")
        self.write_output("frames", "frame_SER1_20261128_090000_000000.png", b"old",
                          age_s=3600)
        return files

    def test_each_cameras_files_go_up_with_a_summary(self):
        """Files are named by date, machine and camera; a JSON sidecar lists them.

        Args: None.
        Returns: None.
        """
        files = self.write_run()
        ok, github = self.upload()
        self.assertTrue(ok)
        first, second = self.stem("Blackfly_S-0"), self.stem("Blackfly_S-1")
        self.assertEqual(github.remotes(), [
            f"{first}-headless-rec1.avi", f"{first}-headless-frame1.png",
            f"{first}-headless.json", f"{second}-headless-frame1.png",
            f"{second}-headless.json"])
        self.assertTrue(all(call["method"] == "PUT" and call["repository"] == REPO
                            and call["branch"] == capture_uploads.BRANCH
                            and call["authorization"] == "Bearer test-token"
                            for call in github.calls))
        self.assertEqual(github.sent("-headless-rec1.avi"), files["clip"])
        self.assertEqual(github.sent("0-headless-frame1.png"), files["still"])
        self.assertEqual(github.sent("1-headless-frame1.png"), files["other"])
        summary = json.loads(github.sent("0-headless.json"))
        self.assertEqual(summary, {
            "headless": True, "build": updater.current_build(), "model": "Blackfly S",
            "duration_s": 12.3,
            "settings": json.loads(json.dumps(asdict(self.settings[self.cameras[0].label]))),
            "files": [f"{first}-headless-rec1.avi", f"{first}-headless-frame1.png"]})
        self.assertEqual(json.loads(github.sent("1-headless.json"))["settings"], {})
        self.assertTrue(self.log.has(f"Uploaded 3 of 3 output file(s) to {REPO}."))

    def test_no_token_keeps_the_outputs_local(self):
        """Without a captures token nothing is sent and the run reports it.

        Args: None.
        Returns: None.
        """
        self.write_run()
        with mock.patch.object(capture_uploads, "captures_token", return_value=""):
            ok, github = self.upload()
        self.assertFalse(ok)
        self.assertEqual(github.calls, [])
        self.assertTrue(self.log.at("WARNING")[0].startswith("No captures token"))

    def test_a_file_already_in_the_repository_counts_as_sent(self):
        """A 422 is a success, and the file is still listed in the summary.

        Args: None.
        Returns: None.
        """
        self.write_run()
        ok, github = self.upload({"-headless-rec1.avi": 422})
        self.assertTrue(ok)
        summary = json.loads(github.sent("0-headless.json"))
        self.assertEqual(len(summary["files"]), 2)
        self.assertEqual(self.log.at("ERROR"), [])

    def test_a_failed_file_is_reported_and_the_others_still_go(self):
        """One server error fails the upload but not the rest of the files.

        Args: None.
        Returns: None.
        """
        self.write_run()
        ok, github = self.upload({"0-headless-frame1.png": 500})
        self.assertFalse(ok)
        first = self.stem("Blackfly_S-0")
        self.assertEqual(json.loads(github.sent("0-headless.json"))["files"],
                         [f"{first}-headless-rec1.avi"])
        self.assertIn(f"{self.stem('Blackfly_S-1')}-headless.json", github.remotes())
        self.assertEqual(self.log.at("ERROR"), [
            f"Upload of {first}-headless-frame1.png failed: GitHub returned HTTP 500"])
        self.assertTrue(self.log.has(f"Uploaded 2 of 3 output file(s) to {REPO}."))

    def test_a_camera_whose_files_all_failed_sends_no_summary(self):
        """No sidecar is written for a camera with nothing uploaded.

        Args: None.
        Returns: None.
        """
        self.write_run()
        ok, github = self.upload({"1-headless-frame1.png": 500})
        self.assertFalse(ok)
        self.assertNotIn(f"{self.stem('Blackfly_S-1')}-headless.json", github.remotes())

    def test_a_rejected_token_stops_at_the_first_file(self):
        """A 401 ends the uploads at once; the outputs stay local.

        Args: None.
        Returns: None.
        """
        self.write_run()
        ok, github = self.upload({"-headless-rec1.avi": 401})
        self.assertFalse(ok)
        self.assertEqual(len(github.calls), 1)
        self.assertEqual(self.log.at("ERROR")[-1],
                         "Upload stopped; the outputs stay in the output folder.")
        self.assertFalse(self.log.has("output file(s) to"))

    def test_repeated_failures_stop_the_uploads(self):
        """After MAX_UPLOAD_FAILURES failed files no more are tried.

        Args: None.
        Returns: None.
        """
        for number in range(headless.MAX_UPLOAD_FAILURES + 1):
            self.write_output("frames", f"frame_SER1_20261129_12000{number}_000000.png",
                              png_bytes(seed=number))
        ok, github = self.upload({".png": 503})
        self.assertFalse(ok)
        self.assertEqual(len(github.calls), headless.MAX_UPLOAD_FAILURES)
        self.assertEqual(self.log.at("ERROR")[-1],
                         "Upload stopped; the outputs stay in the output folder.")

    def test_an_oversized_still_goes_up_shrunk(self):
        """The upload budget comes from the config; the original stays full size.

        Args: None.
        Returns: None.
        """
        data = png_bytes((256, 256))
        path = self.write_output("frames", "frame_SER1_20261129_120001_000000.png", data)
        ok, github = self.upload(config=dict(headless.DEFAULTS,
                                             upload_still_mb=40_000 / 1024 / 1024))
        self.assertTrue(ok)
        self.assertLessEqual(len(github.sent("-headless-frame1.png")), 40_000)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), data)


class RunTests(OutputCase):
    """headless.run end to end: demo cameras, the real AppLog, patched uploads."""

    def batch(self, control=False, **config):
        """Run one headless batch in this process.

        Args: control serves stdin (empty here) instead of running to a
            timer; config are the run config's values over DEFAULTS.
        Returns: (exit code, everything the run printed).
        """
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(sys, "stdin", io.StringIO("")):
            code = headless.run(dict(headless.DEFAULTS, **config), "debug", control=control)
        return code, out.getvalue() + err.getvalue()

    def control_sessions(self, refuse=None):
        """Patch ControlSession to make FakeSessions.

        Args: refuse is the exception their configure_daq raises, or None.
        Returns: The list the sessions are added to.
        """
        made = []

        def session(channels_, log, allow_arm=False):
            """Make the run's control session.

            Args: channels_, log and allow_arm are as ControlSession takes them.
            Returns: A FakeSession.
            """
            made.append(FakeSession(channels_, log, allow_arm, refuse=refuse))
            return made[-1]

        patcher = mock.patch.object(headless_control, "ControlSession", session)
        patcher.start()
        self.addCleanup(patcher.stop)
        return made

    def fake_camera(self):
        """Patch detection to find one camera (a demo source), so uploads are wanted.

        Args: None.
        Returns: The list the opened channels are added to.
        """
        opened = []

        def detect(log):
            """Open one synthetic camera as if it were a real one.

            Args: log is the run's AppLog.
            Returns: The channel list.
            """
            opened.extend(channels.demo_channels(log, 1))
            return opened

        patcher = mock.patch.object(headless, "open_camera_channels", side_effect=detect)
        patcher.start()
        self.addCleanup(patcher.stop)
        return opened

    def signalled_loop(self, times, event=None):
        """Patch the loop to receive signals (or an engine event) before it runs.

        Args: times is how many SIGTERMs the installed handler gets; event is
            an (kind, payload) put into the first camera's engine events.
        Returns: None.
        """
        real_loop = headless.loop

        def loop(channels_, config, stop, log, failures, session=None):
            """Call the run's signal handler, then run the real loop.

            Args: as headless.loop takes them.
            Returns: What the real loop returns.
            """
            if event is not None:
                channels_[0].engine.events.put(event)
            handler = signal.getsignal(signal.SIGTERM)
            for _ in range(times):
                handler(int(signal.SIGTERM), None)
            return real_loop(channels_, config, stop, log, failures, session)

        patcher = mock.patch.object(headless, "loop", loop)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_demo_run_ends_at_its_duration_and_uploads_nothing(self):
        """Exit code 0, a log file, and demo outputs are never sent.

        Args: None.
        Returns: None.
        """
        with mock.patch.object(headless, "upload_outputs") as upload:
            code, text = self.batch(demo=True, duration_s=0.3, record=True)
        self.assertEqual(code, 0)
        upload.assert_not_called()
        for line in ("Front end: Headless; log level DEBUG", "Log file: ",
                     "Synthetic camera (DEMO1): running, recording.",
                     "Duration of 0.3 s reached.", "Demo run: nothing is uploaded.",
                     "Headless run finished (exit code 0)."):
            self.assertIn(line, text)
        self.assertTrue(os.listdir(paths.output_folder("logs")))

    def test_no_upload_says_nothing_about_uploads(self):
        """--no-upload on a demo run skips the demo notice too.

        Args: None.
        Returns: None.
        """
        code, text = self.batch(demo=True, duration_s=0.1, upload=False)
        self.assertEqual(code, 0)
        self.assertNotIn("nothing is uploaded", text)

    def test_no_camera_exits_with_2_and_uploads_nothing(self):
        """A run with no camera ends at once with exit code 2.

        Args: None.
        Returns: None.
        """
        failure = RuntimeError("No FLIR camera or recognised capture adapter detected.")
        with mock.patch.object(headless, "open_camera_channels", side_effect=failure), \
                mock.patch.object(headless, "upload_outputs") as upload:
            code, text = self.batch(duration_s=60)
        self.assertEqual(code, 2)
        upload.assert_not_called()
        self.assertIn("No camera could be opened", text)
        self.assertIn("Headless run finished (exit code 2).", text)

    def test_an_error_exits_with_1_and_still_stops_the_cameras(self):
        """An exception is logged with its traceback and the cameras are released.

        Args: None.
        Returns: None.
        """
        opened = self.fake_camera()
        with mock.patch.object(headless, "configure", side_effect=RuntimeError("bad settings")), \
                mock.patch.object(headless, "upload_outputs", return_value=True):
            code, text = self.batch(duration_s=60)
        self.assertEqual(code, 1)
        self.assertIn("Headless run failed: bad settings", text)
        self.assertIsNone(opened[0].engine)
        self.assertEqual(opened[0].retired, [])

    def test_a_signal_stops_the_run_cleanly_and_restores_the_handlers(self):
        """SIGTERM ends an open-ended run with code 0; the old handler comes back.

        Args: None.
        Returns: None.
        """
        before = signal.getsignal(signal.SIGTERM)
        self.signalled_loop(1)
        code, text = self.batch(demo=True)
        self.assertEqual(code, 0)
        self.assertIn("Signal 15 received: stopping, recordings will be finished.", text)
        self.assertNotIn("Duration of", text)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_a_second_signal_interrupts_the_run(self):
        """Two signals interrupt it; it still shuts down and exits 0.

        Args: None.
        Returns: None.
        """
        self.signalled_loop(2)
        code, text = self.batch(demo=True)
        self.assertEqual(code, 0)
        self.assertIn("Interrupted.", text)
        self.assertIn("Headless run finished (exit code 0).", text)

    def test_a_camera_failure_exits_with_1(self):
        """A fatal engine event ends the run once no camera is left.

        Args: None.
        Returns: None.
        """
        self.signalled_loop(0, event=("fatal", ("Camera unplugged", None)))
        code, text = self.batch(demo=True, duration_s=60)
        self.assertEqual(code, 1)
        self.assertIn("Synthetic camera (DEMO1): Camera unplugged", text)
        self.assertIn("No camera is running any more.", text)

    def test_a_daq_block_is_driven_and_set_to_0_v_before_the_cameras_stop(self):
        """The config's DAQ session ticks in the loop and is closed first.

        Args: None.
        Returns: None.
        """
        made = self.control_sessions()
        block = {"device": "Simulated", "settings": {"piezo_on": False}}
        code, _ = self.batch(demo=True, duration_s=0.3, daq=block)
        self.assertEqual(code, 0)
        self.assertEqual(made[0].blocks, [block])
        self.assertFalse(made[0].allow_arm)
        self.assertGreater(made[0].ticks, 0)
        self.assertTrue(made[0].closed)
        self.assertEqual(made[0].running_at_close, [True])

    def test_a_control_run_serves_stdin_hears_engine_events_and_never_uploads(self):
        """--control hands stdin, the duration and the engines' events to the session.

        Args: None.
        Returns: None.
        """
        opened = self.fake_camera()
        made = self.control_sessions()
        served = []

        def serve(session, source, replies, stop, duration):
            """Stand in for headless_control.serve: pass one engine event on.

            Args: as headless_control.serve takes them.
            Returns: None.
            """
            served.append((session, source, stop, duration))
            opened[0].engine.events.put(("record_off", None))
            session.pump()

        with mock.patch.object(headless_control, "serve", serve), \
                mock.patch.object(headless, "upload_outputs") as upload:
            code, text = self.batch(control=True, duration_s=0.5, daq={"device": "Simulated"})
        self.assertEqual(code, 0)
        upload.assert_not_called()
        session, source, stop, duration = served[0]
        self.assertIs(session, made[0])
        self.assertIsInstance(source, io.StringIO)
        self.assertIsInstance(stop, threading.Event)
        self.assertEqual(duration, 0.5)
        self.assertEqual(made[0].blocks, [{"device": "Simulated"}])
        self.assertEqual(made[0].heard, [("record_off", None, opened[0])])
        self.assertTrue(made[0].closed)
        self.assertIn("Control: reading JSON commands on stdin", text)

    def test_a_refused_daq_block_in_a_control_run_still_sets_0_v(self):
        """No camera is fine in a control run, but a refused block ends it with code 1.

        Args: None.
        Returns: None.
        """
        made = self.control_sessions(refuse=ValueError("piezo_top_v is below piezo_bottom_v"))
        with mock.patch.object(headless, "open_channels", return_value=[]), \
                mock.patch.object(headless_control, "serve") as serve:
            code, text = self.batch(control=True, daq={"device": "Simulated"})
        self.assertEqual(code, 1)
        serve.assert_not_called()
        self.assertTrue(made[0].closed)
        self.assertIn("Control run: continuing without a camera", text)
        self.assertIn("Headless run failed: piezo_top_v is below piezo_bottom_v", text)

    def test_a_camera_run_uploads_its_outputs_with_the_final_settings(self):
        """A non-demo run hands its channels, times and settings to the upload.

        Args: None.
        Returns: None.
        """
        opened = self.fake_camera()
        with mock.patch.object(headless, "upload_outputs", return_value=True) as upload:
            code, _ = self.batch(duration_s=0.1, settings={"exposure_us": 9000.0})
        self.assertEqual(code, 0)
        cameras, config, started, ended, final, _ = upload.call_args.args
        self.assertEqual(cameras, opened)
        self.assertEqual(config["duration_s"], 0.1)
        self.assertLessEqual(started, ended)
        self.assertEqual(final[opened[0].label].exposure_us, 9000.0)

    def test_a_failed_upload_exits_with_3(self):
        """An upload that reports failure, or raises, gives exit code 3.

        Args: None.
        Returns: None.
        """
        for outcome in ({"return_value": False}, {"side_effect": OSError("disk full")}):
            with self.subTest(**{key: repr(value) for key, value in outcome.items()}):
                self.fake_camera()
                with mock.patch.object(headless, "upload_outputs", **outcome):
                    code, text = self.batch(duration_s=0.1)
                self.assertEqual(code, 3)
                if "side_effect" in outcome:
                    self.assertIn("Upload failed: disk full", text)


if __name__ == "__main__":
    unittest.main()
