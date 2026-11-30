"""Live control of a headless run: drive the NI DAQ and the cameras from a script.

``espi_live --headless --control`` reads one JSON command per line on stdin and
answers each with one JSON line on stdout, so a test harness (or a person at a
terminal) can do everything the NI DAQ window and the camera controls do without
a display. Log text goes to stderr and the log file only; stdout carries nothing
but replies and events. A byte-order mark at the start of a line (PowerShell 5.1
adds one to piped text) is ignored.

A command is ``{"cmd": "<name>", "id": <optional, echoed back>, ...arguments}``.
A reply is ``{"ok": true, "id": ..., ...result}`` or ``{"ok": false, "error":
"<text>", "problems": [...]}``. A DAQ fault arrives on its own as
``{"event": "fault", "reason": "<text>"}``.

Commands (cameras are chosen with an optional ``camera``: a position, a label or
a serial number; the default is the first running camera)::

    status                              cameras, DAQ, piezos, frame buffers, faults seen
    daq_scan                            list the NI devices (SIMULATED is always there;
                                        "ni_simulated" marks a device created as
                                        simulated in NI MAX)
    daq_connect {device}                connect; every output goes to 0 V
    daq_apply {settings}                change DaqSettings fields and write them
    daq_follow {camera?}                set the piezo triangles' frequency from the
                                        frame rate now
    daq_zero                            every output to 0 V
    daq_self_test                       step each analog output and read it back
    piezo {on?}                         switch both piezos on (0-9.5 V triangles at
                                        the frequency the frame rate needs) or off
    set_rate {fps}                      set every FLIR and dummy-mode camera's frame
                                        rate (the piezos follow it)
    set_camera {settings, camera?}      change camera settings (checked like a saved profile)
    save {camera?, title?, notes?}      save the newest frame
    reference {camera?}                 capture the reference
    wait {seconds}                      let frames flow (keeps the DAQ watchdog fed)
    quit                                zero the outputs, stop and finish recordings

Closing stdin counts as ``quit``. Every way out (quit, end of input, a signal,
an error) sets the outputs to 0 V. The DAQ's own safety rules are untouched: the
0-9.5 V piezo range, the generator's safety limit, the readback self-check and
the watchdog all live in ``daq``. No GUI imports here.
"""

import json
import math
import queue
import sys
import threading
import time
from dataclasses import asdict, replace

from espi_live import camera, daq, profiles, rate_sync
from espi_live.daq import DaqSettings

POLL_S = 0.1  # how often the loop feeds the DAQ watchdog while idle
DAQ_TIMEOUT_S = 10.0  # longest wait for the DAQ thread to answer one command
SELF_TEST_TIMEOUT_S = 30.0
SAVE_TIMEOUT_S = 30.0
MAX_WAIT_S = 3600.0
CLOSE_TIMEOUT_S = 5.0
MAX_FAULTS = 20  # faults remembered for status
MAX_EVENTS = 50  # engine events kept for a command that waits on one
# DaqSettings fields older builds had (held levels, per-driver triangles, the
# camera pairing): a config file that still names them gets them ignored.
RETIRED_DAQ_FIELDS = frozenset(
    f"{prefix}_{name}" for prefix in ("piezo", "piezo2")
    for name in ("mode", "voltage_v", "amplitude_v", "phase_deg", "bottom_v", "top_v",
                 "step_v", "limit_v", "follow_fps", "camera")) | frozenset(
    ("piezo2_on", "piezo2_frequency_hz", "piezo2_phase_per_frame_deg"))


class CommandError(Exception):
    """A command that cannot be carried out; the session carries on."""

    def __init__(self, message, problems=None):
        """Describe the failure.

        Args: message is the sentence for the reply's "error"; problems is a
            list of sentences (the DAQ's own rejection reasons) or None.
        Returns: None.
        """
        super().__init__(message)
        self.problems = problems


def line_writer(stream):
    """Make the function that writes one JSON line to a stream.

    Args: stream is a text stream (the real stdout).
    Returns: A function taking a dict; it writes it as one line and flushes.
        Values that JSON cannot hold are written as text.
    """
    def write(message):
        """Write one message as a line.

        Args: message is a dict.
        Returns: None.
        """
        stream.write(json.dumps(message, default=str) + "\n")
        stream.flush()
    return write


def divert_console(log):
    """Keep stdout for replies: send log lines and printed text to stderr.

    Args: log is a started AppLog (its console handler and print mirror write
        to the real stdout until this is called).
    Returns: The real stdout, for line_writer(). AppLog.close() restores
        sys.stdout.
    """
    stdout, stderr = log.original
    log.handler.console = stderr
    sys.stdout = sys.stderr
    return stdout


class ControlSession:
    """The commands of a headless control run, against the cameras and the DAQ.

    Everything runs on the calling thread, one command at a time; the DAQ's
    own thread is reached only through its controller.
    """

    def __init__(self, channels, log, daq_controller=None, emit=None, pump=None):
        """Create a session.

        Args: channels is the Channel list (it may be empty: the DAQ commands
            still work); log is the AppLog; daq_controller is a
            daq.DaqController (default: a new one); emit takes the dicts for
            unsolicited event lines; pump is called on every tick to handle
            the engines' events.
        Returns: None.
        """
        self.channels = channels
        self.log = log
        self.daq = daq_controller or daq.DaqController(log)
        self.emit = emit or (lambda message: None)
        self.pump = pump or (lambda: None)
        self.settings = DaqSettings()  # what daq_apply last wrote: the base of the next
        self.faults = []
        self.seen_events = []  # engine events since the last command that waits on one
        self.stopping = False
        self.closed = False

    # ----- running ---------------------------------------------------------

    def handle_line(self, line):
        """Run one input line.

        A byte-order mark at the start of the line is dropped: PowerShell 5.1
        starts piped text with one (U+FEFF), which json.loads refuses and
        str.strip does not count as whitespace.

        Args: line is a line of text.
        Returns: The reply dict, or None for a blank line (a line holding only
            a byte-order mark and whitespace is blank too).
        """
        line = line.lstrip("\ufeff")
        if not line.strip():
            return None
        try:
            command = json.loads(line)
        except ValueError as exc:
            return {"ok": False, "error": f"not valid JSON: {exc}"}
        return self.execute(command)

    def execute(self, command):
        """Run one command.

        Args: command is a dict with a "cmd" name (see the module docstring).
        Returns: The reply dict. A command that fails, or a bug in one, is
            answered with ok false and the session carries on.
        """
        reply = {}
        if isinstance(command, dict) and "id" in command:
            reply["id"] = command["id"]
        try:
            name = command.get("cmd") if isinstance(command, dict) else None
            if not isinstance(name, str):
                raise CommandError('a command is a JSON object with a "cmd" name')
            handler = getattr(self, f"cmd_{name}", None) if name.isidentifier() else None
            if handler is None:
                raise CommandError(f"unknown command {name!r}")
            result = handler(command)
            reply = {"ok": True, **reply, **result}
        except CommandError as exc:
            reply = {"ok": False, **reply, "error": str(exc)}
            if exc.problems:
                reply["problems"] = list(exc.problems)
        except Exception as exc:  # a bug in one command must not end the session
            self.log.exception(f"Control command failed: {exc}")
            reply = {"ok": False, **reply, "error": f"{type(exc).__name__}: {exc}"}
        return reply

    def tick(self):
        """Do the housekeeping between commands.

        Feeds the DAQ watchdog, handles the DAQ's events (a fault is sent as an
        event line) and the engines' events, and keeps the piezo triangles at
        the frequency the frame rate needs.

        Args: None.
        Returns: None.
        """
        self.daq.heartbeat()
        while True:
            try:
                kind, payload = self.daq.events.get_nowait()
            except queue.Empty:
                break
            self._absorb(kind, payload)
        self.pump()
        self._follow()

    def note_event(self, kind, payload, channel):
        """Keep one engine event for a command that waits on one.

        Args: kind and payload are the engine's event; channel is the Channel
            it came from.
        Returns: None.
        """
        self.seen_events = (self.seen_events + [(kind, payload, channel)])[-MAX_EVENTS:]

    def _await_engine(self, kinds, timeout):
        """Wait for one of the engines' events, keeping the housekeeping going.

        Args: kinds is a tuple of event kinds that end the wait; timeout is in
            seconds.
        Returns: (kind, payload) of the event that ended it. Raises
            CommandError when none arrives in time.
        """
        deadline = time.monotonic() + timeout
        while True:
            self.tick()
            for kind, payload, _ in list(self.seen_events):
                if kind in kinds:
                    return kind, payload
            if time.monotonic() >= deadline:
                raise CommandError(f"no answer from the cameras within {timeout:g} s")
            time.sleep(POLL_S)

    def close(self):
        """Set the DAQ outputs to 0 V and finish its thread.

        Args: None.
        Returns: None. Safe to call more than once.
        """
        if self.closed:
            return
        self.closed = True
        if not self.daq.shutdown(CLOSE_TIMEOUT_S):
            self.log.warning("NI DAQ: the device thread did not finish within "
                             f"{CLOSE_TIMEOUT_S:g} s.")

    # ----- DAQ events --------------------------------------------------------

    def _absorb(self, kind, payload):
        """Follow one DAQ event: keep the cameras' view of the outputs right.

        Args: kind and payload are the controller's event.
        Returns: None. A fault or failure is remembered and sent as an event line.
        """
        if kind == "connected":
            self._set_drive(daq.Drive())
        elif kind == "applied":
            self._set_drive(payload.drive)
        elif kind in ("zeroed", "failed", "closed", "fault"):
            self._set_drive(daq.Drive())
            if kind in ("failed", "fault"):
                self.faults = (self.faults + [f"{kind}: {payload}"])[-MAX_FAULTS:]
                if kind == "fault":
                    self.emit({"event": "fault", "reason": payload})

    def _await(self, kinds, timeout=DAQ_TIMEOUT_S):
        """Wait for one of the DAQ's answers, feeding its watchdog meanwhile.

        Args: kinds is a tuple of event kinds that end the wait; timeout is in
            seconds.
        Returns: (kind, payload) of the event that ended it. Raises
            CommandError when the DAQ reports a failure or does not answer.
        """
        deadline = time.monotonic() + timeout
        while True:
            self.daq.heartbeat()
            try:
                kind, payload = self.daq.events.get(timeout=POLL_S)
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise CommandError(f"the DAQ did not answer within {timeout:g} s") \
                        from None
                continue
            self._absorb(kind, payload)
            if kind in kinds:
                return kind, payload
            if kind == "failed":
                raise CommandError(f"the DAQ failed: {payload}")

    def _set_drive(self, drive):
        """Tell every camera what the outputs produce (a demo camera follows it).

        Args: drive is a daq.Drive.
        Returns: None.
        """
        for channel in self.channels:
            channel.set_drive(drive)

    # ----- helpers ------------------------------------------------------------

    def _device(self):
        """Give the connected device.

        Args: None.
        Returns: The daq.DeviceInfo. Raises CommandError when none is connected.
        """
        device = self.daq.status()["device"]
        if device is None:
            raise CommandError("connect to a NI device first (daq_connect)")
        return device

    def _channel(self, command):
        """Pick the camera a command is about.

        Args: command is the command dict; its "camera" is a position, a label
            or a serial number, or missing for the first running camera.
        Returns: The Channel. Raises CommandError when there is none, or it is
            not running.
        """
        wanted = command.get("camera")
        if wanted is None:
            running = [channel for channel in self.channels if channel.engine is not None]
            if not running:
                raise CommandError("no camera is running")
            return running[0]
        channel = None
        if isinstance(wanted, int) and not isinstance(wanted, bool):
            if 0 <= wanted < len(self.channels):
                channel = self.channels[wanted]
        else:
            for candidate in self.channels:
                if wanted in (candidate.label, candidate.info.serial):
                    channel = candidate
        if channel is None:
            raise CommandError(f"no camera {wanted!r}")
        if channel.engine is None:
            raise CommandError(f"{channel.label} is not running")
        return channel

    def _merged(self, values):
        """Lay DAQ setting changes over the settings last applied.

        Args: values is a dict of DaqSettings fields.
        Returns: The new daq.DaqSettings. Raises CommandError for an unknown
            name or a value of the wrong type.
        """
        if not isinstance(values, dict):
            raise CommandError('"settings" must be an object of DaqSettings fields')
        retired = sorted(set(values) & RETIRED_DAQ_FIELDS)
        if retired:
            self.log.warning("NI DAQ: ignoring settings this build no longer has (the piezos "
                             f"run a fixed 0-9.5 V triangle): {', '.join(retired)}")
            values = {name: value for name, value in values.items() if name not in retired}
        known = self.settings.to_dict()
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise CommandError(f"unknown DAQ settings: {', '.join(unknown)}")
        merged = DaqSettings.from_dict({**known, **values})
        wrong = sorted(name for name, value in values.items()
                       if getattr(merged, name) != value
                       or isinstance(value, bool) != isinstance(getattr(merged, name), bool))
        if wrong:
            raise CommandError(f"wrong type or non-finite value for: {', '.join(wrong)}")
        return merged

    @staticmethod
    def _device_dict(info):
        """Describe a device for a reply.

        Args: info is a daq.DeviceInfo.
        Returns: A dict.
        """
        return {"name": info.name, "model": info.model, "serial": info.serial,
                "label": info.label, "simulated": info.simulated,
                "ni_simulated": info.ni_simulated}

    # ----- commands -----------------------------------------------------------

    def cmd_status(self, command):
        """Report the cameras, the DAQ and what the session has seen.

        Args: command is the command dict.
        Returns: The reply fields.
        """
        cameras = []
        for index, channel in enumerate(self.channels):
            engine = channel.engine
            cameras.append({
                "index": index, "label": channel.label, "serial": channel.info.serial,
                "demo": channel.demo, "running": engine is not None,
                "status": engine.status() if engine is not None else {},
                "settings": asdict(engine.settings()) if engine is not None else {}})
        state = self.daq.status()
        return {"cameras": cameras,
                "daq": {"device": self._device_dict(state["device"])
                        if state["device"] is not None else None,
                        "active": state["active"], "summary": state["summary"],
                        "settings": state["settings"].to_dict()
                        if state["settings"] is not None else None,
                        "pending_settings": self.settings.to_dict()},
                "piezo": self._piezo_status(),
                "frame_buffer": {**camera.buffer_status(), "text": camera.buffer_tier_text()},
                "faults": list(self.faults)}

    def cmd_daq_scan(self, command):
        """List the NI devices.

        Args: command is the command dict.
        Returns: The reply fields: devices and reason (why none could be listed).
        """
        self.daq.request("scan")
        _, (devices, reason) = self._await(("devices",))
        return {"devices": [self._device_dict(info) for info in devices] +
                [self._device_dict(daq.SIMULATED_DEVICE)], "reason": reason}

    def cmd_daq_connect(self, command):
        """Connect to a device; every output goes to 0 V.

        Args: command is the command dict with "device" (a DAQmx name or SIMULATED).
        Returns: The reply fields: the device and its outputs.
        """
        name = command.get("device")
        if not isinstance(name, str) or not name:
            raise CommandError('"device" must be a device name (or "Simulated")')
        self.daq.request("connect", device=name)
        _, outputs = self._await(("connected",))
        self.settings = replace(self.settings, device=outputs.device.name,
                                generator_on=False, piezo_on=False)
        return {"device": self._device_dict(outputs.device), "analog": list(outputs.analog),
                "counters": list(outputs.counters)}

    def cmd_daq_apply(self, command):
        """Change DAQ settings and write them to the device.

        Args: command is the command dict; "settings" holds DaqSettings fields,
            laid over the ones last applied (the first time, the defaults).
        Returns: The reply fields: what the outputs now do. A rejection is an
            error whose "problems" are the DAQ's reasons. With the piezos on
            and no piezo_frequency_hz given, the triangles get the frequency
            the frame rate needs.
        """
        device = self._device()
        values = command.get("settings", {})
        merged = replace(self._merged(values), device=device.name)
        if merged.piezo_on and "piezo_frequency_hz" not in values:
            frequency, _ = daq.follow_frequency(merged, self._rate(self._first_channel()))
            if frequency is not None and daq.MIN_TRIANGLE_HZ <= frequency <= daq.MAX_TRIANGLE_HZ:
                merged = replace(merged, piezo_frequency_hz=frequency)
        self.daq.request("apply", settings=merged)
        kind, payload = self._await(("applied", "rejected"))
        if kind == "rejected":
            raise CommandError("the DAQ rejected the settings", payload)
        self.settings = merged
        return {"summary": payload.summary, "active": daq.drives(merged),
                "simulated": device.simulated, "drive": asdict(payload.drive)}

    def cmd_daq_follow(self, command):
        """Set the piezo triangles' frequency from the frame rate now.

        The window does this on a timer; a script does it with this command.

        Args: command is the command dict; "camera" picks the camera whose
            frame rate is used.
        Returns: The reply fields: the camera, its frame rate, the frequency
            and whether the triangle was changed.
        """
        channel = self._channel(command)
        applied = self.daq.status()["settings"]
        if applied is None:
            raise CommandError("apply the piezo settings first (daq_apply)")
        s = applied
        if not (s.piezo_on and daq.assigned_drivers(s)):
            raise CommandError("the piezos are off: piezo with on true, or daq_apply with "
                               "piezo_on true and Thor 1 or Thor 2 assigned")
        settings, fps = self._follow_once(channel, s)
        if settings is None:
            return {"camera": channel.label, "fps": fps, "changed": False,
                    "frequency_hz": s.piezo_frequency_hz, "text": daq.follow_text(s, fps)}
        kind, payload = self._await(("applied", "rejected"))
        if kind == "rejected":
            raise CommandError("the DAQ rejected the settings", payload)
        return {"camera": channel.label, "fps": fps, "changed": True,
                "frequency_hz": settings.piezo_frequency_hz,
                "text": daq.follow_text(settings, fps)}

    def cmd_daq_zero(self, command):
        """Set every output to 0 V.

        Args: command is the command dict.
        Returns: The reply fields (none).
        """
        self._device()
        self.daq.request("zero")
        self._await(("zeroed",))
        self.settings = replace(self.settings, generator_on=False, piezo_on=False)
        return {}

    def cmd_daq_self_test(self, command):
        """Step each analog output and read it back.

        Args: command is the command dict.
        Returns: The reply fields: passed and the result lines.
        """
        self._device()
        self.daq.request("self_test")
        _, (passed, lines) = self._await(("self_test",), SELF_TEST_TIMEOUT_S)
        self.settings = replace(self.settings, generator_on=False, piezo_on=False)
        return {"passed": passed, "lines": lines}

    def cmd_piezo(self, command):
        """Switch both piezos on, at the frequency the frame rate needs, or off.

        Args: command is the command dict; "on" is False for 0 V (default True).
        Returns: The reply fields: on, the frequency and what the outputs do.
            A reason the piezos cannot start is an error.
        """
        on = command.get("on", True)
        if not isinstance(on, bool):
            raise CommandError('"on" must be true or false')
        device = self._device()
        base = self.daq.status()["settings"] or replace(self.settings, device=device.name)
        fps = self._rate(self._first_channel())
        settings, reason = daq.piezo_switched(base, on, fps)
        if settings is None:
            raise CommandError(f"the piezos cannot start: {reason}")
        self.daq.request("apply", settings=settings)
        kind, payload = self._await(("applied", "rejected"))
        if kind == "rejected":
            raise CommandError("the DAQ rejected the settings", payload)
        self.settings = settings
        return {"on": settings.piezo_on, "frequency_hz": settings.piezo_frequency_hz,
                "fps": fps, "summary": payload.summary,
                "text": daq.follow_text(settings, fps) if on else "every piezo output at 0 V"}

    def cmd_set_rate(self, command):
        """Set every FLIR and dummy-mode camera's frame rate.

        Args: command is the command dict with "fps".
        Returns: The reply fields: the rate and the cameras it went to.
        """
        fps = command.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) \
                or fps < rate_sync.MIN_RATE:
            raise CommandError(f'"fps" must be a number of at least {rate_sync.MIN_RATE:g}')
        synced = self._synced()
        if not synced:
            raise CommandError("no FLIR or dummy-mode camera is running")
        for channel in synced:
            channel.engine.update_settings(fps=float(fps))
            channel.engine.request("flush")
        self.log.write(f"Frame rate: {float(fps):.1f} fps for "
                       + ", ".join(channel.label for channel in synced) + ".")
        return {"fps": float(fps), "cameras": [channel.label for channel in synced]}

    def _synced(self):
        """List the running cameras that share the frame rate.

        Args: None.
        Returns: The running FLIR and dummy-mode Channels.
        """
        return [channel for channel in self.channels if channel.engine is not None
                and rate_sync.synced(getattr(channel.engine.camera_info or channel.info,
                                             "kind", None), channel.engine.demo)]

    def _first_channel(self):
        """The first running camera, or None.

        Args: None.
        Returns: A Channel, or None when no camera runs.
        """
        return next((channel for channel in self.channels if channel.engine is not None),
                    None)

    def _rate(self, channel):
        """The frame rate the piezos follow for a camera.

        Args: channel is a Channel, or None.
        Returns: The rate requested of a FLIR or dummy-mode camera (they share
            one), the rate frames arrive from any other camera, or 0.0 when
            none runs.
        """
        if channel is None or channel.engine is None:
            return 0.0
        if channel in self._synced():
            return float(channel.engine.settings().fps)
        return float(channel.engine.status().get("processed_fps") or 0.0)

    def _piezo_status(self):
        """Describe the piezos, for status.

        Args: None.
        Returns: A dict: on, the frequency, the frame rate followed and a sentence.
        """
        applied = self.daq.status()["settings"]
        fps = self._rate(self._first_channel())
        on = bool(applied is not None and applied.piezo_on and daq.assigned_drivers(applied))
        return {"on": on, "fps": fps,
                "frequency_hz": applied.piezo_frequency_hz if applied is not None else None,
                "text": daq.follow_text(applied, fps) if on else "every piezo output at 0 V"}

    def _follow_once(self, channel, applied):
        """Give the piezo triangles the frequency the frame rate needs.

        Args: channel is the camera whose frame rate is used; applied is the
            daq.DaqSettings last written.
        Returns: (settings, fps): the settings sent to the DAQ, or None when
            the triangles already have the right frequency, and the frame rate
            used. Raises CommandError when the frequency cannot be worked out.
        """
        fps = self._rate(channel)
        frequency, reason = daq.follow_frequency(applied, fps)
        if frequency is None:
            raise CommandError(reason)
        settings = daq.followed(applied, fps)
        if settings is None:
            if not daq.MIN_TRIANGLE_HZ <= frequency <= daq.MAX_TRIANGLE_HZ:
                raise CommandError(daq.follow_text(applied, fps))
            return None, fps
        self.daq.request("apply", settings=settings)
        self.settings = settings
        self.log.write(f"NI DAQ: the piezo triangles follow {fps:.1f} fps: "
                       f"{settings.piezo_frequency_hz:.4g} Hz for "
                       f"{settings.piezo_phase_per_frame_deg:g}° per frame.")
        return settings, fps

    def _follow(self):
        """Keep the piezo triangles at the frequency the frame rate needs.

        This is the window's timer, for a run with no window: it leaves the
        triangles alone when anything is wrong.

        Args: None.
        Returns: None.
        """
        applied = self.daq.status()["settings"]
        if applied is None or not applied.piezo_on:
            return
        try:
            self._follow_once(self._channel({}), applied)
        except CommandError:
            return

    def configure_daq(self, config):
        """Connect the DAQ and apply a config file's "daq" block.

        The settings go on with the outputs switched off first, then the
        block's own settings, which may switch the piezos or the generator on.

        Args: config is the run config's "daq" dict: "device" (a DAQmx name or
            "Simulated") and "settings" (DaqSettings fields). "arm" and "tune"
            (the safety checklist and auto-tune of older builds) are accepted
            and ignored. An empty block does nothing.
        Returns: None. Raises CommandError when the block is malformed or the
            DAQ refuses it, so a batch run stops instead of running blind.
        """
        if not config:
            return
        if not isinstance(config, dict):
            raise CommandError('"daq" must be an object with "device" and "settings"')
        unknown = sorted(set(config) - {"device", "settings", "arm", "tune"})
        if unknown:
            raise CommandError(f"unknown daq keys: {', '.join(unknown)}")
        retired = sorted(set(config) & {"arm", "tune"})
        if retired:
            self.log.warning(f"NI DAQ: ignoring {', '.join(retired)} in the config: this "
                             "build has no safety checklist or auto-tune.")
        device = config.get("device")
        if not device:
            return
        if not isinstance(device, str):
            raise CommandError('"daq.device" must be a device name (or "Simulated")')
        settings = config.get("settings", {})
        if not isinstance(settings, dict):
            raise CommandError('"daq.settings" must be an object of DaqSettings fields')
        self.cmd_daq_connect({"device": device})
        if settings:
            self.cmd_daq_apply({"settings": dict(settings, generator_on=False, piezo_on=False)})
            self.cmd_daq_apply({"settings": settings})

    def cmd_set_camera(self, command):
        """Change a camera's settings, checked like a saved profile.

        Args: command is the command dict; "settings" holds Settings fields;
            "camera" picks the camera.
        Returns: The reply fields: the camera and the values applied. Nothing
            is changed when any name or value is wrong.
        """
        channel = self._channel(command)
        values = command.get("settings")
        if not isinstance(values, dict) or not values:
            raise CommandError('"settings" must be an object of camera settings')
        unknown = sorted(set(values) - set(profiles.PERSISTED_FIELDS))
        if unknown:
            raise CommandError(f"unknown camera settings: {', '.join(unknown)}")
        cleaned, problems = {}, []
        for name, value in values.items():
            try:
                cleaned[name] = profiles.clean_value(name, value)
            except ValueError as exc:
                problems.append(f"{name} = {value!r} is {exc}")
        if problems:
            raise CommandError("camera settings rejected", problems)
        current = channel.profile()
        channel.apply_profile(replace(current, settings=replace(current.settings, **cleaned)))
        return {"camera": channel.label, "applied": cleaned}

    def cmd_save(self, command):
        """Save the newest frame and wait until it is written.

        Args: command is the command dict; "camera", "title" and "notes" are optional.
        Returns: The reply fields: the camera.
        """
        channel = self._channel(command)
        channel.engine.request("save", title=str(command.get("title", "headless")),
                               notes=str(command.get("notes", "Headless control")))
        deadline = time.monotonic() + SAVE_TIMEOUT_S
        while channel.engine.save_pending():
            self.tick()
            if time.monotonic() >= deadline:
                raise CommandError(f"the save did not finish within {SAVE_TIMEOUT_S:g} s")
            time.sleep(POLL_S)
        return {"camera": channel.label}

    def cmd_reference(self, command):
        """Capture the reference frame.

        Args: command is the command dict; "camera" is optional.
        Returns: The reply fields: the camera.
        """
        channel = self._channel(command)
        channel.engine.request("reference")
        return {"camera": channel.label}

    def cmd_wait(self, command):
        """Let time pass with the housekeeping running.

        Args: command is the command dict with "seconds" (0 to an hour).
        Returns: The reply fields: how long it waited.
        """
        seconds = command.get("seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) \
                or not 0 <= seconds <= MAX_WAIT_S:
            raise CommandError(f'"seconds" must be a number from 0 to {MAX_WAIT_S:g}')
        end = time.monotonic() + seconds
        while not self.stopping:
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            self.tick()
            time.sleep(min(POLL_S, remaining))
        return {"waited": float(seconds)}

    def cmd_quit(self, command):
        """End the session: the caller zeroes the outputs and stops the cameras.

        Args: command is the command dict.
        Returns: The reply fields (none).
        """
        self.stopping = True
        return {}


def serve(session, source, write, stop=None, duration=0.0):
    """Read commands until quit, end of input, a stop request or the duration.

    Input is read on its own thread, so the loop keeps feeding the DAQ
    watchdog and handling events while it waits for a line.

    Args: session is the ControlSession; source is an iterable of lines (stdin);
        write is the function that writes one reply dict (line_writer());
        stop is a threading.Event that ends the loop (the signal handler's),
        or None; duration is the longest run in seconds, 0 for no limit.
    Returns: None.
    """
    session.emit = write
    lines = queue.SimpleQueue()

    def read():
        """Pass the input lines on, then say the input is closed.

        Args: None.
        Returns: None.
        """
        try:
            for line in source:
                lines.put(line)
        except (OSError, ValueError):
            pass
        lines.put(None)

    threading.Thread(target=read, name="espi-control-input", daemon=True).start()
    begun = time.monotonic()
    while not session.stopping and not (stop is not None and stop.is_set()):
        if duration and time.monotonic() - begun >= duration:
            session.log.write(f"Duration of {duration:g} s reached.")
            return
        try:
            line = lines.get(timeout=POLL_S)
        except queue.Empty:
            session.tick()
            continue
        if line is None:
            session.log.write("Control input closed: stopping.")
            return
        reply = session.handle_line(line)
        if reply is not None:
            write(reply)
        session.tick()
