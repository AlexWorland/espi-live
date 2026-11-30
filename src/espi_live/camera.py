"""PySpin camera access: node helpers, configuration and session lifecycle.

PySpin is imported lazily (see load_pyspin) so demo mode and tests never need
the SDK. Read docs/camera/ before changing anything here.

Threading rule: a CameraSession must only be used by one thread at a time.
The engine opens it, uses it, and closes it on its worker thread. Several
sessions (one per camera, each on its own engine thread) share the PySpin
System singleton through acquire_system()/release_system(), because
System.ReleaseInstance() fails while any other camera is still referenced.
"""

import ctypes
import importlib
import os
import sys
import threading
from dataclasses import dataclass

import numpy as np

from . import spinnaker_runtime
from .camera_models import CameraIdentity

PySpin = None  # Imported only when a real camera is requested.

# Device-limit query names and the UI ranges they are clipped to.
CAMERA_RANGES = {
    "ExposureTime": (0.0, 50000.0),
    "Gain": (0.0, 30.0),
    "AcquisitionFrameRate": (0.0, 60.0),
}

# Transport-layer stream counters read for diagnostics. Not every model or
# SDK version offers every one; unreadable ones are skipped.
STREAM_COUNTERS = ("StreamDeliveredFrameCount", "StreamLostFrameCount",
                   "StreamDroppedFrameCount", "StreamIncompleteFrameCount",
                   "StreamFailedBufferCount", "StreamBufferUnderrunCount")

# Each FLIR camera queues its frames in host memory (Spinnaker's OldestFirst
# buffer handling), so a slow moment in processing delays frames instead of
# dropping them. Spinnaker allocates the whole queue when acquisition starts,
# so its size is one of these fixed tiers per camera, chosen once at program
# start (ensure_buffer_tier): the largest whose total over the FLIR cameras
# fits in BUFFER_MEMORY_SHARE of the memory free at that moment.
# The user can pick a tier by hand instead (saved by the front end and set
# with set_buffer_choice before any camera opens).
BUFFER_TIERS_MB = (4096, 2048, 1024, 512)
BUFFER_MEMORY_SHARE = 0.5
BUFFER_AUTO = "auto"
MIN_FRAME_BUFFERS = 10
_buffer_choice = BUFFER_AUTO  # BUFFER_AUTO or a tier in MB
_buffer_tier_mb = None  # the tier in force (None: not chosen yet)
_buffer_check = (0, 0)  # (FLIR cameras, free bytes) seen by the start check


_system_lock = threading.Lock()
_system = None
_system_module = None  # the PySpin module _system came from
_system_users = 0
_library_version = None  # Spinnaker version, read when the System is first created


@dataclass(frozen=True)
class CameraInfo:
    """Identity of one detected camera, video device or synthetic demo source.

    kind is "spinnaker" for FLIR cameras or "capture" for OpenCV video
    devices; a capture device's serial is a short "video N" id, and index,
    backend, vid, pid and path are what the device enumerator reported. An
    iPhone has one entry per back camera: path is the phone's UDID and lens
    names the camera ("wide", "ultra_wide", "telephoto"; empty until the
    phone's app has said which it has).
    """

    serial: str
    model: str = ""
    kind: str = "spinnaker"
    index: int | None = None
    backend: int | None = None
    vid: int | None = None
    pid: int | None = None
    path: str = ""
    lens: str = ""

    @property
    def label(self):
        """Name the camera for menus and log lines.

        Args: None.
        Returns: "model (serial)", or just the serial without a model name.
        """
        return f"{self.model} ({self.serial})" if self.model else self.serial


def load_pyspin():
    """Import PySpin on first use.

    On macOS the Spinnaker libraries are loaded first (spinnaker_runtime).

    Args: None.
    Returns: The PySpin module. Raises ImportError if it is not installed
        or (macOS) its Spinnaker libraries cannot be loaded.
    """
    global PySpin
    if PySpin is None:
        spinnaker_runtime.prepare()
        PySpin = importlib.import_module("PySpin")
    return PySpin


def acquire_system():
    """Take a shared reference to the PySpin System singleton.

    Args: None. PySpin must already be loaded.
    Returns: The System instance; pair every call with release_system().
    """
    global _system, _system_module, _system_users, _library_version
    with _system_lock:
        if _system is None or _system_module is not PySpin:
            _system = PySpin.System.GetInstance()
            _system_module = PySpin
            _system_users = 0
            _library_version = read_library_version(_system)
        _system_users += 1
        return _system


def read_library_version(system):
    """Read the Spinnaker SDK version from the System.

    Args: system is the PySpin System instance.
    Returns: A string such as "4.4.0.246", or None when it cannot be read.
    """
    try:
        version = system.GetLibraryVersion()
        return f"{version.major}.{version.minor}.{version.type}.{version.build}"
    except Exception:  # an SDK without the call, or a failed read
        return None


def spinnaker_version():
    """Name the Spinnaker SDK version this run loaded, for logs and reports.

    Args: None.
    Returns: The version string, or None before a camera was searched for.
    """
    return _library_version


def release_system():
    """Drop a reference from acquire_system(); the last one releases the SDK.

    Args: None.
    Returns: None. Raises whatever System.ReleaseInstance() raises; the
        reference is dropped either way.
    """
    global _system, _system_users
    with _system_lock:
        _system_users = max(0, _system_users - 1)
        if _system_users or _system is None:
            return
        system, _system = _system, None
        system.ReleaseInstance()


def camera_info(cam, index):
    """Identify a camera from its transport-layer node map (no Init needed).

    Args: cam is a PySpin camera; index is its list position, used as the
        name when the serial number cannot be read.
    Returns: A CameraInfo.
    """
    nodemap = cam.GetTLDeviceNodeMap()
    serial = read_string(nodemap, "DeviceSerialNumber") or f"camera {index + 1}"
    return CameraInfo(serial, read_string(nodemap, "DeviceModelName"))


def list_cameras(log):
    """Enumerate the connected FLIR cameras without opening them.

    Args: log is an AppLog or PrefixedLog, for cleanup errors.
    Returns: A list of CameraInfo in SDK order. Raises ImportError without
        PySpin, or the SDK's error when enumeration fails.
    """
    load_pyspin()
    system = acquire_system()
    cam_list = None
    try:
        cam_list = system.GetCameras()
        return [camera_info(cam_list.GetByIndex(index), index)
                for index in range(cam_list.GetSize())]
    finally:
        try:
            if cam_list is not None:
                cam_list.Clear()
        finally:
            try:
                release_system()
            except Exception as exc:
                log.warning(f"System cleanup error: {exc}")


def set_enum(nodemap, name, entry_name):
    """Set an available, writable GenICam enumeration.

    Args: nodemap is the camera or stream map; name identifies the node;
        entry_name identifies the requested enum entry.
    Returns: True if set, or False when unsupported or read-only.
    """
    node = PySpin.CEnumerationPtr(nodemap.GetNode(name))
    if not PySpin.IsWritable(node):
        return False
    entry = PySpin.CEnumEntryPtr(node.GetEntryByName(entry_name))
    if PySpin.IsReadable(entry):
        node.SetIntValue(entry.GetValue())
        return True
    return False


def set_bool(nodemap, name, value):
    """Set an available, writable GenICam boolean.

    Args: nodemap is the camera map; name identifies the node; value is the
        requested boolean state.
    Returns: True if set, or False when read-only.
    """
    node = PySpin.CBooleanPtr(nodemap.GetNode(name))
    if PySpin.IsWritable(node):
        node.SetValue(bool(value))
        return True
    return False


def set_float(nodemap, name, value):
    """Clamp and set an available GenICam floating-point value.

    Args: nodemap is the camera map; name identifies the node; value is the
        requested number in that node's native units.
    Returns: True if set, or False when unsupported or read-only.
    """
    node = PySpin.CFloatPtr(nodemap.GetNode(name))
    if PySpin.IsReadable(node) and PySpin.IsWritable(node):
        node.SetValue(float(np.clip(value, node.GetMin(), node.GetMax())))
        return True
    return False


def set_int(nodemap, name, value):
    """Clamp, align and set an available GenICam integer value.

    Args: nodemap is the camera map; name identifies the node; value is the
        requested integer, clamped to the node's range and rounded down to
        its increment.
    Returns: True if set, or False when unsupported or read-only.
    """
    node = PySpin.CIntegerPtr(nodemap.GetNode(name))
    if not (PySpin.IsReadable(node) and PySpin.IsWritable(node)):
        return False
    low, high = int(node.GetMin()), int(node.GetMax())
    step = max(1, int(node.GetInc()))
    value = min(max(int(value), low), high)
    node.SetValue(low + (value - low) // step * step)
    return True


def apply_binning(log, nodemap, factor):
    """Bin the sensor by a factor in both directions, at the full field of view.

    Binning (or decimation, when a model offers only that) cuts each frame's
    size, and with it the USB bandwidth, by factor squared while keeping the
    whole sensor area in view. Averaging keeps the brightness of a binned
    frame comparable to a full one. Call it before BeginAcquisition: the
    image size cannot change while the camera streams. Factor 1 is written
    too, so a camera left binned by an earlier session returns to full size.

    Args: log is an AppLog or PrefixedLog; nodemap is the camera map; factor
        is the binning factor (1 = full resolution).
    Returns: The factor applied (1 when the camera cannot bin).
    """
    factor = max(1, int(factor))
    applied = 1
    for prefix in ("Binning", "Decimation"):
        try:
            if not (PySpin.IsWritable(PySpin.CIntegerPtr(
                    nodemap.GetNode(f"{prefix}Horizontal")))):
                continue
            if prefix == "Binning":
                set_enum(nodemap, "BinningSelector", "All")
                for axis in ("Horizontal", "Vertical"):
                    set_enum(nodemap, f"Binning{axis}Mode", "Average")
            for axis in ("Horizontal", "Vertical"):
                set_int(nodemap, f"{prefix}{axis}", factor)
            applied = read_int(nodemap, f"{prefix}Horizontal") or 1
            break
        except PySpin.SpinnakerException as exc:
            log.warning(f"Could not set {prefix.lower()} {factor}: {exc}")
    if factor > 1 and applied != factor:
        log.warning(f"Camera cannot bin by {factor}; using {applied}.")
    # The full (binned) sensor area: offsets first, so the size can grow.
    try:
        for name in ("OffsetX", "OffsetY"):
            set_int(nodemap, name, 0)
        for name in ("Width", "Height"):
            set_int(nodemap, name, read_int(nodemap, f"{name}Max"))
    except PySpin.SpinnakerException as exc:
        log.warning(f"Could not reset the image size: {exc}")
    return applied


def readable_float_node(nodemap, name):
    """Find a readable floating-point node for limits or live readback.

    Args: nodemap is a GenICam map; name identifies the requested node.
    Returns: The PySpin float node, or None when it cannot be read.
    """
    try:
        node = PySpin.CFloatPtr(nodemap.GetNode(name))
        return node if PySpin.IsReadable(node) else None
    except PySpin.SpinnakerException:
        return None


def try_setting(log, nodemap, setter, name, value):
    """Apply a camera setting while reporting PySpin failures.

    Args: log is an AppLog or PrefixedLog; nodemap owns the node; setter is a
        setting function; name and value identify the requested setting.
    Returns: None.
    """
    try:
        if setter(nodemap, name, value):
            log.debug(f"Camera setting {name} = {value}")
        else:
            log.warning(f"Camera setting unavailable or read-only: {name}")
    except PySpin.SpinnakerException as exc:
        log.warning(f"Could not set {name}: {exc}")


def read_string(nodemap, name):
    """Read a GenICam string node, tolerating absent or unreadable nodes.

    Args: nodemap is a GenICam map; name identifies the node.
    Returns: The stripped value, or "" when it cannot be read.
    """
    try:
        node = PySpin.CStringPtr(nodemap.GetNode(name))
        return str(node.GetValue()).strip() if PySpin.IsReadable(node) else ""
    except PySpin.SpinnakerException:
        return ""


def read_int(nodemap, name):
    """Read a GenICam integer node, tolerating absent or unreadable nodes.

    Args: nodemap is a GenICam map; name identifies the node.
    Returns: The value, or 0 when it cannot be read.
    """
    try:
        node = PySpin.CIntegerPtr(nodemap.GetNode(name))
        return int(node.GetValue()) if PySpin.IsReadable(node) else 0
    except PySpin.SpinnakerException:
        return 0


def available_memory_bytes():
    """Read how much physical memory is free now.

    Args: None.
    Returns: Bytes of free RAM (the total where the system only reports
        that, as macOS does through sysconf), or 0 when it does not say.
    """
    try:
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                """MEMORYSTATUSEX, for GlobalMemoryStatusEx."""

                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong),
                            ("available_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong),
                            ("available_virtual", ctypes.c_ulonglong),
                            ("available_extended", ctypes.c_ulonglong)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.available)
            return 0
        pages = (os.sysconf("SC_AVPHYS_PAGES") if "SC_AVPHYS_PAGES" in os.sysconf_names
                 else os.sysconf("SC_PHYS_PAGES"))
        return int(os.sysconf("SC_PAGE_SIZE")) * int(pages)
    except (AttributeError, OSError, ValueError):
        return 0


def parse_buffer_choice(value):
    """Read a frame-buffer setting.

    Args: value is BUFFER_AUTO, a tier in MB (4096 or "4096") or a size with
        a unit ("4 GB", "512MB", "1gb").
    Returns: BUFFER_AUTO or a tier from BUFFER_TIERS_MB. Raises ValueError
        naming the choices for anything else.
    """
    text = str(value).strip().lower().replace(" ", "")
    if text == BUFFER_AUTO:
        return BUFFER_AUTO
    scale = 1
    for unit, factor in (("gb", 1024), ("g", 1024), ("mb", 1), ("m", 1)):
        if text.endswith(unit):
            text, scale = text[:-len(unit)], factor
            break
    try:
        megabytes = round(float(text) * scale)
    except ValueError:
        megabytes = None
    if megabytes not in BUFFER_TIERS_MB:
        raise ValueError("frame buffer must be auto or one of "
                         + ", ".join(tier_label(tier) for tier in BUFFER_TIERS_MB))
    return megabytes


def tier_label(tier_mb):
    """Write a tier for people.

    Args: tier_mb is a size in MB.
    Returns: Text such as "4 GB" or "512 MB".
    """
    return f"{tier_mb // 1024} GB" if tier_mb >= 1024 else f"{tier_mb} MB"


def auto_tier(cameras, available):
    """Pick the tier the start check chooses for this memory.

    Args: cameras is how many FLIR cameras share the memory (at least 1
        counts); available is the free RAM in bytes.
    Returns: The largest of BUFFER_TIERS_MB whose total over the cameras fits
        in BUFFER_MEMORY_SHARE of the free RAM, else the smallest tier.
    """
    room = available * BUFFER_MEMORY_SHARE / max(1, int(cameras))
    return next((tier for tier in BUFFER_TIERS_MB if tier * 2 ** 20 <= room),
                BUFFER_TIERS_MB[-1])


def set_buffer_choice(choice):
    """Choose the frame-buffer size by hand, or go back to the start check.

    The size applies to cameras opened afterwards: Spinnaker allocates a
    camera's queue when it starts acquiring.

    Args: choice is anything parse_buffer_choice accepts.
    Returns: The tier in MB now in force for new cameras (for BUFFER_AUTO,
        the start check's choice, or None before it has run).
    """
    global _buffer_choice, _buffer_tier_mb
    _buffer_choice = parse_buffer_choice(choice)
    if _buffer_choice != BUFFER_AUTO:
        _buffer_tier_mb = _buffer_choice
    elif _buffer_check[0]:
        _buffer_tier_mb = auto_tier(*_buffer_check)
    else:
        _buffer_tier_mb = None
    return _buffer_tier_mb


def ensure_buffer_tier(log, cameras):
    """Run the start check once: pick the frame-buffer tier and log it.

    Args: log is an AppLog or PrefixedLog; cameras is how many FLIR cameras
        are connected.
    Returns: The tier in MB in force.
    """
    global _buffer_tier_mb, _buffer_check
    if _buffer_tier_mb is None:
        available = available_memory_bytes()
        _buffer_check = (max(1, int(cameras)), available)
        _buffer_tier_mb = (_buffer_choice if _buffer_choice != BUFFER_AUTO
                           else auto_tier(*_buffer_check))
        log.write(buffer_tier_text())
    return _buffer_tier_mb


def buffer_tier_mb():
    """The frame-queue size new cameras get.

    Args: None.
    Returns: MB per FLIR camera (the smallest tier until the start check
        has run).
    """
    return _buffer_tier_mb or BUFFER_TIERS_MB[-1]


def buffer_status():
    """Describe the frame-buffer setting, for the window and the control server.

    Args: None.
    Returns: A dict: choice (BUFFER_AUTO or MB), tier_mb (in force for new
        cameras, None before the start check), auto_tier_mb (what the start
        check picks, None before it ran), tiers_mb, cameras and free_bytes
        (what the start check saw; 0 before it ran).
    """
    cameras, available = _buffer_check
    return {"choice": _buffer_choice, "tier_mb": _buffer_tier_mb,
            "auto_tier_mb": auto_tier(cameras, available) if cameras else None,
            "tiers_mb": list(BUFFER_TIERS_MB), "cameras": cameras,
            "free_bytes": available}


def buffer_tier_text():
    """Describe the frame-buffer choice for the log and the window.

    Args: None.
    Returns: One sentence.
    """
    cameras, available = _buffer_check
    how = ("set by hand" if _buffer_choice != BUFFER_AUTO else
           f"auto: {cameras} FLIR camera{'' if cameras == 1 else 's'}, "
           + (f"{available / 2 ** 30:.1f} GB free at start" if available > 0
              else "free memory unknown"))
    return (f"Frame buffers: {tier_label(buffer_tier_mb())} per FLIR camera ({how}); "
            "frames wait there, oldest first, while processing catches up.")

def buffer_count(frame_bytes, maximum, budget):
    """Choose how many frames a camera's queue holds.

    Args: frame_bytes is one frame's size (0 when unknown); maximum is the
        largest count the camera's stream accepts (0 when unknown); budget is
        the bytes the queue may use (a buffer tier).
    Returns: The count: the budget in whole frames, at least
        MIN_FRAME_BUFFERS and at most maximum.
    """
    frames = budget // frame_bytes if frame_bytes > 0 else MIN_FRAME_BUFFERS
    frames = max(MIN_FRAME_BUFFERS, int(frames))
    return min(frames, int(maximum)) if maximum > 0 else frames


def configure_buffers(log, stream, frame_bytes, budget):
    """Queue frames oldest first in a host buffer sized to a memory budget.

    Call it before BeginAcquisition: Spinnaker allocates the buffers when
    acquisition starts. With OldestFirst, GetNextImage hands over every frame
    in order; a frame is lost only when the whole queue is full (the stream's
    StreamDroppedFrameCount then rises).

    Args: log is an AppLog or PrefixedLog; stream is the camera's
        transport-layer stream node map; frame_bytes is one frame's size;
        budget is the bytes the queue may use.
    Returns: The frame count in force (0 when the camera's stream does not
        say).
    """
    try:
        set_enum(stream, "StreamBufferCountMode", "Manual")
        node = PySpin.CIntegerPtr(stream.GetNode("StreamBufferCountManual"))
        maximum = int(node.GetMax()) if PySpin.IsReadable(node) else 0
        wanted = buffer_count(frame_bytes, maximum, budget)
        if not set_int(stream, "StreamBufferCountManual", wanted):
            log.warning("Camera setting unavailable or read-only: StreamBufferCountManual")
    except PySpin.SpinnakerException as exc:
        log.warning(f"Could not size the frame buffer: {exc}")
    try_setting(log, stream, set_enum, "StreamBufferHandlingMode", "OldestFirst")
    frames = read_int(stream, "StreamBufferCountManual")
    if frames:
        size = frames * frame_bytes / 2 ** 20 if frame_bytes > 0 else 0
        log.write(f"Frame buffer: {frames} frames"
                  + (f" ({size:,.0f} MB)" if size else "") + ", oldest first")
    return frames


def read_identity(cam):
    """Ask an initialized camera what model it is.

    Vendor, model and serial come from the transport-layer device map (as in
    the SDK's Enumeration example), falling back to the device map; sensor,
    firmware and full-sensor size come from the device map.

    Args: cam is an initialized PySpin camera.
    Returns: A CameraIdentity; fields the camera does not report are empty.
    """
    device = cam.GetNodeMap()
    maps = (cam.GetTLDeviceNodeMap(), device)

    def first(name):
        """Read a string from the first map that has it.

        Args: name identifies the node.
        Returns: The value, or "".
        """
        return next((value for value in (read_string(m, name) for m in maps)
                     if value), "")

    return CameraIdentity(
        vendor=first("DeviceVendorName"), model=first("DeviceModelName"),
        serial=first("DeviceSerialNumber"),
        firmware=read_string(device, "DeviceFirmwareVersion"),
        sensor=read_string(device, "SensorDescription"),
        width=read_int(device, "SensorWidth") or read_int(device, "WidthMax"),
        height=read_int(device, "SensorHeight") or read_int(device, "HeightMax"))


def configure_camera(cam, log, exposure_us=8000.0, gain_db=0.0, fps=30.0, binning=1,
                     buffer_budget=None):
    """Configure Mono8 continuous acquisition at a starting exposure, gain and rate.

    Args: cam is an initialized PySpin camera; log reports unsupported writes;
        exposure_us, gain_db and fps are written to ExposureTime, Gain and
        AcquisitionFrameRate. Omitted, they are the viewer defaults
        (8000 µs, 0 dB, 30 fps). binning is the resolution choice (1 = full
        sensor; 2 or 4 bin the sensor, see apply_binning). buffer_budget is
        the bytes this camera's frame queue may use (None: the tier chosen at
        program start, buffer_tier_mb()).
    Returns: The camera's GenICam node map.
    """
    nodemap = cam.GetNodeMap()
    for name, value in (("PixelFormat", "Mono8"),
                        ("AcquisitionMode", "Continuous"),
                        ("ExposureAuto", "Off"), ("GainAuto", "Off")):
        try_setting(log, nodemap, set_enum, name, value)
    applied = apply_binning(log, nodemap, binning)
    width, height = read_int(nodemap, "Width"), read_int(nodemap, "Height")
    if width and height:
        log.write(f"Resolution: {width} × {height}"
                  + (f" (binned {applied} × {applied})" if applied > 1 else " (full sensor)"))
    try_setting(log, nodemap, set_float, "ExposureTime", exposure_us)
    try_setting(log, nodemap, set_float, "Gain", gain_db)
    try_setting(log, nodemap, set_bool, "AcquisitionFrameRateEnable", True)
    try_setting(log, nodemap, set_float, "AcquisitionFrameRate", fps)
    frame_bytes = read_int(nodemap, "PayloadSize") or width * height
    configure_buffers(log, cam.GetTLStreamNodeMap(), frame_bytes,
                      buffer_tier_mb() * 2 ** 20 if buffer_budget is None else buffer_budget)
    return nodemap


class CameraSession:
    """Own a PySpin camera and its complete acquisition lifecycle."""

    interlaced = False  # FLIR cameras deliver progressive frames

    def __init__(self, log, serial=None, exposure_us=8000.0, gain_db=0.0, fps=30.0,
                 binning=1):
        """Initialize empty camera handles for a connection attempt.

        Args: log is an AppLog or PrefixedLog for diagnostics; serial picks
            a camera by DeviceSerialNumber, or None for the first camera;
            exposure_us, gain_db and fps are applied when the camera opens
            (8000 µs, 0 dB and 30 fps when omitted); binning is the sensor
            binning factor written before acquisition starts (1 = full size).
        Returns: None.
        """
        self.log = log
        self.serial = serial
        self.exposure_us = exposure_us
        self.gain_db = gain_db
        self.fps = fps
        self.binning = binning
        self.info = None
        self.system = None
        self.cam_list = None
        self.cam = None
        self.nodemap = None
        self.identity = CameraIdentity()
        self.initialized = False
        self.acquiring = False
        self.buffer_frames = 0  # frames the Spinnaker queue holds, after open

    def open(self):
        """Detect, initialize, configure, and start the selected FLIR camera.

        Args: None.
        Returns: None; self.info identifies the opened camera. Raises when
            PySpin or the camera is unavailable; any partially opened
            resources are released first.
        """
        load_pyspin()
        try:
            self.system = acquire_system()
            self.cam_list = self.system.GetCameras()
            if self.cam_list.GetSize() < 1:
                raise RuntimeError("No FLIR/Spinnaker cameras detected.")
            for index in range(self.cam_list.GetSize()):
                cam = self.cam_list.GetByIndex(index)
                info = camera_info(cam, index)
                if self.serial is None or info.serial == self.serial:
                    self.cam, self.info = cam, info
                    break
            else:
                raise RuntimeError(f"Camera {self.serial} is no longer connected.")
            ensure_buffer_tier(self.log, self.cam_list.GetSize())  # once per program
            self.cam.Init()
            self.initialized = True
            self.identity = read_identity(self.cam)
            self.nodemap = configure_camera(
                self.cam, self.log, self.exposure_us, self.gain_db, self.fps,
                self.binning)
            self.buffer_frames = (read_int(self.cam.GetTLStreamNodeMap(),
                                           "StreamBufferCountManual")
                                  or MIN_FRAME_BUFFERS)
            self.cam.BeginAcquisition()
            self.acquiring = True
        except Exception:
            self.close()
            raise

    def grab(self, timeout_ms):
        """Wait for the next complete Mono8 frame.

        Args: timeout_ms bounds the wait so the caller stays responsive.
        Returns: (frame, status) where status is "ok" with a NumPy copy that
            outlives the SDK buffer, or "incomplete"/"error" with frame None.
            For "error" the frame slot holds the exception instead.
        """
        try:
            image = self.cam.GetNextImage(timeout_ms)
        except PySpin.SpinnakerException as exc:
            return exc, "error"
        try:
            if image.IsIncomplete():
                return None, "incomplete"
            return image.GetNDArray().copy(), "ok"
        finally:
            image.Release()

    def flush(self):
        """Throw away the frames waiting in the camera's queue.

        Used after the frame rate changes: the queued frames were taken at
        the old rate, so the chain of successive frames starts again.

        Args: None.
        Returns: How many queued frames were discarded.
        """
        discarded = 0
        for _ in range(self.buffer_frames + 1):
            try:
                image = self.cam.GetNextImage(1)
            except PySpin.SpinnakerException:
                break  # the queue is empty
            try:
                discarded += 1
            finally:
                image.Release()
        return discarded

    def set_float(self, name, value):
        """Write a clamped float setting, enabling frame-rate control if needed.

        Args: name is "ExposureTime", "Gain" or "AcquisitionFrameRate";
            value is in the node's native units.
        Returns: None; failures are logged.
        """
        if name == "AcquisitionFrameRate":
            try_setting(self.log, self.nodemap, set_bool,
                        "AcquisitionFrameRateEnable", True)
        try_setting(self.log, self.nodemap, set_float, name, value)

    def limits(self):
        """Read device limits for the adjustable settings.

        Args: None.
        Returns: {node name: (low, high)} clipped to CAMERA_RANGES; nodes that
            cannot be read are omitted.
        """
        result = {}
        for name, (lower, upper) in CAMERA_RANGES.items():
            node = readable_float_node(self.nodemap, name)
            if node is None:
                continue
            try:
                low = max(lower, node.GetMin())
                high = max(low, min(upper, node.GetMax()))
            except PySpin.SpinnakerException:
                continue
            result[name] = (low, high)
        return result

    def read_values(self):
        """Read applied settings and the camera's resulting frame rate.

        Args: None.
        Returns: A dict with keys exposure, gain, requested, resulting; each
            value is a float or None when unavailable.
        """
        values = {}
        for key, name in (("exposure", "ExposureTime"), ("gain", "Gain"),
                          ("requested", "AcquisitionFrameRate"),
                          ("resulting", "AcquisitionResultingFrameRate")):
            node = readable_float_node(self.nodemap, name)
            try:
                values[key] = node.GetValue() if node is not None else None
            except PySpin.SpinnakerException:
                values[key] = None
        return values

    def read_stream_counters(self):
        """Read the transport layer's frame counters, for diagnostics.

        Args: None.
        Returns: {counter name: total} for every STREAM_COUNTERS node this
            camera exposes and can read; empty when it offers none.
        """
        counters = {}
        try:
            nodemap = self.cam.GetTLStreamNodeMap()
        except PySpin.SpinnakerException:
            return counters
        for name in STREAM_COUNTERS:
            try:
                node = PySpin.CIntegerPtr(nodemap.GetNode(name))
                if PySpin.IsReadable(node):
                    counters[name] = int(node.GetValue())
            except PySpin.SpinnakerException:
                continue
        return counters

    def describe(self, values):
        """Format a read_values() result for the status line.

        Args: values is the dict returned by read_values().
        Returns: The status text.
        """
        return format_camera_values(values)

    def close(self):
        """Release acquisition, camera, list, and system in SDK-safe order.

        Args: None.
        Returns: None; cleanup errors are written to the log.
        """
        if self.acquiring:
            try:
                self.cam.EndAcquisition()
            except Exception as exc:
                self.log.warning(f"EndAcquisition error: {exc}")
            self.acquiring = False
        if self.initialized:
            try:
                self.cam.DeInit()
            except Exception as exc:
                self.log.warning(f"DeInit error: {exc}")
            self.initialized = False
        self.cam = None
        self.nodemap = None
        if self.cam_list is not None:
            try:
                self.cam_list.Clear()
            except Exception as exc:
                self.log.warning(f"Camera-list cleanup error: {exc}")
            self.cam_list = None
        if self.system is not None:
            try:
                release_system()
            except Exception as exc:
                self.log.warning(f"System cleanup error: {exc}")
            self.system = None


def format_camera_values(values):
    """Format a read_values() result for a status line.

    Args: values is the dict returned by CameraSession.read_values().
    Returns: Human-readable text; unavailable readings appear as n/a.
    """
    def reading(value, unit, digits):
        """Format one reading.

        Args: value is a float or None; unit is a suffix; digits is precision.
        Returns: Formatted text or n/a.
        """
        return f"{value:.{digits}f}{unit}" if value is not None else "n/a"

    return (f"Applied: {reading(values['exposure'], ' µs', 0)}, "
            f"{reading(values['gain'], ' dB', 1)}; "
            f"FPS set {reading(values['requested'], '', 1)}, "
            f"resulting {reading(values['resulting'], '', 1)}")
