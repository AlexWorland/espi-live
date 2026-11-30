"""Make FLIR's Spinnaker SDK loadable on macOS from the espi-live-sdk copy.

FLIR's macOS PySpin wheel (`_PySpin.cpython-312-darwin.so`, from the
`pyspin-312` package inside `Spinnaker-4.4.0.246.dmg`) links the Spinnaker
libraries by their install path in /usr/local/lib, where FLIR's installer puts
them. A source checkout carries an unchanged copy instead, in
`third_party/spinnaker-4.4/macos-arm64` (the private espi-live-sdk repository,
fetched by scripts/macos/setup_espi_live.sh). Loading that copy's libraries
first, by absolute path and in dependency order, lets the dynamic linker reuse
them for the wheel's references, so no install or admin rights are needed.

Spinnaker also needs SPINNAKER_GENTL64_CTI to find its USB3/GigE GenTL
producer (`Spinnaker_GenTL.cti`); without it System.GetInstance() fails with
error -1012. FLIR's installer sets it only in ~/.zprofile, which other shells
do not read, so it is set here when missing.

The copy is preferred over a FLIR install in /usr/local/lib, because it is
exactly the SDK version the wheel was built for. Only camera.load_pyspin()
calls prepare(). Windows and Linux are untouched.
No GUI imports.
"""

import ctypes
import importlib.util
import os
import sys

from . import paths

SDK_SUBDIR = os.path.join("spinnaker-4.4", "macos-arm64")
SYSTEM_LIBRARY = "/usr/local/lib/libSpinnaker.4.dylib"  # FLIR's installer
SYSTEM_GENTL = "/usr/local/lib/spinnaker-gentl/Spinnaker_GenTL.cti"
DIR_SETTING = "ESPI_SPINNAKER_DIR"  # names another SDK folder
SETUP_SCRIPT = "scripts/macos/setup_espi_live.sh"
LFS_PULL = 'git lfs pull --include="spinnaker-4.4/macos-arm64/**"'
CTI_NAME = "Spinnaker_GenTL.cti"
LFS_POINTER_PREFIX = b"version https://git-lfs"

# Each library after the ones it links (otool -L); the wheel links the last three.
LIBRARIES = (
    "libGCBase_clang140_v3_0.dylib",
    "libLog_clang140_v3_0.dylib",
    "libMathParser_clang140_v3_0.dylib",
    "libNodeMapData_clang140_v3_0.dylib",
    "liblog4cpp_clang140_v3_0.dylib",
    "libXmlParser_clang140_v3_0.dylib",
    "libGenApi_clang140_v3_0.dylib",
    "libSpinnaker.4.dylib",
    "libSpinUpdate.4.dylib",
    "libSpinVideo.4.dylib",
)

_result = None  # what the last successful prepare() did
_failure = ""  # why the last prepare() failed, if it did
_handles = []  # loaded libraries, kept so they stay loaded


def sdk_dir(environ=None):
    """Find the macOS SDK copy.

    Args: environ is the environment to read (None: os.environ).
    Returns: The folder named by ESPI_SPINNAKER_DIR, else
        <project>/third_party/spinnaker-4.4/macos-arm64; None when that
        folder has no lib/ subfolder.
    """
    environ = os.environ if environ is None else environ
    folder = environ.get(DIR_SETTING) or os.path.join(paths.PROJECT_ROOT, "third_party",
                                                      SDK_SUBDIR)
    return folder if os.path.isdir(os.path.join(folder, "lib")) else None


def is_lfs_pointer(path):
    """Tell whether a file is a Git LFS pointer rather than its content.

    Args: path is the file to look at.
    Returns: True when it starts like an LFS pointer; False otherwise,
        including when it cannot be read.
    """
    try:
        with open(path, "rb") as handle:
            return handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX
    except OSError:
        return False


def pyspin_installed():
    """Tell whether this Python can import PySpin, without importing it.

    Args: None.
    Returns: True when the import system finds a PySpin module.
    """
    return importlib.util.find_spec("PySpin") is not None


def set_gentl(environ, gentl_file):
    """Point Spinnaker at a GenTL producer unless the user already has.

    Args: environ is the environment to change; gentl_file is the .cti path.
    Returns: None.
    """
    environ.setdefault("SPINNAKER_GENTL64_CTI", gentl_file)
    environ.setdefault("GENICAM_GENTL64_PATH", os.path.dirname(gentl_file))


def setup_error(reason):
    """Build the ImportError that explains how to get camera support.

    Args: reason says what is wrong.
    Returns: An ImportError naming the reason and the setup script.
    """
    return ImportError(f"FLIR camera support on macOS needs the Spinnaker files ({reason}); "
                       f"run {SETUP_SCRIPT}")


def load_copy(folder, environ):
    """Load the SDK copy's libraries and set its GenTL producer.

    Args: folder is the SDK copy; environ is the environment to change.
    Returns: None. Raises ImportError when the files are LFS pointers or a
        library does not load.
    """
    if is_lfs_pointer(os.path.join(folder, "lib", LIBRARIES[0])):
        raise setup_error(f"{folder} holds Git LFS pointers, not the files; "
                          f"in third_party run {LFS_PULL}")
    for name in LIBRARIES:
        try:
            _handles.append(ctypes.CDLL(os.path.join(folder, "lib", name),
                                        mode=ctypes.RTLD_GLOBAL))
        except OSError as exc:
            raise setup_error(f"{name} did not load: {exc}") from exc
    set_gentl(environ, os.path.join(folder, "gentl", CTI_NAME))


def prepare(platform=None, environ=None):
    """Make PySpin importable on macOS; do nothing elsewhere.

    Safe to call before every import: after one success it returns at once.

    Args: platform is a sys.platform value (None: the running one); environ
        is the environment to read and change (None: os.environ).
    Returns: "" off macOS; "PySpin already loaded"; "repo copy at <folder>"
        (the copy matches the wheel exactly, so it is preferred); or "system"
        for FLIR's own install when there is no copy. Raises ImportError
        naming the problem and the setup script when this Python has no
        PySpin, or the copy is missing or cannot load.
    """
    global _result, _failure
    if _result is not None:
        return _result
    environ = os.environ if environ is None else environ
    try:
        if (platform or sys.platform) != "darwin":
            result = ""
        elif sys.modules.get("PySpin") is not None:
            result = "PySpin already loaded"
        elif not pyspin_installed():
            version = "%d.%d" % sys.version_info[:2]
            raise setup_error(f"PySpin is not installed in this Python {version}; FLIR's "
                              "macOS wheel needs Python 3.12, which the setup makes in .venv")
        elif (folder := sdk_dir(environ)) is not None:
            load_copy(folder, environ)
            result = f"repo copy at {folder}"
        elif os.path.exists(SYSTEM_LIBRARY):
            if os.path.exists(SYSTEM_GENTL):
                set_gentl(environ, SYSTEM_GENTL)
            result = "system"
        else:
            raise setup_error(f"third_party/{SDK_SUBDIR} is missing")
    except ImportError as exc:
        _failure = str(exc)
        raise
    _result, _failure = result, ""
    return result


def description():
    """Say where this run's Spinnaker libraries come from, for --check.

    Args: None.
    Returns: The last prepare() result, "unavailable: <reason>" after a
        failure, or "not prepared" before any call.
    """
    if _failure:
        return f"unavailable: {_failure}"
    return "not prepared" if _result is None else _result
