"""Command-line entry point for the Qt front end."""

import argparse
import importlib
import os
import sys

from espi_live import control, updater
from espi_live.guide import guide_path
from espi_live.logs import LEVELS


def cli(argv=None):
    """Parse options and run the Qt front end.

    Args: argv is an optional list of argument strings; None uses sys.argv.
    Returns: None; exits with the front end's status code, or with a message
        when PySide6 is missing.
    """
    parser = argparse.ArgumentParser(
        prog="espi_live",
        description="Live Blackfly Mono8 preview and ESPI measurement viewer.")
    parser.add_argument("--demo", action="store_true",
                        help="start synthetic video without detecting a camera")
    parser.add_argument("--demo-cameras", type=int, default=1, metavar="N",
                        help="number of synthetic cameras in demo mode "
                             "(default 1)")
    parser.add_argument("--check", action="store_true",
                        help="load the processing engine and the Qt front end "
                             "(no window, no camera), report versions, and exit")
    parser.add_argument("--version", action="store_true",
                        help="print the build number and exit")
    parser.add_argument("--update", action="store_true",
                        help="install the newest prebuilt binary from GitHub and exit")
    parser.add_argument("--no-update-check", action="store_true",
                        help="don't contact GitHub to look for a newer build "
                             "(neither at startup nor later) and don't download "
                             "the source code")
    parser.add_argument("--send-changes", action="store_true",
                        help="send the changes made in the downloaded source code "
                             "(espi-live-source) to the developers for review, and exit")
    parser.add_argument("--log-level", choices=sorted(LEVELS), default=None,
                        help="log detail (default: ESPI_LOG_LEVEL, else info); "
                             "debug adds camera node writes, settings changes "
                             "and frame timing")
    parser.add_argument("--no-error-reports", action="store_true",
                        help="don't send unexpected errors to GitHub as issues "
                             "(also ESPI_ERROR_REPORTS=0)")
    parser.add_argument("--headless", action="store_true",
                        help="run without a window: open the cameras, apply --config, "
                             "record or save frames, upload the outputs and exit "
                             "(Ctrl+C or SIGTERM stops cleanly)")
    parser.add_argument("--config", metavar="FILE",
                        help="JSON settings file for --headless (see espi_live/headless.py)")
    parser.add_argument("--duration", type=float, default=None, metavar="SECONDS",
                        help="--headless: stop after this many seconds (default: run "
                             "until a signal)")
    parser.add_argument("--record", action="store_true",
                        help="--headless: record an AVI of each camera")
    parser.add_argument("--save-interval", type=float, default=None, metavar="SECONDS",
                        help="--headless: also save a PNG of each camera this often")
    parser.add_argument("--no-upload", action="store_true",
                        help="--headless: keep the outputs local, don't send them to "
                             "the captures repository")
    parser.add_argument("--control", action="store_true",
                        help="--headless: read JSON commands on stdin and answer on stdout, "
                             "to drive the NI DAQ, the piezos, the frame rate and the camera "
                             "settings from a script (see espi_live/headless_control.py)")
    # Older builds needed it before a control run could drive the NI DAQ; the
    # safety checklist is gone, so it is accepted (old command lines keep
    # working) and does nothing.
    parser.add_argument("--daq-checklist-done", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--control-port", type=int, default=None, metavar="PORT",
                        help="port for the windowed app's remote-control server "
                             "(default: 8364, then the next free ports)")
    parser.add_argument("--no-control", action="store_true",
                        help="don't start the windowed app's remote-control server")
    sub = parser.add_subparsers(dest="subcommand", metavar="COMMAND")
    control_parser = sub.add_parser(
        "control", help="query or change an already-running windowed instance "
                        "from the terminal")
    control.add_parser(control_parser)
    args = parser.parse_args(argv)
    if args.control and not args.headless:
        parser.error("--control needs --headless")
    if args.version:
        print(updater.describe_build())
        sys.exit(0)
    if args.check:
        sys.exit(self_check())
    if args.update:
        sys.exit(update_now())
    if args.send_changes:
        from espi_live import changes
        sys.exit(changes.send_from_cli())
    if args.subcommand == "control":
        sys.exit(control.run_cli(args))
    if args.headless:
        from espi_live import headless
        sys.exit(headless.main(args))
    try:
        from espi_live import qt_app
    except ImportError as exc:
        raise SystemExit(f"ESPI live needs PySide6 (pip install -r requirements.txt): {exc}")
    sys.exit(qt_app.run(force_demo=args.demo,
                        check_updates=not args.no_update_check,
                        demo_cameras=args.demo_cameras,
                        log_level=args.log_level,
                        send_reports=not args.no_error_reports,
                        control_port=args.control_port,
                        no_control=args.no_control))


def self_check():
    """Import every bundled module a run needs, without opening a window.

    Used by CI to catch a frozen binary that is missing Qt, OpenCV or NumPy
    pieces, which --help alone would not load. The report says whether a
    feedback token and a logs token are present and does not print them.

    Args: None.
    Returns: 0 when everything imports, 1 otherwise (the error is printed).
    """
    try:
        import cv2
        import numpy
        import PySide6
        for module in ("espi_live.engine", "espi_live.qt_app", "espi_live.updater",
                       "espi_live.error_reports", "espi_live.changes"):
            importlib.import_module(module)
        if not os.path.isfile(guide_path()):
            print("Self-check failed: user guide missing at "
                  f"{guide_path()}", file=sys.stderr)
            return 1
    except Exception as exc:
        print(f"Self-check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    try:
        from espi_live.camera import load_pyspin
        pyspin = f"PySpin {load_pyspin().__file__}"
    except ImportError:
        pyspin = "PySpin not bundled (demo only)"
    from espi_live.spinnaker_runtime import description
    runtime = description()
    if runtime:  # macOS only: where the Spinnaker libraries came from
        pyspin += f"; Spinnaker runtime: {runtime}"
    from espi_live.capture import import_enumerator  # imports only; lists nothing
    from espi_live.daq import support_text  # imports pyLabLib; opens no device
    from espi_live.feedback import feedback_token
    from espi_live.capture_uploads import captures_token
    from espi_live.log_uploads import logs_token
    enumerator, problem = import_enumerator()
    video = ("Video devices: cv2_enumerate_cameras "
             + ("available" if enumerator else problem))
    # Present or absent only: the token itself stays out of the log.
    token = "present" if feedback_token() else "absent"
    logs = "present" if logs_token() else "absent"
    captures = "present" if captures_token() else "absent"
    print(f"Self-check OK: Python {sys.version.split()[0]}, NumPy {numpy.__version__}, "
          f"OpenCV {cv2.__version__}, PySide6 {PySide6.__version__}; {pyspin}; "
          f"{video}; {support_text()}; {updater.describe_build()}; "
          f"feedback token: {token}; "
          f"logs token: {logs}; captures token: {captures}")
    return 0


def update_now():
    """Check for, download and install a newer build without opening a window.

    The new build takes effect the next time the program starts.

    Args: None.
    Returns: 0 when up to date or updated, 1 on failure (the error is printed).
    """
    print(updater.describe_build())
    try:
        info = updater.check_for_update()
        if info is None:
            print("Already up to date.")
            return 0
        print(f"Downloading {info.label()} ({info.size / 1e6:.0f} MB)…")
        path = updater.install_update(updater.download_update(info))
    except updater.UpdateError as exc:
        print(f"Update failed: {exc}", file=sys.stderr)
        return 1
    print(f"Installed {info.label()} at {path}; start the program again to use it.")
    return 0


if __name__ == "__main__":
    cli()
