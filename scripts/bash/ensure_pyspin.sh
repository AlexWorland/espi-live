#!/usr/bin/env bash
set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
DEFAULT_PY_DIR='C:/Python312/PySpin'
PYTHON_CMD='py -3.12-64'
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The newest cp312 Windows wheel in the SDK 4.4 folder (a full path, so it works from any directory).
WHEEL_FILE="$(find "$REPO_ROOT/third_party/spinnaker-4.4" -maxdepth 1 -name 'spinnaker_python-*-cp312-cp312-win_amd64.whl' 2>/dev/null | sort | tail -n 1 || true)"
TARGET_PY_DIR="$DEFAULT_PY_DIR"
PUSHED=0

usage() {
    cat <<USAGE
Ensures the Spinnaker/PySpin environment is ready.

Usage: $SCRIPT_NAME [--dir PATH] [--python EXE] [--wheel FILE]

  --dir PATH      Directory to run from (default: $DEFAULT_PY_DIR when it exists)
  --python EXE    Python executable to run the pip commands (default: $PYTHON_CMD)
  --wheel FILE    PySpin wheel, absolute or relative to the directory (default: the bundled SDK 4.4 cp312 wheel)
  -h, --help      Show this help message and exit.
USAGE
}

err() {
    echo "[ERROR] $1" >&2
}

cleanup() {
    if [[ $PUSHED -eq 1 ]]; then
        popd >/dev/null || true
    fi
}
trap cleanup EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            shift || { err "Missing value for --dir"; exit 64; }
            TARGET_PY_DIR="$1"
            ;;
        --python)
            shift || { err "Missing value for --python"; exit 64; }
            PYTHON_CMD="$1"
            ;;
        --wheel)
            shift || { err "Missing value for --wheel"; exit 64; }
            WHEEL_FILE="$1"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "Unknown option: $1"
            echo "Run '$SCRIPT_NAME --help' for usage." >&2
            exit 64
            ;;
    esac
    shift
done

if [[ ! -d "$TARGET_PY_DIR" ]]; then
    echo "[INFO] $TARGET_PY_DIR does not exist; running from $PWD."
    TARGET_PY_DIR="$PWD"
fi

if pushd "$TARGET_PY_DIR" >/dev/null; then
    PUSHED=1
else
    err "Unable to enter directory: $TARGET_PY_DIR"
    exit 1
fi

echo "[INFO] Using python command: $PYTHON_CMD"

run_cmd() {
    echo
    printf '> %s\n' "$*"
    "$@"
}

# PYTHON_CMD may hold an option (py -3.12-64), so it is split on purpose.
# shellcheck disable=SC2086
run_cmd $PYTHON_CMD -m ensurepip
# The app's pinned packages, plus what the FLIR examples use.
# shellcheck disable=SC2086
run_cmd $PYTHON_CMD -m pip install --upgrade pip
# shellcheck disable=SC2086
run_cmd $PYTHON_CMD -m pip install -r "$REPO_ROOT/requirements.txt" matplotlib==3.11.2 Pillow==13.0.0

if [[ -z "$WHEEL_FILE" || ! -f "$WHEEL_FILE" ]]; then
    err "PySpin wheel not found: ${WHEEL_FILE:-$REPO_ROOT/third_party/spinnaker-4.4/spinnaker_python-*-cp312-cp312-win_amd64.whl}"
    exit 1
fi
# shellcheck disable=SC2086
run_cmd $PYTHON_CMD -m pip install "$WHEEL_FILE"

echo
echo "[SUCCESS] PySpin installation commands completed."
