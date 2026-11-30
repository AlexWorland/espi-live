#!/usr/bin/env bash
# Make this checkout run ESPI Live with a live FLIR camera on an Apple-silicon Mac.
#
# Nothing is installed system-wide by the Spinnaker SDK and no administrator
# password is needed: the SDK files come from the private espi-live-sdk
# repository (cloned into third_party/, git-ignored), and
# src/espi_live/spinnaker_runtime.py loads them before PySpin is imported.
#
# Steps (each is skipped when already done):
#   1. check macOS 14 or later on arm64
#   2. third_party/: clone espi-live-sdk without its LFS files, then fetch only
#      spinnaker-4.4/macos-arm64 (about 70 MB)
#   3. Homebrew: libomp, libusb and ffmpeg@6 (the Spinnaker libraries link them)
#   4. Python 3.12 (Homebrew python@3.12) and .venv made with it
#   5. pip: requirements.txt and FLIR's PySpin wheel
#   6. python -m espi_live --check, then a camera listing (no camera is opened)
#
# Usage: scripts/macos/setup_espi_live.sh [--recreate-venv]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SDK_REPO="https://github.com/AlexWorland/espi-live-sdk.git"
SDK_SUBDIR="spinnaker-4.4/macos-arm64"
WHEEL_NAME="spinnaker_python-4.4.0.246-cp312-cp312-macosx_14_0_arm64.whl"
BREW_PACKAGES=(libomp libusb ffmpeg@6)
RECREATE_VENV=0

usage() {
    cat <<USAGE
Sets up this checkout for live FLIR cameras on an Apple-silicon Mac.

Usage: $(basename "$0") [--recreate-venv]

  --recreate-venv   Move an existing .venv made with another Python aside
                    (to .venv.old-<version>) and make a Python 3.12 one.
  -h, --help        Show this help and exit.
USAGE
}

step() { printf '\n[..] %s\n' "$1"; }
ok() { printf '[ok] %s\n' "$1"; }
fail() { printf '[ERROR] %s\n' "$1" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --recreate-venv) RECREATE_VENV=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf "Unknown option: %s\nRun '%s --help' for usage.\n" "$1" "$(basename "$0")" >&2; exit 64 ;;
    esac
    shift
done

cd "$REPO_ROOT"

step "Checking the Mac"
[[ "$(uname -s)" == "Darwin" ]] || fail "This script is for macOS. On Windows use scripts/windows/SETUP AND START ESPI.bat."
[[ "$(uname -m)" == "arm64" ]] || fail "FLIR's macOS PySpin wheel is for Apple silicon (arm64) only; this Mac is $(uname -m)."
macos_major="$(sw_vers -productVersion | cut -d. -f1)"
(( macos_major >= 14 )) || fail "The PySpin wheel needs macOS 14 or later; this is $(sw_vers -productVersion)."
ok "macOS $(sw_vers -productVersion) on arm64"

step "Spinnaker SDK files (third_party/$SDK_SUBDIR)"
command -v git-lfs >/dev/null 2>&1 || git lfs version >/dev/null 2>&1 \
    || fail "Git LFS is missing: brew install git-lfs, then run this again."
if [[ ! -e third_party ]]; then
    echo "Cloning the private espi-live-sdk repository into third_party/ (without its large files)..."
    GIT_LFS_SKIP_SMUDGE=1 git clone "$SDK_REPO" third_party \
        || fail "Could not clone $SDK_REPO. It is private: sign in with an account that can read it (gh auth login) and run this again."
elif [[ "$(git -C third_party rev-parse --show-toplevel 2>/dev/null)" != "$(cd third_party && pwd -P)" ]] \
        || ! git -C third_party remote get-url origin 2>/dev/null | grep -q "espi-live-sdk"; then
    fail "third_party/ exists but is not a clone of espi-live-sdk; move it aside and run this again."
fi
# Later pulls in third_party/ fetch only the macOS files (LFS bandwidth is metered).
git -C third_party config --get lfs.fetchinclude >/dev/null \
    || git -C third_party config lfs.fetchinclude "$SDK_SUBDIR/**"
if [[ ! -d "third_party/$SDK_SUBDIR" ]]; then
    echo "third_party/ has no $SDK_SUBDIR yet; updating it..."
    GIT_LFS_SKIP_SMUDGE=1 git -C third_party pull --ff-only \
        || fail "Could not update third_party/ (git pull). Check it has no local changes."
fi
[[ -d "third_party/$SDK_SUBDIR" ]] || fail "third_party/ has no $SDK_SUBDIR folder even after updating."
git -C third_party lfs pull --include="$SDK_SUBDIR/**" \
    || fail "Could not fetch the SDK files with Git LFS."
ok "$(du -sh "third_party/$SDK_SUBDIR" | cut -f1) in third_party/$SDK_SUBDIR"

step "Homebrew libraries (${BREW_PACKAGES[*]})"
command -v brew >/dev/null 2>&1 || fail "Homebrew is missing: install it from https://brew.sh and run this again."
missing=()
for package in "${BREW_PACKAGES[@]}"; do
    brew list --versions "$package" >/dev/null 2>&1 || missing+=("$package")
done
if (( ${#missing[@]} )); then
    echo "Installing ${missing[*]} (ffmpeg@6 sits beside any newer ffmpeg; it does not replace it)..."
    brew install "${missing[@]}"
fi
ok "${BREW_PACKAGES[*]} installed"

step "Python 3.12 and .venv"
PYTHON312="$(command -v python3.12 || true)"
if [[ -z "$PYTHON312" ]]; then
    echo "Installing Python 3.12 (the only Python with a macOS PySpin 4.4 wheel that this app supports)..."
    brew install python@3.12
    PYTHON312="$(brew --prefix python@3.12)/bin/python3.12"
fi
if [[ -x .venv/bin/python ]]; then
    current="$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    if [[ "$current" != "3.12" ]]; then
        if (( RECREATE_VENV )); then
            aside=".venv.old-$current"
            [[ ! -e "$aside" ]] || fail "$aside already exists; move it away first."
            mv .venv "$aside"
            echo "Moved the Python $current .venv to $aside."
        else
            fail ".venv uses Python $current, but PySpin needs 3.12. Run again with --recreate-venv to move it aside (to .venv.old-$current) and make a 3.12 one."
        fi
    fi
fi
if [[ ! -x .venv/bin/python ]]; then
    "$PYTHON312" -m venv .venv
fi
ok ".venv: $(.venv/bin/python -V)"

step "Python packages and PySpin"
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
.venv/bin/python -m pip install --quiet --force-reinstall --no-deps "third_party/$SDK_SUBDIR/$WHEEL_NAME"
ok "requirements.txt and $WHEEL_NAME installed"

step "Checking"
PYTHONPATH=src .venv/bin/python -m espi_live --check
PYTHONPATH=src .venv/bin/python - <<'PY'
from espi_live import camera

camera.load_pyspin()
system = camera.acquire_system()
try:
    cameras = system.GetCameras()
    count = cameras.GetSize()
    cameras.Clear()
finally:
    camera.release_system()
print(f"[ok] Spinnaker {camera.spinnaker_version()}, {count} FLIR camera(s) connected")
PY

printf '\nDone. Start ESPI Live with ./run.sh (add --demo for synthetic video).\n'
