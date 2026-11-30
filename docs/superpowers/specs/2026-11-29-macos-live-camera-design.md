# Live FLIR camera on macOS, run from source

Date: 2026-11-29. Branch `feat/macos-support` (from `origin/main` 69aa7e0).

## Intent

Run ESPI Live from a source checkout on the user's own Apple-silicon Mac with a
live FLIR Blackfly over USB3, the same way the Windows camera PC does. Until now
the docs said this was impossible because "there is no macOS PySpin wheel"; in
fact FLIR's `Spinnaker-4.4.0.246.dmg` (already in the private
`espi-live-sdk` repo) contains `spinnaker_python-4.4.0.246-cp312-cp312-macosx_14_0_arm64.whl`
inside its `pyspin-312` sub-package, plus the runtime libraries.

## Goals

- One setup script that turns a fresh checkout on a Mac into a camera-capable
  one: SDK files, Homebrew libraries, a Python 3.12 `.venv`, PySpin, a check.
- No administrator password and nothing installed system-wide by the SDK.
- The camera works however the app is started (`./run.sh`, `python -m
  espi_live`, an IDE), as long as the checkout's `third_party/` holds the SDK.
- Docs stop saying macOS is demo-only.

## Non-goals

- A downloadable macOS app, or re-enabling the macOS CI/release build.
- NI DAQ outputs on macOS (NI has no macOS NI-DAQmx driver; the app already
  reports it as unavailable).
- Intel Macs (the wheel is arm64 only) and Pythons other than 3.12.

## Anti-goals

- Editing FLIR's binaries (install names, re-signing).
- Needing `sudo`, or changing shell profiles.
- Any change in behavior on Windows or Linux.
- Opening a camera during setup or tests (listing cameras is fine).

## Constraints found

- `_PySpin.cpython-312-darwin.so` links `/usr/local/lib/libSpinnaker.4.dylib`,
  `libSpinUpdate.4.dylib` and `libSpinVideo.4.dylib` by absolute path; those
  link the GenApi family by `@rpath`, Homebrew `libomp` and `libusb`, and
  `ffmpeg@6` (keg-only, `/opt/homebrew/opt/ffmpeg@6/lib`).
- USB3 cameras go through the GenTL producer `Spinnaker_GenTL.cti`, found via
  `SPINNAKER_GENTL64_CTI`. FLIR's installer sets that only in `~/.zprofile`
  (zsh); the user's shell is fish.
- The wheel needs NumPy >= 2 (the pin is 2.5.5) and macOS 14+.

## Approaches

1. **FLIR's installer** (`sudo installer -pkg`): libraries land where the wheel
   expects them, SpinView included; needs the admin password, system-wide.
2. **Unpack the DMG locally at setup time** into a git-ignored folder: no
   password, but every setup downloads the 310 MB DMG and runs hdiutil/pkgutil.
3. **Chosen by the user: a ready-to-use copy kept in the private
   `espi-live-sdk` repo**, like the Windows wheel already is. The files are
   taken unchanged from the DMG's payloads and committed under
   `spinnaker-4.4/macos-arm64/`; setup fetches only that folder through Git LFS.

## Design

**SDK repo (`espi-live-sdk`, pushed to its `main`)**: new
`spinnaker-4.4/macos-arm64/` holding
- `spinnaker_python-4.4.0.246-cp312-cp312-macosx_14_0_arm64.whl`
- `lib/`: `libSpinnaker`, `libSpinUpdate`, `libSpinVideo` (with their
  version symlinks) and the `*_clang140_v3_0.dylib` GenApi family
- `gentl/`: `Spinnaker_GenTL.cti`, `log4cpp.gentl.property`
- `.gitattributes` gains `*.dylib` and `*.cti` for LFS; README updated
  (macOS wheel exists; what the folder is; where it came from).

**Loading (`camera.py`)**: `load_pyspin()` first calls a new
`prepare_macos_runtime()` (no-op off macOS; built as `spinnaker_runtime.prepare()`).
After review: the copy is preferred, and a system install at
`/usr/local/lib/libSpinnaker.4.dylib` is the fallback when there is no copy, so an
older FLIR install never pairs with the 4.4 wheel. It finds
`third_party/spinnaker-4.4/macos-arm64` (override: `ESPI_SPINNAKER_DIR`),
loads its dylibs with `ctypes` (`RTLD_GLOBAL`) in dependency order so the
wheel's `/usr/local/lib/...` references resolve to the already-loaded copies,
and sets `SPINNAKER_GENTL64_CTI` and `GENICAM_GENTL64_PATH` to the copy's
`gentl/` unless already set. If the spike shows dyld does not reuse preloaded
images by install name, the fallback is `run.sh` exporting
`DYLD_LIBRARY_PATH` on macOS (then only `./run.sh` gets the camera, and the
docs say so). When PySpin still fails on macOS, the log names the setup script.

**Setup (`scripts/macos/setup_espi_live.sh`)**:
1. Check macOS 14+ and arm64.
2. `third_party/`: clone `espi-live-sdk` without LFS files if missing
   (`GIT_LFS_SKIP_SMUDGE=1`), then `git lfs pull --include="spinnaker-4.4/macos-arm64/**"`.
3. `brew install libomp libusb ffmpeg@6` for any that are missing.
4. `python3.12` (else `brew install python@3.12`); create `.venv` with it.
   An existing `.venv` on another Python stops the script with a message;
   `--recreate-venv` moves it aside to `.venv.old-<version>` first.
5. `pip install -r requirements.txt` and the wheel.
6. `python -m espi_live --check` and a camera listing (System, library
   version, camera count; no camera is opened).

**Other code**: `--check` reports where the Spinnaker runtime came from.
Nothing else platform-specific needs changing (capture already uses
AVFoundation; usbmux already uses `/var/run/usbmuxd`; NI DAQ already degrades).

**Docs**: README, `docs/development.md`, `docs/camera/spinnaker-pyspin.md`,
`user_guide.html` (the "no macOS PySpin wheel" lines), `AGENTS.md` (overview
line, scripts row, commands), CHANGELOG entry.

**Tests**: camera-free unit tests for `prepare_macos_runtime` (platform gate,
system-install skip, folder resolution and override, load order, env vars left
alone when set, missing folder) with `ctypes` mocked; the suite stays at 100%
line coverage.

## Verification (no camera attached)

Spike first: `ffmpeg@6` installed, a 3.12 venv, the wheel, and the preload from
the unpacked DMG: `import PySpin`, `System.GetInstance()`,
`GetLibraryVersion() == 4.4.0.246`, `GetCameras().GetSize()`, release. Then
the real setup script on this worktree, `--check`, the demo-mode start (it
must report no FLIR camera and offer demo), and the full test suite.
Live capture is left for the user to test with a camera.

## Left to the builder

Exact log/hint wording, the dylib load order (from `otool -L`), and the README
wording in the SDK repo.
