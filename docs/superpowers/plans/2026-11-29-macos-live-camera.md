# Live FLIR camera on macOS, run from source: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A source checkout on an Apple-silicon Mac opens a FLIR Blackfly over USB3 through the macOS PySpin wheel, with the SDK files coming from the private `espi-live-sdk` repo and no admin rights.

**Architecture:** `espi-live-sdk` gains `spinnaker-4.4/macos-arm64/` (files copied unchanged from `Spinnaker-4.4.0.246.dmg`). A new `spinnaker_runtime.py` preloads that copy's dylibs with `ctypes` and sets the GenTL variables before `camera.load_pyspin()` imports PySpin. `scripts/macos/setup_espi_live.sh` fetches the folder, installs Homebrew libraries, builds a Python 3.12 `.venv` and installs the wheel.

**Tech Stack:** Python 3.12, PySpin 4.4.0.246 (`cp312-macosx_14_0_arm64`), ctypes, Homebrew (`libomp`, `libusb`, `ffmpeg@6`), Git LFS, bash, unittest.

**Spec:** `docs/superpowers/specs/2026-11-29-macos-live-camera-design.md`

## Global Constraints

- macOS 14 or later, arm64 only; Python 3.12 only (the wheel's tag).
- No `sudo`, no shell-profile edits, no change to FLIR's files (copy them byte-for-byte).
- No behavior change on Windows or Linux: every new code path is gated on `sys.platform == "darwin"` (passed in as `platform` so Linux CI can test it).
- A system install (`/usr/local/lib/libSpinnaker.4.dylib` exists) is used only when there is no repo copy (changed after the final review: the copy matches the wheel exactly).
- Never open a camera in setup, tests or verification; listing cameras is allowed.
- No GUI imports in the new module; every function has an `Args: ... / Returns: ...` docstring.
- Defaults (8000 µs, 0 dB, 30 fps, recording) unchanged.
- The test suite keeps 100% line coverage (`scripts/run_tests.py`).
- Don't commit to espi-live unless the user asks; the SDK repo push is authorized ("copy persisted on private unshared github repo").

## Review Focus

1. `ffmpeg@6` (or `libomp`/`libusb`) not installed: the dylib load fails; expect an ImportError naming the library and `scripts/macos/setup_espi_live.sh`, and the app carries on in demo mode. Test in Task 2.
2. SDK cloned without its LFS files (pointer text instead of dylibs): expect an ImportError that says to run `git lfs pull --include="spinnaker-4.4/macos-arm64/**"`. Test in Task 2.
3. `SPINNAKER_GENTL64_CTI` already set (a zsh user who ran FLIR's script): leave it as it is. Test in Task 2.
4. Preparation runs twice (camera listing, then each engine's open): load once, same result. Test in Task 2.
5. An existing `.venv` on Python 3.14 (this Mac's dev venv): the setup script stops and says how to proceed, unless `--recreate-venv`. Checked in Task 3's run.

---

### Task 0: Spike (throwaway): does preloading satisfy the wheel's absolute paths?

**Files:** scratchpad only.

- [ ] **Step 1:** `brew install ffmpeg@6` (done), a Python 3.12 venv in the scratchpad, `pip install numpy==2.5.5` and the unpacked wheel.
- [ ] **Step 2:** In that venv, `ctypes.CDLL(..., RTLD_GLOBAL)` the unpacked DMG libraries in the order of Task 2's `LIBRARIES`, set `SPINNAKER_GENTL64_CTI`, `import PySpin`, `System.GetInstance()`, print `GetLibraryVersion()` and `GetCameras().GetSize()`, clear the list, `ReleaseInstance()`.
  Expected: version `4.4.0.246`, camera count `0`, clean exit.
- [ ] **Step 3:** If Step 2 fails to resolve `/usr/local/lib/...` or `@rpath/...`, repeat with `DYLD_LIBRARY_PATH` set instead of preloading. If only that works, Task 2 becomes "`run.sh` exports `DYLD_LIBRARY_PATH` and `GENICAM`/`SPINNAKER` variables on macOS", and the docs say only `./run.sh` gets the camera.

### Task 1: SDK repo folder `spinnaker-4.4/macos-arm64/`

**Files (in `espi-live-sdk`, cloned with `GIT_LFS_SKIP_SMUDGE=1` into `~/git-repos/espi-live/third_party`; the worktree's `third_party` is a symlink to it):**
- Create: `spinnaker-4.4/macos-arm64/spinnaker_python-4.4.0.246-cp312-cp312-macosx_14_0_arm64.whl`
- Create: `spinnaker-4.4/macos-arm64/lib/`: everything in the DMG's `libraries.pkg/Payload/usr/local/lib` (dylibs and their version symlinks)
- Create: `spinnaker-4.4/macos-arm64/gentl/`: `Spinnaker_GenTL.cti`, `log4cpp.gentl.property` from `gentl.pkg/Payload/usr/local/lib/spinnaker-gentl`
- Create: `spinnaker-4.4/macos-arm64/licenses/`: the wheel tarball's `licenses/`
- Modify: `.gitattributes` (add `*.dylib` and `*.cti` to LFS), `README.md` (macOS wheel exists; what the folder holds; source DMG)

**Interfaces:** Produces the folder layout `{whl, lib/, gentl/}` that Tasks 2 and 3 read.

- [ ] **Step 1:** Copy the files; `cmp` each against its DMG payload original. Expected: no differences.
- [ ] **Step 2:** `git add`, then `git lfs ls-files` lists every `.dylib`, `.cti` and `.whl` under `macos-arm64/`; symlinks stay plain git symlinks.
- [ ] **Step 3:** Commit "Spinnaker 4.4 macOS arm64 runtime and PySpin cp312 wheel, from the 4.4.0.246 dmg" and push to `main`. Expected: `gh api repos/AlexWorland/espi-live-sdk/contents/spinnaker-4.4/macos-arm64` lists the folder.

### Task 2: `spinnaker_runtime.py` and its hook in `load_pyspin`

**Files:**
- Create: `src/espi_live/spinnaker_runtime.py`
- Modify: `src/espi_live/camera.py:95-104` (`load_pyspin`)
- Modify: `src/espi_live/cli.py:138-142` (`self_check` reports the runtime)
- Test: `tests/test_spinnaker_runtime.py`, `tests/test_camera.py` (`LoadPySpinTests`), `tests/test_cli.py`

**Interfaces:**
- Produces: `SDK_SUBDIR = os.path.join("spinnaker-4.4", "macos-arm64")`; `SYSTEM_LIBRARY = "/usr/local/lib/libSpinnaker.4.dylib"`; `DIR_SETTING = "ESPI_SPINNAKER_DIR"`; `SETUP_SCRIPT = "scripts/macos/setup_espi_live.sh"`
- Produces: `LIBRARIES` tuple, load order: `libGCBase_clang140_v3_0.dylib`, `libLog_…`, `libMathParser_…`, `libNodeMapData_…`, `liblog4cpp_…`, `libXmlParser_…`, `libGenApi_…`, `libSpinnaker.4.dylib`, `libSpinUpdate.4.dylib`, `libSpinVideo.4.dylib`
- Produces: `sdk_dir(environ=None) -> str | None`: the override if set, else `<paths.PROJECT_ROOT>/third_party/<SDK_SUBDIR>`; None when that folder has no `lib/`.
- Produces: `prepare(platform=None, environ=None) -> str`: `""` off macOS; `"system"` when `SYSTEM_LIBRARY` exists; `"repo copy at <dir>"` after loading; raises `ImportError` (hint text below) when the folder is missing or a load fails. Idempotent: a second call returns the first result without loading again.
- Produces: `description() -> str`: the last `prepare()` result, `"not prepared"` before any.
- Consumes: `paths.PROJECT_ROOT`.

- [ ] **Step 1: Write the failing tests** (`tests/test_spinnaker_runtime.py`, `ctypes.CDLL` and `os.path` mocked, a temp folder for the SDK layout, module state reset in `setUp`):
  - `test_does_nothing_off_macos`: `prepare(platform="linux")` returns `""`, CDLL not called.
  - `test_system_install_wins`: `SYSTEM_LIBRARY` exists → `"system"`, CDLL not called, env untouched.
  - `test_loads_repo_copy_in_order`: CDLL called with `<dir>/lib/<name>` for each of `LIBRARIES`, in order, `mode=ctypes.RTLD_GLOBAL`; returns `"repo copy at <dir>"`.
  - `test_sets_gentl_variables`: env gets `SPINNAKER_GENTL64_CTI=<dir>/gentl/Spinnaker_GenTL.cti` and `GENICAM_GENTL64_PATH=<dir>/gentl`.
  - `test_keeps_existing_gentl_variables`: preset values are unchanged.
  - `test_override_folder`: `ESPI_SPINNAKER_DIR` wins over `PROJECT_ROOT`.
  - `test_missing_folder_names_setup_script`: ImportError message contains `SETUP_SCRIPT`.
  - `test_failed_load_names_library_and_script`: CDLL raises `OSError("Library not loaded: /opt/homebrew/opt/ffmpeg@6/lib/libavcodec.60.dylib")` → ImportError contains `libSpinVideo.4.dylib`, the OSError text and `SETUP_SCRIPT`.
  - `test_lfs_pointer_says_lfs_pull`: a `lib/` file starting `version https://git-lfs` → ImportError contains `git lfs pull --include="spinnaker-4.4/macos-arm64/**"`.
  - `test_second_call_reuses_result`: two calls, CDLL called `len(LIBRARIES)` times total.
  - `test_description_before_and_after`: `"not prepared"`, then the `prepare` result.
  - In `tests/test_camera.py`: `test_prepares_runtime_before_import` (`spinnaker_runtime.prepare` called before `import_module("PySpin")`) and `test_runtime_failure_is_import_error`.
  - In `tests/test_cli.py`: the self-check line contains `Spinnaker runtime: ` plus `description()` on macOS, and no `Spinnaker runtime` part when `description()` is `""`.
- [ ] **Step 2:** `PYTHONPATH=src:tests ~/espi_live/.venv/bin/python -m unittest tests.test_spinnaker_runtime tests.test_camera tests.test_cli`. Expected: FAIL (no module `espi_live.spinnaker_runtime`).
- [ ] **Step 3:** Implement the module (handles kept in a module list so they stay loaded; LFS pointer check reads the first 24 bytes of the first library before loading). Hint copy: `"FLIR camera support on macOS needs the Spinnaker files: run scripts/macos/setup_espi_live.sh"` (+ the specific reason). `load_pyspin()` calls `spinnaker_runtime.prepare()` inside its `if PySpin is None:` block. `self_check` appends `; Spinnaker runtime: {description()}` after the PySpin part, only when `description()` is not `""` (so Windows/Linux output is unchanged).
- [ ] **Step 4:** Same command. Expected: PASS. `python -m py_compile src/espi_live/spinnaker_runtime.py src/espi_live/camera.py src/espi_live/cli.py` exits 0.

### Task 3: `scripts/macos/setup_espi_live.sh`

**Files:**
- Create: `scripts/macos/setup_espi_live.sh` (executable, `set -euo pipefail`, `--recreate-venv`, `--help`)
- Modify: `run.sh` only if Task 0 needed the DYLD fallback.

**Interfaces:** Consumes Task 1's layout and Task 2's `SDK_SUBDIR`. Produces `<repo>/.venv` (3.12) with `requirements.txt` and the wheel.

- [ ] **Step 1:** Write it: the six steps of the spec's Setup section, each printing `[ok]`/`[..]` lines; the final listing is `.venv/bin/python -c` that `import espi_live.camera`, `load_pyspin()`, `acquire_system()`, prints the library version and `GetCameras().GetSize()`, clears and releases (no camera opened).
- [ ] **Step 2:** `bash -n scripts/macos/setup_espi_live.sh` exits 0; `--help` prints usage.
- [ ] **Step 3:** Run it in the worktree (no `.venv` there). Expected: ends with `Spinnaker 4.4.0.246, 0 FLIR camera(s)` and `Self-check OK: … PySpin …; Spinnaker runtime: repo copy at …`.
- [ ] **Step 4:** Point it at a folder with a 3.14 `.venv` (a scratch copy). Expected: stops with the `--recreate-venv` message, nothing changed.

### Task 4: Docs

**Files:** `README.md`, `docs/development.md`, `docs/camera/spinnaker-pyspin.md`, `src/espi_live/user_guide.html`, `AGENTS.md` (overview line, `scripts/` row, Commands, architecture row for `spinnaker_runtime.py`), `CHANGELOG.md`.

- [ ] **Step 1:** Replace every "no macOS PySpin wheel"/"demo only on macOS" statement for source runs (`rg -n -i "no macos pyspin|macos.*demo" README.md docs src AGENTS.md`); keep "the macOS app download is demo-only/not published" where it describes releases.
- [ ] **Step 2:** `tests/test_guide.py` and the full suite pass (guide anchors/content).

### Task 5: Verify

- [ ] **Step 1:** `.venv/bin/python scripts/run_tests.py` in the worktree (Python 3.12, with `coverage` installed). Expected: all tests pass, 100% line coverage. Any failure also present on `origin/main` is reported, with output, not hidden.
- [ ] **Step 2:** `./run.sh --check` → `Self-check OK` with PySpin and the repo-copy runtime.
- [ ] **Step 3:** `QT_QPA_PLATFORM=offscreen ./run.sh` with no camera, ~10 s: the log lists 0 FLIR cameras without a PySpin error and offers or starts demo mode.
- [ ] **Step 4:** Leave the live-camera test to the user (plug in, `./run.sh`).
