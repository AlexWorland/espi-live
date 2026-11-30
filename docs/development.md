# Development and maintenance

The details the [README](../README.md) leaves out: running from source, tests, headless and scripted runs, the remote-control API, releases and updates, the program's GitHub integrations and their secrets, and the full repository layout. How to use the viewer itself is in the [user guide](../src/espi_live/user_guide.html) (**Help > User Guide**, or **F1** in the app). Contributor and agent rules are in [AGENTS.md](../AGENTS.md).

- [Running from source](#running-from-source)
- [Tests](#tests)
- [Headless runs](#headless-runs)
- [Remote control from the terminal](#remote-control-from-the-terminal)
- [Releases](#releases)
- [Automatic updates](#automatic-updates)
- [Feature requests](#feature-requests)
- [Logs and automatic error reports](#logs-and-automatic-error-reports)
- [Open in Codex](#open-in-codex)
- [Repository secrets](#repository-secrets)
- [Repository layout](#repository-layout)
- [Other variants](#other-variants)

## Running from source

From a checkout: `PYTHONPATH=src python -m espi_live [--demo]` (on Windows, `set PYTHONPATH=src` first). Run it with an interpreter that has the packages in `requirements.txt` (OpenCV, NumPy, PySide6); the camera runtime also needs PySpin (Spinnaker SDK 4.4) in a Python 3.12 x64, the newest Python FLIR builds a Windows PySpin wheel for. PySide6 is required; without it the app exits with a message.

The FLIR Spinnaker SDK (installers, PySpin wheels, docs and official Examples) is not part of this public repository. Lab members with access clone the private SDK repository into `third_party/`, where the scripts and docs expect it: `git clone git@github.com:AlexWorland/espi-live-sdk.git third_party`.

### Mac setup

An Apple-silicon Mac (macOS 14 or later) runs the camera path from source with Python 3.12, like the camera PC. Run `scripts/macos/setup_espi_live.sh` once from the checkout, then `./run.sh`. The script needs Homebrew, Git LFS and read access to the private SDK repository, and no administrator password. It:

1. clones `espi-live-sdk` into `third_party/` without its large files (a `third_party/` that is not its own `espi-live-sdk` clone stops it), sets `lfs.fetchinclude` there so later pulls fetch only the macOS files, then fetches `spinnaker-4.4/macos-arm64` (about 70 MB): FLIR's `cp312-macosx_14_0_arm64` PySpin wheel, the Spinnaker libraries and the GenTL producer, copied unchanged from `Spinnaker-4.4.0.246.dmg`;
2. installs `libomp`, `libusb` and `ffmpeg@6` with Homebrew (the Spinnaker libraries link them; `ffmpeg@6` sits beside a newer `ffmpeg`);
3. makes `.venv` with Python 3.12 (Homebrew `python@3.12`) and installs `requirements.txt` and the wheel. A `.venv` made with another Python stops it; `--recreate-venv` moves that one aside to `.venv.old-<version>`;
4. runs `--check` and lists the FLIR cameras without opening one.

FLIR's installer is not used. The wheel looks for the Spinnaker libraries in `/usr/local/lib`; `spinnaker_runtime.py` loads the copy in `third_party/` first (and sets `SPINNAKER_GENTL64_CTI`), so PySpin imports however the app is started. `ESPI_SPINNAKER_DIR` points it at another copy; a FLIR install in `/usr/local/lib` is used only when there is no copy, since the copy is exactly the SDK the wheel was built for. A Python without PySpin (the 3.14 dev `.venv`, say) is told it needs the 3.12 `.venv`. `--check` names the source (`Spinnaker runtime: repo copy at …`). Intel Macs are not supported (the wheel is arm64 only), and the NI DAQ outputs are not available on macOS (NI has no macOS NI-DAQmx driver).

For camera-free work any Python with `requirements.txt` will do (the long-standing Mac `.venv` is 3.14), but PySpin needs 3.12.

### Camera-PC setup

Double-click `scripts/windows/SETUP AND START ESPI.bat`. It first looks for Python 3.12 x64 (in the usual install folders and through the `py` launcher). When it is missing, it lists the Pythons the PC has and installs 3.12 by itself for the current user, without administrator rights: with winget when it is available, otherwise by downloading python.org's 3.12.10 installer, checking its SHA-256 and running it silently. Only if both fail does it ask you to install Python yourself, and it opens the download page. It then checks OpenCV, NumPy, PySide6, pyLabLib and nidaqmx (for the NI DAQ outputs) against the versions pinned in `requirements.txt`, plus PySpin and the FLIR Spinnaker SDK 4.4, and asks before installing any of those. After it installs or repairs a dependency, close any installers and run the same file once more; a clean validation run launches the app. The individual helpers (`install_spinnaker_sdk.bat`, `install_pyspin.bat`, `run_pyspin_example.bat`) remain for troubleshooting. Point VS Code at the Python 3.12 interpreter that contains PySpin.

Python 3.12 is the newest Python with a Windows PySpin wheel (Spinnaker 4.4 supports 3.10 and 3.12), and the PySpin wheel must match the installed Spinnaker SDK. So a camera PC that ran SDK 4.2 needs the SDK 4.4 installer (the setup offers it when PySpin does not import). The SDK files live in `third_party/spinnaker-4.4/`: the Windows installer (`SpinnakerSDK_FULL_<version>_x64.exe`, or a `.zip` holding it) and the `spinnaker_python-<version>-cp312-cp312-win_amd64.whl` wheel.

### Windows notes

The app temporarily requests 1 ms timer resolution while running so demo pacing tracks the requested FPS; this can increase power use.

## Tests

`python -m espi_live --check` loads everything without opening a window; `python -m unittest discover -s tests` runs the camera-free tests (both with `PYTHONPATH=src`). `python scripts/run_tests.py` runs the same tests in parallel, one worker process per CPU core (about 3x faster), and applies the coverage gate below (`--no-coverage` skips it, `-j N` sets the worker count). For line coverage (kept at 100%), `pip install coverage`, then `QT_QPA_PLATFORM=offscreen python -m coverage run -m unittest discover -s tests` and `python -m coverage report`.

The normal suite includes updater integration tests with real Qt widgets, background workers, loopback HTTP and temporary installations. To also test native self-replacement, install `pyinstaller` and `certifi`, then run `PYTHONPATH=src QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests/e2e -v`. This builds two disposable PyInstaller copies and tests startup and periodic discovery, manual checking, deferred restart and `--update`, including a healthy demo stream after restart and old-build cleanup. It uses no camera, SDK, GitHub credentials or external service; the only HTTP traffic is to a local fixture. The test-only launcher scripts supply build metadata, isolate settings and drive the real app; they are never included in release builds. Set `ESPI_TEST_ARTIFACTS` to a folder to retain process events and logs. The **Update end-to-end tests** workflow runs both the updater integration tests and the native tests on Windows for pull requests and as a release build gate. These tests cover native update mechanics, not camera-driver behavior or GitHub availability.

## Headless runs

Headless batch run (no window, no Qt): `PYTHONPATH=src python -m espi_live --headless --config run.json --duration 600 --record` opens the cameras, applies the settings in `run.json`, records an AVI per camera (`--record`), optionally saves a PNG every `--save-interval` seconds, stops after `--duration` seconds (or on Ctrl+C / SIGTERM, finishing the recordings), then copies the run's recordings and frames to the private captures repository the viewer's scheduled uploads use. Uploads need the captures token in `ESPI_CAPTURES_TOKEN` (or `captures-token.txt` beside the program); `--no-upload` keeps everything in `output/`. Files over their size budget are shrunk in a copy before upload (stills 3 MB, clips 20 MB; `upload_still_mb`/`upload_clip_mb`); the full-size files stay in `output/`. `--demo` works headless and never uploads. The config keys are listed at the top of `src/espi_live/headless.py`; for example `{"settings": {"mode": "Previous", "average": 4}, "save_interval_s": 60}`. Exit codes: 0 done, 1 a camera failed, 2 no camera, 3 an upload failed.

`"frame_buffer"` (`auto`, `4GB`, `2GB`, `1GB` or `512MB`) sets each FLIR camera's frame queue. **The `"daq"` config block** drives the NI DAQ in a batch run: `{"daq": {"device": "Dev1", "settings": {"piezo_on": true, …DaqSettings fields…}}}` connects, applies the settings with the outputs off, then switches them on; with `piezo_on` every assigned piezo driver runs its 0–9.5 V triangle at the frequency the frame rate needs, and while the run lasts `tick` keeps it there with no window. Old configs' `"arm"` and `"tune"` keys and retired piezo settings (`piezo_mode`, `piezo_bottom_v`, …) are ignored with a warning; a block the DAQ refuses stops the run with its reason.

**Scripted control** (`--headless --control`): instead of running to a timer, the process reads one JSON command per line on stdin and replies with one JSON line on stdout (log text goes to stderr), so a test or script can connect and apply settings to the NI DAQ, switch the piezos on or off (`piezo`), set the shared frame rate (`set_rate`), follow it (`daq_follow`), change camera settings, save frames and read back `status` (the piezos and the frame buffers included), with no window. Example: `echo '{"cmd":"daq_connect","device":"Simulated"}' | PYTHONPATH=src python -m espi_live --headless --demo --control`. The commands are listed at the top of `src/espi_live/headless_control.py`, and the `"daq"` block works there too. `--daq-checklist-done` is still accepted and does nothing (the safety checklist was removed). Closing stdin, Ctrl+C or `quit` sets every output to 0 V and stops the cameras. A control run starts even without a camera and never uploads.

## Remote control from the terminal

While the Qt app runs it serves a small control API on `http://127.0.0.1:8364/`, bound to the loopback interface only so nothing outside the machine can reach it (if that port is busy it tries the next few). The API describes itself: `GET /` lists every endpoint, every setting with its type, valid choices and range, and every command — which is also what an LLM agent needs to drive the app unaided. A terminal client is built in:

```sh
PYTHONPATH=src python -m espi_live control status                 # app + every camera at a glance
PYTHONPATH=src python -m espi_live control cameras                # the camera list
PYTHONPATH=src python -m espi_live control get                    # all settings of the displayed camera
PYTHONPATH=src python -m espi_live control get exposure_us mode   # named settings
PYTHONPATH=src python -m espi_live control set exposure_us=5000 mode=Reference average=8
PYTHONPATH=src python -m espi_live control set record=true --camera 12345678   # pick a camera by serial
PYTHONPATH=src python -m espi_live control run reference          # capture a reference frame
PYTHONPATH=src python -m espi_live control run save title=Band notes="before pump"
PYTHONPATH=src python -m espi_live control log --lines 100        # the run log's tail
PYTHONPATH=src python -m espi_live control acquisition            # shared rate, Match rate, frame buffers, each camera's rates
PYTHONPATH=src python -m espi_live control acquisition rate 13    # every FLIR and dummy-mode camera at 13 fps
PYTHONPATH=src python -m espi_live control acquisition match      # measure and set the rate processing keeps up with
PYTHONPATH=src python -m espi_live control acquisition buffer 2GB # each FLIR camera's frame queue (auto, 4GB, 2GB, 1GB, 512MB)
PYTHONPATH=src python -m espi_live control daq piezo on           # both piezos' 0-9.5 V triangles at the frame rate's frequency
```

The client's subcommands are `status`, `cameras`, `get`, `set`, `run`, `log`, `daq`, `acquisition` and `update`. `control update` shows the update state; `control update check|download|install|restart` checks for, downloads, or installs a newer build and restarts into it, refused while a recording runs; `GET /update` and `POST /update` do the same over HTTP.

The same requests work with any HTTP client (`curl -d '{"exposure_us": 5000}' http://127.0.0.1:8364/settings`), and `--json` prints raw JSON for scripts. `GET /acquisition` and `POST /acquisition` (`{"action": "rate", "fps": 13}`, `{"action": "match"}`, `{"action": "buffer", "size": "2GB"}`) report and set the shared frame rate and the frame buffers; `fps` set on a FLIR or dummy-mode camera through `/settings` goes to all of them. `POST /daq` runs `scan`, `connect`, `apply`, `zero`, `self_test` and `piezo` (`{"action": "piezo", "on": true}`), and `GET /daq` reports the piezos. Commands: `save` (with optional `title`/`notes`; the frozen frame when the display is frozen), `reference`, `reset_previous`, `reset_average`, `switch_live`, `display`, `processing_on` and `processing_off`; `--camera` picks the target by index, serial or label (default: the displayed camera). Settings changes apply through the running engines — the window's controls follow along, and the change is persisted to the camera's profile like a hand-made one — and camera values are clamped to the device's reported limits, other values to the controls' ranges (`applied` in the reply shows what was actually used).

The port is written to `output/control.json`, and the client reads it (falling back to scanning the default ports); pass `--port` to override, or start the app with `--control-port N` to fix the port or `--no-control` to turn the server off. With several app instances running, the file tracks the most recent one — pass `--port` to address a specific instance. There is no authentication: anything on the same computer can change the app, so don't forward the port across machines. For scripted control of a windowless run, use `--headless --control` instead (see [Headless runs](#headless-runs)).

## Releases

Download the newest build from **https://github.com/AlexWorland/espi-live/releases/latest**; no GitHub account is needed. The Windows archive holds an `espi-live` folder: run `espi-live.exe` inside it, and keep the folder together, because the program loads its libraries from the `_internal-N` folder beside it (N is the build number). Nothing is unpacked at startup, unlike the single-file builds up to build 6, which extracted everything to a temporary folder on every start.

Releases are started by hand, so several merges can pile up and go out as one release. Merging into `main` only updates the **draft release** (on **Releases**), which previews the next one.

1. After every merge into `main`, `.github/workflows/release-drafter.yml` rewrites the draft release with release-drafter: the pull requests merged since the last release become the draft's notes, and their labels pick the next version tag (`vX.Y.Z`): `enhancement` raises the minor version, `major` the major version, anything else the patch version; `skip-changelog` leaves a pull request out. Label a pull request before merging it. Nothing is built or released.
2. When the merged changes are ready to ship, open **Actions > Release > Run workflow**, pick `main` and run it. It runs the test suite on Linux, builds the self-contained PyInstaller binary for Windows, and creates the release with the binary attached and GitHub's generated release notes (every pull request merged since the previous release, grouped by `.github/release.yml` with the same labels as the drafter), below anything typed into **Notes**. Installed copies are offered it at once. If a test fails or line coverage of `src/espi_live/` is below 100%, or the build fails, nothing is released; fix it and run the workflow again.
3. The release is tagged with a version: the one typed into **Version** (`vX.Y.Z`), or else the version the draft proposes, or else the next patch version after the newest release; a version whose tag already exists is skipped. After a full release the draft is refreshed to propose the next version.

Untick **Publish** to only test and build a branch ("Use workflow from"): the archives stay on the run's page as artifacts and nothing is released. When the branch is not `main` or **Pre-release** is ticked, the release is a pre-release tagged `vX.Y.Z-pre.N` (N is the build number), which installed copies are not offered and which leaves `vX.Y.Z` for the real release.

**Quick release** is the same build, smoke test and packaging without the test suite, the coverage gate and the update tests, so a build is out in minutes. It runs only by hand, from **Actions > Quick release > Run workflow** on any branch; merges into `main` do not start it. It publishes as **Release** does: from any branch it makes a full release tagged `vX.Y.Z` (the draft's version, else the next patch), marked latest, so **installed copies are offered it**, and it refreshes the draft afterwards. A hand-started run can tick **Pre-release** to publish a `vX.Y.Z-dev.N` pre-release instead, which installed copies are not offered, or untick **Publish** to only build. Because it skips the tests, use it for builds you want in the lab quickly and run **Release** from `main` for a tested one. The two workflows share one build-number sequence and one concurrency group (see below).

Publishing the draft by hand (**Releases** > the draft > **Edit** > **Publish release**) also works: it creates the tag on `main` and starts the same workflow, which turns the release back into a draft while it works and publishes it again with the binaries attached (tick **Set as a pre-release** for a test build that installed copies are not offered). If that build fails the release stays a draft: delete its tag (`git push origin --delete vX.Y.Z`), fix the problem and publish again.

| File | Camera support |
|------|----------------|
| `espi-live-windows-x64.zip` | PySpin 4.4 bundled (Python 3.12 build) |

Only the Windows build is made: the Linux and macOS builds (and their native update tests) are disabled because those platforms are not functional yet. Restore them from git history when they are.

Output goes to `output/` next to the executable, inside the `espi-live` folder. The release binary is checked for startup and module loading (`--help`, `--check`), and separate two-build tests exercise the native updater on Windows. The bundled camera path has not been exercised against a real camera. The release workflow checks out the private SDK repository with a read-only deploy key (the `SDK_DEPLOY_KEY` secret); without it, the build fails.

### Automatic updates

Prebuilt copies update themselves to the newest full release (pre-releases are skipped). The Qt interface checks GitHub in the background at startup and again about every three hours (a little earlier or later, so many cameras do not ask at the same moment). A check waits while a recording or a frame save is in progress, and a failed check is only written to the log. When a newer build exists, a blue **Install update** button appears in the status bar (the versions are in its tooltip, and the log notes the build); the status bar mentions it once, and later checks that find the same build leave the button as it is. Clicking it downloads the build while measurement continues, verifies its SHA-256, then the button reads **Restart to update**: the app finishes any recording, releases the camera, swaps in the new build and starts it with the same options. Choosing not to restart installs it when you close the app. The **Check for updates** button in the status bar (the circular-arrow icon, or **Help > Check for updates…**) checks on demand and reports the result in a dialog; it is greyed out while a check runs, and the blue button takes its place once a newer build is found. **Help > About** shows the release version and build number, and the main window's title carries the version too (for example `ESPI live v0.10.0 — BFS-U3-63S4M`; a source checkout shows `dev`).

- The first start after an update shows a **What's new** window with the notes from the GitHub Releases page for every full release the update moved past (newest first, each with a link to its release page). The download and platform notes every release repeats are left out. The notes are fetched with the update check and saved beside the program, so the window needs no network and appears once, also after `espi-live --update`.
- `espi-live --update` updates without opening a window; `--version` prints the version and build; `--no-update-check` skips the startup check, the later checks, and the startup download of the source code (see [Open in Codex](#open-in-codex)).
- The program's folder must be writable: the new build is unpacked there, its `_internal-N` folder is moved in beside the running build's, and the executable is swapped, the running one being kept as `espi-live.exe.old` (Windows cannot overwrite or delete a running program or the libraries it has loaded). When the new build starts it deletes the old executable and then the old `_internal-N` folder by itself; while the old build is still closing it retries in the background for about a minute, and anything still in use then goes at the next start. `output/` and the token files are never touched, and the log lists what was removed.
- Copies that are a single file (build 6 and earlier) cannot update themselves to the folder layout: their check reports `build N has no espi-live-windows-x64.zip` (or the Linux archive). Download a current release once by hand and unpack it where the old copy is. When the new build starts, it deletes an old single-file `espi-live.exe` (`espi-live` on Linux) in the folder above its own folder or the one above that (where Windows' **Extract all** puts it), with that copy's update leftovers. It deletes only files it recognizes as single-file builds of ESPI live, and the old copy's `output/` folder (recordings, frames, logs) stays where it is.
- The version is the release's tag (`vX.Y.Z`, or `vX.Y.Z-pre.N` for a pre-release), which the Release workflow's `version` job picks and bakes into the build; it is for people to read. Builds are ordered by the build number, which the `version` job of both **Release** and **Quick release** picks: the workflow run number, or one above the newest build any published release holds when that is higher (each workflow counts its own runs, so the run number alone would let a build rank below one already installed). A copy therefore never "updates" to an older build. Running from source never updates itself; use `git pull`.
- The repository is public, so installed copies read releases without a token. The optional `UPDATE_TOKEN` repository secret (a fine-grained token with **Contents: read-only**) is baked in when set and only raises GitHub's API rate limit; `update-token.txt` beside the program or the `ESPI_UPDATE_TOKEN` environment variable overrides it.

### Feature requests

The **Request feature** button in the status bar (the light-bulb icon; also **Help > Request a feature…**) asks for a title, an optional description and an optional name, then files a GitHub issue labelled `feature-request` and `enrich` in this repository in the background. The issue includes the build, platform and video source (camera or dummy mode). **Submit** files it from the app. When it is sent, a dialog says the request was submitted; if sending fails, you can edit and retry. The description is optional: leave it blank and the request is written from the title, or write one and that text is kept and expanded.

- The `enrich` label starts `.github/workflows/enrich-feature-request.yml`, which asks GitHub Copilot (through `actions/ai-inference`) for a structured spec (summary, motivation, proposed behavior, acceptance criteria, open questions) and appends it below the original text. The label is then replaced with `enriched`. Maintainers can add `enrich` to any issue by hand to get the same result. The system prompt is `.github/prompts/enrich-feature-request.txt`.
- Builds file issues with a token from the `FEEDBACK_TOKEN` repository secret: a fine-grained personal access token limited to this repository with **Issues: read and write** only. The release build stops if that secret is empty, so a published binary always contains it (`--check` says `feedback token: present` and never prints the token). It is separate from `UPDATE_TOKEN`, so it can be revoked without breaking updates; anyone can extract it from a public binary, so the worst case is unwanted issues (and, through the `enrich` label, Copilot runs on them). `feedback-token.txt` beside the program or the `ESPI_FEEDBACK_TOKEN` environment variable overrides it. A copy without a token cannot file the request and says so.
- Enrichment needs the `COPILOT_PAT` repository secret: a fine-grained personal access token from an account with a Copilot plan, with the **Copilot Requests** permission. Without it, the workflow comments on the issue that enrichment is not configured.

### Logs and automatic error reports

The run log is `output/logs/espi_<timestamp>.log` (the newest 50 run logs and any older active runs are kept; inactive older logs and their crash files are deleted at the next start). Every line reads `HH:MM:SS LEVEL [thread] message`, and the first lines record the build and commit time, the platform, the loaded library versions (Python, NumPy, OpenCV, PySide6, PySpin/Spinnaker), the front end and the log level. `--log-level {debug,info,warning}` or the `ESPI_LOG_LEVEL` environment variable raises the detail level (`debug` adds camera node writes, settings changes and frame timing). **Help > Open log folder** opens the folder in the file manager. When the program dies in native code (a crash inside PySpin, OpenCV or the GL driver), `faulthandler` writes `espi_<timestamp>.crash`, which the next start reports, appends to that run's log and deletes (the report includes the sanitized crash stack; the previous run's log is not attached to the public report, but it reaches the private logs repository, see below); a UI stall longer than about 10 seconds dumps every thread's stack into the log while the program keeps running.

For intermittent blur or reduced detail lasting a few seconds, the log also records its likely cause: `Frame gap` (no good frame for much longer than the frame interval), `Incomplete-frame burst`, `Camera stream counters rose` (frames the camera link lost), and `Sharpness drop` / `Sharpness recovered` for both the camera frame and the displayed frame, each with the settings in force. If only the displayed frame loses sharpness, a temporal filter (noise reduction or averaging) or smoothing is responsible; if neither does, look at the `Display:` lines (`--log-level debug`) for the size the image is drawn at. Update checks, source-copy downloads and error-report sends log when they start and finish, so they can be matched to an episode.

Unexpected errors — an uncaught exception on any thread, an engine or recorder failure, a Qt critical message, or the crash file of the previous run — are saved to `output/logs/pending_reports/` and sent automatically as GitHub issues labelled `auto-error`. Each error gets a deterministic ID (`ESPI-ERR-v1-…`, computed from the exception type and the code path it crossed, printed in the issue title and body), so the same bug is reported once no matter which machine, install path or run hit it: an existing issue gets one "seen again" comment per build, an issue closed as fixed and hit again in a newer build is reopened, and wontfix issues stay quiet. Reports are public, so they are scrubbed: no home folder, user or host name, camera serial number, saved file name, e-mail address or token-like string survives, and the body carries the build, platform, library versions, the scrubbed last log lines and the traceback. Expected conditions (no camera, camera busy, network failures, a full disk) are only logged, never reported.

- Release builds report by default; source checkouts don't, unless `ESPI_ERROR_REPORTS=1` is set. `--no-error-reports`, `ESPI_ERROR_REPORTS=0` or unticking **Help > Send error reports automatically** turns reporting off, and the log says how the first time a report is sent. Copies without the feedback token offer a **Report in browser…** link instead of filing silently.
- Run logs are uploaded silently to the **private** repository `AlexWorland/espi-live-logs` (`log_uploads.py`), so a problem can be investigated from the user's history without asking them for logs. Each run's log lands at `logs/<YYYY-MM-DD>/<HHMMSS>-<machine>.log` (the run's start time; `<machine>` is a random ID kept in `output/logs/machine-id.txt`, so one PC can be followed without its host name). A pass runs at startup (earlier runs that were never sent or grew since, such as a run that crashed) and every 15 minutes (the current run, updated in place); `output/logs/log_uploads.json` records what was sent. Logs go through the same scrubbing as error reports, plus every camera serial number this PC has seen (`output/logs/known-serials.json`) and camera labels such as `Model (12345678)`, and are capped at 5 MB (the start and the newest part). The first pass waits until the cameras are open. Uploads have no switch (the error-report switches do not affect them); failures are logged at DEBUG and never shown or reported. Builds embed the `LOGS_TOKEN` secret, a fine-grained token with only **Contents: read & write** on that one repository (`ESPI_LOGS_TOKEN` or `logs-token.txt` beside the program overrides it); without it the build only warns and the copy does not upload. `--check` says whether the token is present.
- While a real camera (FLIR or a supported capture adapter, never demo, never an iPhone) is processing, the program silently uploads scheduled captures to the **private** repository `AlexWorland/espi-live-captures` (`capture_uploads.py`, `snapshots.py`): per camera a raw and a processed still every 30 minutes and a raw and a processed 5 s clip every 6 hours, as `captures/<YYYY-MM-DD>/<HHMMSS>-<machine>-<camera>-<raw|processed>.<png|avi>` plus a `.json` sidecar with the processing and camera settings (no serial numbers anywhere in names or sidecars). Captures wait in `output/captures/pending/` until uploaded (queue capped at 200 MB; `schedule.json` keeps the schedule and the daily budget: 60 MB a day per PC, 30 MB of it reserved for clips; files over 3 MB (stills) or 7 MB (clips) are downscaled). A clip is skipped while you are recording or when fewer than 2 processed frames a second are published. Uploads have no switch and failures are logged at DEBUG only. Builds embed the `CAPTURES_TOKEN` secret, a fine-grained token with only **Contents: read & write** on that one repository (`ESPI_CAPTURES_TOKEN` or `captures-token.txt` beside the program overrides it); images cannot be scrubbed, so that token can read every upload. Without it the build only warns and the copy does not upload. `--check` says whether the token is present.
- Create the `auto-error` label in the repository before enabling automatic reports. Automatic reports are added to the **ESPI Live roadmap** project by `.github/workflows/add-error-to-project.yml`, which needs the `PROJECT_PAT` repository secret (a token with **projects: write** for this repository; the app's issue token cannot reach projects).

### Open in Codex

Prebuilt copies keep the source code they were built from in `espi-live-source/` next to the program (next to the `.app` on macOS). At startup the program checks that the folder holds its own build's commit and, if not, downloads it from GitHub in the background (about 300 KB); `.espi/download.zip` inside it keeps the original download. After an update the folder is replaced with the new build's source, unless it holds changes that were never sent, which are kept.

The **Open in Codex** button in the status bar (the `</>` icon; also **Help > Ask Codex about the source code…**) opens OpenAI's Codex command-line tool (the `codex` command) in a new terminal window in that folder, so anyone curious about how ESPI live works can ask questions that are answered from the real code. It reads **Getting source…** while the source downloads first. The first time, a dialog explains what happens and links to the Codex install page. If the `codex` command is not found (on `PATH`, or in the usual Homebrew/npm folders on macOS and Linux), a dialog says so and links to the install page; Codex is opened through the terminal on Windows (`cmd`), macOS (Terminal.app) and Linux (the first of `x-terminal-emulator`, `gnome-terminal`, `konsole`, `xfce4-terminal`, `xterm`). The Codex app is not used: its `codex://` link needs the app registered on the computer, and Windows then shows its own "Get an app to open this 'codex' link" box instead of reporting failure.

- Before opening, the program writes `AGENTS.override.md` into the folder; Codex reads it instead of `AGENTS.md`. It tells Codex that the person is not a developer: answer from the code in plain words; for a change, follow `AGENTS.md`'s rules, explain the change and ask whether they are happy with it; and only after a clear yes, write `CHANGE_REQUEST.md` (title and description) and run `espi-live --send-changes`, never git.
- `--send-changes` compares the folder with the original download (text files only; caches, `output/` and the files written for Codex are left out) and files a GitHub issue labelled `codex-change` with the description, the build, the base commit, a readable diff and the exact patch (gzip and base64). It uses the same Issues-only `FEEDBACK_TOKEN` as feature requests: no credential that can write code is in the program. Sending the same changes again only prints the earlier link; later changes go out as a new issue that includes the earlier ones.
- `.github/workflows/codex-change.yml` turns such issues (filed by the owner's token, so from the owner, a member or a collaborator) into a pull request: it reads the issue with `python -m espi_live.changes extract`, applies the patch to a new `codex/issue-<n>` branch from the base commit, opens a pull request labelled `codex-change` and closes the issue with a link. Patches that touch `.github/` or reach outside the project are refused, and a patch that does not apply is reported on the issue. The workflow needs **Settings > Actions > General > Allow GitHub Actions to create and approve pull requests**.
- Prebuilt copies cannot run the tests (they have no Python), so these pull requests arrive untested; review them like any outside contribution. Running from source, **Open in Codex** opens the checkout itself with the developers' `AGENTS.md`, and changes go through git as usual.

## Repository secrets

The workflows and release builds use these repository secrets (details in the sections above):

| Secret | Used for | Token scope |
|--------|----------|-------------|
| `SDK_DEPLOY_KEY` | Release builds check out the private SDK repository | Read-only deploy key; the build fails without it |
| `FEEDBACK_TOKEN` | Feature requests, automatic error reports and Open in Codex changes, filed as issues | Fine-grained, this repository only, **Issues: read and write**; the release build stops if it is empty |
| `UPDATE_TOKEN` | Optional: raises GitHub's API rate limit for update checks | **Contents: read-only** |
| `LOGS_TOKEN` | Run-log uploads to `AlexWorland/espi-live-logs` | **Contents: read & write** on that repository only; without it the build warns and does not upload |
| `CAPTURES_TOKEN` | Scheduled capture uploads to `AlexWorland/espi-live-captures` | **Contents: read & write** on that repository only; without it the build warns and does not upload |
| `COPILOT_PAT` | Copilot enrichment of feature requests | An account with a Copilot plan, **Copilot Requests** permission |
| `PROJECT_PAT` | Adds `auto-error` issues to the roadmap project | **projects: write** |

## Repository layout

```
src/espi_live/        the application: engine (acquisition/processing thread), Qt UI
tests/                camera-free unit and loopback-HTTP integration tests; e2e/ holds native update tests
scripts/
  windows/            camera-PC setup and launch helpers (.bat, .ps1)
  bash/               Bash equivalents
  camera_live_control.py   standalone live camera-control helper
  check_analog_luma.py     camera-PC check of the USB-Live2's luma path (raw YUY2 vs BGR)
experiments/          candidate, test and older working scripts
  espi_diff_cpp/      C++ prototype: camera -> |frame - previous or reference| -> window (no Python, no OpenCV)
ios/ESPICamera/       the ESPI Camera iOS app (iPhone as a USB camera; SwiftUI, XcodeGen, TestFlight)
docs/
  camera/             curated PySpin / BFS-U3-63S4M-C / other-model / acquisition / XC-ST50 + USB-Live2 notes
  iphone/             iPhone over USB: setup, bandwidth, limits and the link protocol
  notes/              development notes and reports
  labview/            the LabVIEW ESPI 1.5 VI (known-good flow for the Sony XC-ST50), its block diagram, and a decoded description
third_party/          not in this repository: clone of the private espi-live-sdk (FLIR Spinnaker SDK), git-ignored
.github/workflows/    build-binaries.yml: tests, builds and releases PyInstaller binaries when started by hand;
                      quick-release.yml: the same build without the tests, started by hand (a full release, or a pre-release if you like);
                      release-drafter.yml: regenerates the draft release (next version, notes) after every merge into main;
                      enrich-feature-request.yml: Copilot enrichment of feature-request issues;
                      codex-change.yml: turns changes sent from Open in Codex into pull requests;
                      add-error-to-project.yml: auto-error issues onto the roadmap project
research/             physics background: talks, notebooks, papers, earlier code (local only, git-ignored)
archive/              superseded app versions and old scripts, kept for history
output/               logs, frames and recordings written at run time (git-ignored)
CHANGELOG.md  AGENTS.md  CLAUDE.md  requirements.txt  run.sh
```

## Other variants

`experiments/espi_live_bfs_u3_200s6m.py` is a standalone full copy of the viewer adapted for the 20 MP BFS-U3-200S6M-C (15 fps default, 1000 ms image timeout). It predates the package layout and has not been reconciled with the package.

`experiments/espi_diff_cpp/` is a separate C++ prototype that shares no code with the package: it opens a FLIR camera (Spinnaker C++), a capture device (SDL3) or a synthetic interferometer, subtracts frames with its own code and shows the difference live. Build and usage are in its [README](../experiments/espi_diff_cpp/README.md).
