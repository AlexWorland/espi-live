# ESPI live viewer

A live viewer for ESPI (electronic speckle pattern interferometry). It shows a camera's speckle image and its differences in real time, so fringes from deformation or vibration appear as they happen. Written in Python with PySpin (FLIR Spinnaker), OpenCV and Qt (PySide6), with GPU display. The lab runs it on a Windows camera PC; on macOS, which has no PySpin wheel, it is used for development and demo mode.

**[Download the latest release](https://github.com/AlexWorland/espi-live/releases/latest)** · [User guide](src/espi_live/user_guide.html) · [Development](docs/development.md) · [Changelog](CHANGELOG.md)

## Features

- **Views:** Raw (camera pixels), Previous (frame-to-frame change), Reference (change since a captured frame) and Phase (phase-shifting ESPI with a piezo).
- **Fringe processing:** averaging, noise reduction, speckle and outlier filters, fixed gain or auto stretch, and peak hold for vibration. One-click presets (Live preview, Measurement, Peak hold) and a LabVIEW ESPI 1.5 flow toggle give a starting point.
- **Capture:** save the displayed frame as a PNG with a title and notes, or record AVI. Saved files match the screen.
- **Several cameras:** process them at once, each with its own settings, show two side by side, and save settings as named presets.
- **NI DAQ outputs:** a frequency generator for the specimen and a reference-piezo driver, with phase-step calibration.
- **Demo mode:** with no camera, a simulated interferometer (a drumhead) runs every processing step. It is marked **DUMMY MODE ACTIVE** on screen and in every saved file.
- **Automation:** a local HTTP API and `control` command for the running app, plus windowless batch and scripted runs.
- **Built-in maintenance:** prebuilt copies update themselves, and the app can file feature requests, report errors and open its own source code in Codex.

## Supported cameras

| Camera | Connection | Notes |
|--------|------------|-------|
| FLIR Blackfly BFS-U3-63S4M-C | Spinnaker (PySpin) | The main camera |
| Other FLIR/Teledyne cameras (Blackfly S, Grasshopper, Chameleon, Oryx) | Spinnaker (PySpin) | Detected automatically and run within the limits they report; see [supported models](docs/camera/supported-models.md) |
| Sony XC-ST50 (analog) | Hauppauge USB-Live2 capture stick | Alongside a FLIR camera or on its own; see [notes](docs/camera/sony-xc-st50-usb-live2.md) |
| iPhone with the ESPI Camera app | USB cable | A qualitative viewer, installed from TestFlight; see [setup](docs/iphone/README.md) |

## Get started

**Prebuilt (Windows):** download `espi-live-windows-x64.zip` from the [latest release](https://github.com/AlexWorland/espi-live/releases/latest) (no GitHub account needed), unzip it and run `espi-live.exe` inside the `espi-live` folder. Keep the folder together. It updates itself.

**Camera PC from source:** double-click `scripts/windows/SETUP AND START ESPI.bat`. It installs Python 3.12 if needed, checks the packages and the Spinnaker SDK 4.4, then launches the app.

**Without a camera** (any OS, from a checkout):

```sh
./run.sh --demo
```

In the app, **F1** (**Help > User Guide**) opens the full manual. Logs, saved frames and recordings go to `output/`. Running from source, the tests and headless runs are covered in [docs/development.md](docs/development.md).

## How it works

Camera acquisition and processing run on a worker thread, and the Qt window draws the newest result on the GPU. Processing order for Previous and Reference views: noise reduction → (frame average) → difference (N frames back) → noise threshold → beam brightness → outlier filter → average → speckle filter → noise floor → peak hold → fixed gain, stretch or local normalization → invert → brightness, gain and contrast → gamma. Phase view: piezo phase steps → wrapped phase → minus the reference phase → sine/cosine filter.

## What the program sends to GitHub

Release builds talk to GitHub on their own:

- **Error reports:** unexpected errors are filed as public issues labelled `auto-error`, scrubbed of user and host names, camera serial numbers, file names and tokens. Turn them off with **Help > Send error reports automatically** or `--no-error-reports`.
- **Run logs:** uploaded, scrubbed the same way, to a private repository so problems can be investigated without asking for logs.
- **Captures:** while a real camera is processing, scheduled raw and processed stills and short clips go to a private repository. A headless run also copies its recordings there unless it is started with `--no-upload`.
- **Update checks:** read the public releases; `--no-update-check` skips them.

Log and capture uploads have no off switch. Details, schedules and the tokens involved: [docs/development.md](docs/development.md#logs-and-automatic-error-reports).

## Documentation

| Topic | Where |
|-------|-------|
| Using the viewer: every view, control and shortcut | [User guide](src/espi_live/user_guide.html), or **F1** in the app |
| Running from source, tests, headless runs, the control API, releases, updates and integrations | [docs/development.md](docs/development.md) |
| Cameras, PySpin and acquisition | [docs/camera/](docs/camera/README.md) |
| iPhone camera and the iOS app | [docs/iphone/](docs/iphone/README.md), [ios/README.md](ios/README.md) |
| The LabVIEW ESPI 1.5 reference VI | [docs/labview/](docs/labview/README.md) |
| Design notes and research | [docs/notes/](docs/notes/) |
| Contributor and agent guidance | [AGENTS.md](AGENTS.md) |
| History | [CHANGELOG.md](CHANGELOG.md) |

## Repository layout

```
src/espi_live/     the application: engine thread, Qt UI, bundled user guide
tests/             camera-free tests, held to 100% line coverage
scripts/           camera-PC setup and launch helpers (Windows, Bash)
docs/              camera, iPhone, LabVIEW and development notes
ios/ESPICamera/    the ESPI Camera iPhone app
experiments/       prototypes and older scripts, including a C++ viewer
archive/           superseded versions, kept for history
third_party/       FLIR Spinnaker SDK: a clone of the private espi-live-sdk, not in this repository
output/            logs, frames and recordings written at run time (git-ignored)
```

The full layout, with the CI workflows, is in [docs/development.md](docs/development.md#repository-layout).

## License

ESPI live is free software under the GNU General Public License v3.0; see `LICENSE`. The FLIR Spinnaker SDK and PySpin are Teledyne FLIR's proprietary software under their own license and are not covered by it.
