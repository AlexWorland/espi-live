# ESPI live viewer

A live viewer for ESPI (electronic speckle pattern interferometry). It shows a camera's speckle image and its differences in real time, so fringes from deformation or vibration appear as they happen. Written in Python with PySpin (FLIR Spinnaker), OpenCV and Qt (PySide6), with GPU display. The lab runs it on a Windows camera PC; an Apple-silicon Mac runs it from source too, with a live FLIR camera or in demo mode.

**[Download the latest release](https://github.com/AlexWorland/espi-live/releases/latest)** · [User guide](src/espi_live/user_guide.html) · [Development](docs/development.md) · [Changelog](CHANGELOG.md)

## Features

- **Views:** Raw (camera pixels), Previous (frame-to-frame change), Reference (change since a captured frame) and Phase (phase-shifting ESPI; it shows camera frames at present, since the piezos only run the frame-rate triangle).
- **Fringe processing:** averaging, noise reduction, speckle and outlier filters, fixed gain or auto stretch, and peak hold for vibration. One-click presets (Live preview, Measurement, Peak hold) and a LabVIEW ESPI 1.5 flow toggle give a starting point.
- **Capture:** save the displayed frame as a PNG with a title and notes, or record AVI. Saved files match the screen.
- **Several cameras:** process them at once, each with its own settings, show two side by side, and save settings as named presets. FLIR cameras share one frame rate, matched to what processing keeps up with (**Match rate**), and queue their frames in a fixed-size buffer (4 GB to 512 MB each) so none is dropped; the status bar shows every camera's rates.
- **NI DAQ outputs:** a frequency generator for the specimen and two reference-piezo drivers with one **Piezo on** switch: 0–9.5 V triangles at the frequency the shared frame rate needs, so successive frames are 180° apart.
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

**Mac from source (Apple silicon, macOS 14+):** run `scripts/macos/setup_espi_live.sh` once, then `./run.sh`. It needs read access to the private SDK repository and Homebrew, but no administrator password: it fetches FLIR's macOS Spinnaker files into `third_party/`, installs `libomp`, `libusb` and `ffmpeg@6`, and makes a Python 3.12 `.venv` with PySpin.

**Without a camera** (any OS, from a checkout):

```sh
./run.sh --demo
```

In the app, **F1** (**Help > User Guide**) opens the full manual. Logs, saved frames and recordings go to `output/`. Running from source, the tests and headless runs are covered in [docs/development.md](docs/development.md).

## How it works

```mermaid
flowchart LR
    subgraph sources["Camera sources · sources.py"]
        flir["FLIR cameras<br/>camera.py · PySpin"]
        analog["Sony XC-ST50 via USB-Live2<br/>capture.py · OpenCV"]
        phone["iPhone ESPI Camera app<br/>iphone.py · usbmux.py"]
        demo["Simulated interferometer<br/>simulation.py"]
    end

    subgraph channel["One Channel per camera · channels.py"]
        queue["Frame queue, oldest first<br/>camera.py · 4 GB to 512 MB"]
        engine["Engine worker thread<br/>engine.py"]
        proc["ESPI processing<br/>processing.py · phase.py"]
        packet["FramePacket<br/>newest wins"]
        rec["Recording and saving<br/>recording.py"]
    end

    subgraph fronts["Front ends · cli.py"]
        qt["Qt window<br/>qt_app.py · GPU display"]
        headless["Headless run<br/>headless.py · headless_control.py"]
    end

    api["Control API<br/>control.py · 127.0.0.1:8364"]
    daq["NI DAQ thread<br/>daq.py · generator and piezo drivers"]
    bench["Bench hardware<br/>specimen exciter, reference piezo"]
    output[("output/<br/>logs · frames · recordings")]

    subgraph github["GitHub"]
        releases["Releases<br/>updater.py"]
        issues["Issues<br/>error reports, feature requests, Codex changes"]
        private["Private repositories<br/>run logs, captures"]
    end

    sources -->|frames| queue --> engine
    engine --> proc --> packet
    engine --> rec --> output
    packet --> qt
    packet --> headless
    qt -->|settings and actions| engine
    headless -->|settings and actions| engine
    api --> qt
    qt --> daq
    headless --> daq
    qt -->|shared frame rate| engine
    qt -->|Piezo on, triangle follows the rate| daq
    daq --> bench
    qt -.-> releases
    qt -.-> issues
    qt -.-> private
    headless -.-> private
```

Each camera is a `Channel` with its own `Engine` worker thread. Every camera call, the processing, recording and saving happen there, so the window stays responsive. The front end only changes settings, queues actions and reads the newest `FramePacket`. The Qt window draws that packet on the GPU, falling back to the CPU when OpenGL 3.3 is missing. Saved frames and recordings are rendered from the same packet, so they match the screen. Headless runs use the same channels without Qt. Processing, camera, DAQ and upload code import no GUI, so both front ends and the camera-free tests share it.

Processing order for Previous and Reference views: noise reduction → (frame average) → difference (N frames back) → noise threshold → beam brightness → outlier filter → average → speckle filter → noise floor → peak hold → fixed gain, stretch or local normalization → invert → brightness, gain and contrast → gamma. Phase view (no piezo steps at present, so it shows camera frames): piezo phase steps → wrapped phase → minus the reference phase → sine/cosine filter.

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
scripts/           setup and launch helpers (Windows camera PC, macOS, Bash)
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
