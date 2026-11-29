# Would a rewrite in another language pay off?

Date: 2026-11-29. Base: `origin/main` at `fa852f0`. Third note in the series with `ui-ux-research.md` and `ui-framework-and-gpu-research.md`. Research and recommendation only; no code changes.

**Question:** what would rewriting ESPI live in Rust, C++, TypeScript, C#, Java, Swift or similar gain, and what would it cost?

**Short answer:** a wholesale rewrite buys little that cannot be had more cheaply, and the biggest gains people expect (raw speed) are mostly already in native code. Two specific problems are real and are language-adjacent: the camera PC runs an end-of-life Python, and the camera and DAQ SDKs decide which languages are practical. Address those first, measure before deciding anything else, and keep a native core (C++ or Rust) as the escalation path rather than the starting point.

## What the repo tells us (verified in the checkout)

| Fact | Source | What it means for a rewrite |
|---|---|---|
| About 31,500 lines of Python in `src/espi_live/` (the Qt window alone is about 10,600), plus about 41,000 lines of tests in 59 files (about 1,940 test functions), with a 100% coverage gate in the release workflow | line counts of the tree; README release section | The thing to port is not just the code. It is also the behaviour the tests pin down. |
| Features beyond the viewer: self-updater (about 1,050 lines), error reporter (about 1,460), remote/headless control server (about 1,300 and 1,060), DAQ and piezo phase control (about 1,890), iPhone camera over USB, simulator, user guide | `wc -l` of those modules | Each is a rewrite item with its own platform quirks. |
| Processing is OpenCV and NumPy, which are native code called from Python | `processing.py`, `phase.py` | Python is orchestration here. The heavy loops already run in C/C++. |
| The repo's own C++ prototype (`experiments/espi_diff_cpp`, about 2,300 lines, SDL3 plus the Spinnaker C++ API, no OpenCV) reports the per-pixel difference at 0.16 ms for a 3072 × 2048 frame plus 1.6 ms for display mapping, on an Apple M5 Max, against a 33 ms frame period | its README | The simple stages are cheap in any language. This is a measurement by the prototype's author on one machine, not something re-run for this note. |
| The one documented slow step is algorithmic: a diagonal `filter2D` "costs ~60 ms at 6 MP", so the Oriented filter uses shifted adds | `AGENTS.md` | A different language does not fix a costly algorithm. A better algorithm or the GPU does. |
| Camera PC runs Python 3.10 with PySpin from SDK 4.2; `nidaqmx` is pinned to 1.7.0 because "nidaqmx 1.8 drops Python 3.10, which the camera PC runs" | `AGENTS.md`, `requirements.txt` | A Python version tied to the SDKs is a real constraint (see below). |
| An iPhone camera app already exists in Swift with a Metal shader (about 3,200 lines) | `ios/ESPICamera/` | The project already uses a second language where the platform demands it. |
| The USB bridge to the iPhone is a plain framed TCP protocol over usbmuxd | `usbmux.py` docstring | Portable to any language; not a lock-in. |

## Where the SDKs constrain the language

- **Spinnaker (FLIR camera).** The 4.4 docs list four APIs: C++, C ("pure C interface for embedded systems and legacy integration"), SpinnakerNET ("managed wrapper for Windows desktop and GUI applications") and PySpin (Python). Platforms: Windows, Ubuntu LTS on x64, embedded ARM Ubuntu "for a specific board", and macOS 14 and above. There is **no official Java, Rust, Swift or JavaScript API.** (FLIR Spinnaker 4.4 documentation; the individual getting-started pages were not read.)
- **Rust bindings** to Spinnaker: the only crate found is `libspinnaker-sys`, one release (0.1.0, September 2021), MIT, 5 stars, built for Linux x64. It looks unmaintained (an inference). A Rust program would in practice generate its own bindings against the C API.
- **NI-DAQmx (piezo and DAQ).** The official Python package is a `ctypes` wrapper around the NI-DAQmx **C** API, supports Windows and Linux (macOS not mentioned), needs the NI driver, and now requires CPython 3.11 or later. So the driver, not the language, decides the platform; any language with C FFI can reach it.
- **Camera support today on macOS is none**, because there is no macOS PySpin wheel (README). Spinnaker 4.4 does list macOS 14+, and the C++ prototype is built from the 4.4 macOS SDK. A native C or C++ path could reach cameras on macOS without waiting for a wheel. That is a genuine capability a rewrite could add.

## The real pain: Python 3.10 on the camera PC

- Python 3.10 reached end of life on **2026-10-01** (Python devguide). Python 3.11 and 3.12 are in security-only status, ending 2027-10 and 2028-10.
- The camera PC's interpreter is tied to the SDK 4.2 PySpin install, and `nidaqmx` is held back for the same reason.
- This is cheaper to address than a rewrite: move the camera PC to a newer SDK and Python, if the PySpin wheels for 4.4 cover a supported Python. **Not verified here**: I did not check which Python versions Spinnaker 4.4's PySpin wheels support. This is the first thing to confirm.

## Language by language

| Language | What it could gain | What it would cost | Verdict |
|---|---|---|---|
| **C++** (with Qt C++) | Official Spinnaker C++ API; NI-DAQmx C API directly; OpenCV is already C++; native GPU APIs; no interpreter, no PyInstaller; live camera on macOS and Linux via the native SDK; the existing prototype is a head start; Qt C++ keeps the same UI toolkit and docking model | Rewrite about 31,000 lines plus the tests; manual memory management; three build toolchains (CMake with Spinnaker, Qt, OpenCV per platform); the self-updater, installer and CI need rebuilding; lab members who read and modify Python lose that. No controlled benchmark of Qt C++ against PySide6 for an image viewer was found. | **Best target if a native core or rewrite is ever justified.** Not justified yet. |
| **Rust** | Memory safety; good for a worker-thread engine; `PyO3` allows a gradual path from Python | No official Spinnaker API (an unmaintained 2021 FFI crate only); GUI toolkits are less mature: egui says "New releases will have breaking changes" and "lacks many features", iced says "currently experimental software", Slint is licensed GPL, royalty-free or commercial and its accessibility was not verified. A migration guide by a Rust consultant suggests "Plan for a 3-4 month learning period" and advises adding Rust "piece by piece rather than attempting a complete rewrite". | **No full rewrite.** A Rust extension for one hot loop is possible later. |
| **C#/.NET** (with Avalonia or WPF) | Productive; SpinnakerNET exists; Avalonia runs on Windows, macOS and Linux with built-in screen-reader and keyboard support (Avalonia docs, April 2026) | SpinnakerNET is described as a wrapper "for Windows desktop and GUI applications", so macOS and Linux cameras would go through the C API anyway. A custom GPU image view would need rebuilding in Avalonia or a native interop layer. Not verified: NI's .NET API and Avalonia's licence. | Plausible only if the project became Windows-only. It is not today. |
| **Java / Kotlin** | Large ecosystem; JavaFX with JavaCV (OpenCV bindings) exists (search snippet) | No official Spinnaker API; the camera path would need JNI or Panama over the C API. | Not recommended. |
| **Swift** | Excellent on macOS and iOS (already used for the phone app, with Metal) | Windows is the main camera runtime. `swift-cross-ui` (MIT) says it is "still a work-in-progress", with its AppKit backend the most complete and WinUI supporting "most" features. No Spinnaker Swift API. | Keep Swift for the iPhone app only. |
| **TypeScript** (Electron or Tauri) | Web UI skills; easy remote UIs | No Spinnaker JavaScript API, so a native add-on or a separate process is needed. Frame streaming across a webview bridge is reported as a bottleneck at high frame rates (anecdotal search snippet). A basic Electron app starts at about 50 to 120 MB (pythonguis, an estimate). | Not for the image path. A small web status page over the existing control server is a separate, cheaper idea. |
| **Python** (current) | Readable for lab users; fast iteration; OpenCV, NumPy and Qt do the heavy work natively; strong test culture already in place | Python-version coupling to SDK wheels; PyInstaller packaging complexity (see the updater's folder-swap logic); GIL and garbage-collection pauses (unmeasured here). | Keep as the default, fix the version coupling. |
| **Go, Kotlin Native, Zig, Julia and others** | | | Not researched. |

## Cheaper ways to get the gains

1. **Move the camera PC off Python 3.10** (first, because the interpreter is already unsupported). Confirm the 4.4 PySpin wheel range, then raise `AGENTS.md`'s Python floor. This also unblocks `nidaqmx` 1.8 and several libraries in the GPU note.
2. **Measure where time and frame gaps come from.** The app already has a frame-gap monitor and a processing-time readout. Add the per-stage timing from the GPU note, then record a 10-minute run at 30 fps on the camera PC and see whether late frames line up with Python-side pauses or with algorithm cost.
3. **Escalate in steps** only if the measurements demand it: (a) a better algorithm or GPU for the slow stage, (b) a native extension for one hot loop (Shiboken C++ for Qt-heavy parts, or Rust through PyO3 for array work), (c) a native engine behind the same interface with the Qt UI unchanged, (d) only then a full port.
4. **Free-threaded Python** is an option in the CPython roadmap: free threading began as an optional build in 3.13 and was made officially supported (still optional) in 3.14, and extension modules may re-enable the GIL (Python docs, as seen in a search summary; the page was not read in full). Not a near-term fix since it needs compatible wheels for every dependency.

What the extension route has been shown to give is modest. One Qt consultancy measured a PySide table model with a C++ model and reported "a noticeable improvement" worth "1 or 2 ms", or "6 to 12 percent of a single frame on a 60 Hz display", on one machine with no published baseline (basysKom, December 2025). The same applies here: expect small, specific wins, not multiples.

## What a rewrite would really buy (and what it would not)

**Likely gains**
- No interpreter version coupled to vendor wheels.
- Live camera support on macOS and Linux through the native SDK (C++ or C), instead of Windows only.
- Predictable latency if Python pauses turn out to matter (not shown yet).
- Smaller, simpler packaged builds and a simpler updater (an inference; sizes were not measured).

**Not gains**
- Raw filter speed: OpenCV is already native, and the slow filter is an algorithm issue.
- GPU use: that depends on API choice (OpenGL, Vulkan, Metal, WebGPU), which Python can reach too.
- A better-looking UI: that comes from the design work in the first note, in any toolkit.

**Costs**
- Re-implementing and re-testing about 31,000 lines of behaviour against about 41,000 lines of tests.
- Features that touch each platform differently: updater, error reports, control server, DAQ, iPhone USB link.
- Loss of Python for lab users who read or adapt the code (an inference from the repo's history of Python scripts in `reference/` and `experiments/`).
- A long period with two code bases or a frozen feature set.

## Decision criteria and a time-boxed spike

Rewrite only if at least one of these is shown:

1. A Python-attributable timing problem at the camera PC: p99 frame interval misses the frame period (33 ms at 30 fps) over a 10-minute run, and a profiler traces it to the interpreter or GIL, not to a slow stage.
2. A needed capability that Python cannot reach, for example camera support on macOS or Linux where no PySpin wheel exists.
3. A maintainer change that makes C++ or Rust the better-supported skill.

Spike (about a week): run the existing C++ prototype and the Python app side by side on the camera PC with the same camera settings, and compare frame-interval p50 and p99, CPU use and memory. Add the real Oriented speckle filter to the prototype to check the stage that matters. Decide from that table, not from the language.

## Assumptions to confirm

1. The project stays cross-platform (Windows, macOS, Linux), as `AGENTS.md` says. If it became Windows-only, C# moves up.
2. Who will maintain the code over the next few years, and in which language. This decides more than any benchmark.
3. Whether live camera support on macOS or Linux is a real goal. If yes, it is the strongest argument for a native core.

## Sources

Read (some pages only in part; the middle of several came back as tool summaries):

- Spinnaker SDK 4.4 documentation (home, maintenance policy, licensing): https://softwareservices.flir.com/Spinnaker/4.4/index.html
- `libspinnaker-sys` 0.1.0: https://docs.rs/crate/libspinnaker-sys/0.1.0
- `nidaqmx-python`: https://github.com/ni/nidaqmx-python
- Python version status: https://devguide.python.org/versions/
- egui: https://github.com/emilk/egui (rest of page from a summary)
- iced: https://github.com/iced-rs/iced
- Slint: https://slint.dev/
- swift-cross-ui: https://github.com/stackotter/swift-cross-ui
- Avalonia docs: https://docs.avaloniaui.net/docs/welcome
- corrode, *Python to Rust migration guide* (the author is a Rust consultant): https://corrode.dev/learn/migration-guides/python-to-rust
- basysKom, *Boosting PySide with C++ models*: https://www.basyskom.de/boosting-pyside-with-c-models/
- pythonguis, *Packaged installer file sizes*: https://www.pythonguis.com/faq/packaged-installer-file-sizes/

Search summaries only (not opened): CPython free-threading status, JavaFX with JavaCV, Tauri and Electron frame-streaming comparisons, Qt C++ against PySide6 size and speed anecdotes.

Could not be read: a Rust GUI comparison post (connection refused).

Not verified anywhere in this note: which Python versions Spinnaker 4.4's PySpin wheels support; NI's .NET API; Avalonia's licence; Slint's accessibility.
