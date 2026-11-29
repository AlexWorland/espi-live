# UI framework and GPU image-processing research

Date: 2026-11-29. Base: `origin/main` at `fa852f0`. Companion to `ui-ux-research.md`. Research and recommendations only; no code changes.

Two questions:

1. Are there front-end UI frameworks worth considering instead of, or alongside, the current Qt (PySide6) Widgets UI?
2. Beyond OpenCV, which image-processing frameworks could make use of **whatever GPU a user has** (NVIDIA, AMD, Intel, Apple)?

## What the repo constrains (verified in code and docs)

| Fact | Where | Why it matters |
|---|---|---|
| Display is already on the GPU: R8 texture plus a fragment shader, OpenGL 3.3 core through Qt; CPU fallback view exists | `AGENTS.md`, `qt_app.py` (`request_gl_format`, `GLImageView`) | The *display* needs no new framework. The open question is processing. |
| Processing is CPU: NumPy and OpenCV (`GaussianBlur`, `blur`, `resize`, `accumulate`, `LUT`, `absdiff`, `Sobel`, `sepFilter`, `phase`, `calcHist`, `minMaxLoc`) | grep of `src/espi_live` | These are the calls a GPU path would have to replace or accelerate. |
| A known slow step: a diagonal `filter2D` "costs ~60 ms at 6 MP", so the Oriented speckle filter uses shifted adds instead | `AGENTS.md` (`processing.py` row) | The 30 fps budget is about 33 ms per frame. At least one filter design is already shaped by CPU cost. |
| Camera frame is 3072 × 2048 (6.3 MP) Mono8 | `docs/camera/blackfly-bfs-u3-63s4m-c.md` | About 6.3 MB per frame as uint8, about 25 MB as float32. This sets the cost of any CPU-GPU copy. |
| Saved frames and recordings must match the screen exactly, enforced by a test | `AGENTS.md` ("Display") | A GPU path that is not bit-exact with the CPU path breaks this guarantee or needs the test redefined. |
| The engine runs on its own worker thread, off the UI thread | `AGENTS.md` ("Engine threading") | GPU work from the worker needs its own context or a framework that does not tie work to the UI thread. |
| Builds: Python 3.10 on Windows (camera PC), 3.12 on the other platforms; PyInstaller binaries for Windows, Linux and macOS | `AGENTS.md`, `build-binaries.yml` | A library needing Python 3.11 or later cannot go in the Windows build as it is today. Every dependency also grows three downloads. |
| macOS supplies OpenGL 4.1 core; the app asks for 3.3 core | `qt_app.py` (`request_gl_format` docstring) | OpenGL compute shaders need 4.3, so they are unavailable on macOS. Fragment-shader processing at 3.3 works on all three platforms. |
| Pinned: PySide6 6.12.0, opencv-python 5.0.0.93, numpy 2.5.4 | `requirements.txt` | Current stack; the notes below are relative to it. |

## Part A: UI frameworks

### Verdict

**Stay on Qt Widgets with PySide6.** Nothing found beats it for this app's shape (a dockable, multi-window desktop instrument with a custom GPU image view). The better return is in the UX changes from the first report. Worth trying inside Qt: a theming token layer, optionally a docking library, and pyqtgraph for plots.

### Options considered

| Option | What it is | Fit for this app | Evidence and caveats |
|---|---|---|---|
| **Qt Widgets + PySide6** (current) | Classic desktop toolkit | Best fit | Qt's docs position Widgets for "complex desktop applications". PySide6 is LGPL, so no fee for proprietary use; PyQt6 is GPL v3 unless a commercial licence is bought (pythonguis FAQ). Part of the docs page was only summarised. |
| **Qt Quick / QML**, embedded in the Widgets window (`QQuickWidget`) | Declarative, GPU-composited UI | Possible for single panels; not worth a rewrite | Qt describes Qt Quick as suited to "dynamic and fluid" and touch UIs, and says QML views can be shown in a Widgets UI. The Fluent style is "under development" with some controls unsupported (Qt docs snippet). PyInstaller builds with QML have had plugin-bundling problems (search snippets: Qt guide and PyInstaller issues). The StyleKit example page returned 404, so runtime styling was **not verified**. |
| **`QRhiWidget`** (Qt 6.7 or later) | Portable replacement for `QOpenGLWidget` over Vulkan, Metal, Direct3D and OpenGL | Future-proofing the display path, not urgent | Class description is verbatim from the Qt docs; the version (6.7) and default backends (Metal on macOS, D3D11 on Windows, OpenGL elsewhere) come from a page summary. Shaders need Qt's `qsb` tooling; whether that is practical from Python was **not verified**. Matters if OpenGL on macOS keeps losing support (general knowledge, not checked here). |
| **Dear PyGui** | Immediate-mode, GPU-drawn widgets | Not recommended | MIT. Draws its own widgets with no native look (pythonguis FAQ), recommended there for real-time data. My search for its accessibility, docking and maintenance status found nothing, so those are **unverified**. Rewriting about 10,500 lines of Qt UI and losing docking, accessibility hooks and the shared GL view is a high cost. |
| **Tauri / Electron / web UI** | Web front end with a native shell | Not for the image path | In JS shells, frames cross a bridge from the renderer to the backend; one source says at high frame rates that bridge becomes a bottleneck (search snippet, anecdotal). A *remote status page* using the existing control server could be useful, but is a separate idea and not researched here. |
| **Flet, Toga, NiceGUI, Kivy** | Cross-platform app frameworks | Not suited | None is built around live image streams, and none was examined in depth. Kivy is mobile-first and Flet is Flutter-based (pythonguis FAQ). |
| **napari + magicgui** | Scientific image viewer and auto-generated parameter widgets | Pattern, not a replacement | Common microscopy pattern: magicgui builds controls, napari hosts the viewer, a worker thread drives hardware (search snippets). napari would replace the custom GL view and the colour/gamma rules in `processing`, so not a fit. |

### Libraries that fit inside the current Qt app

| Library | Use | Facts | Recommendation |
|---|---|---|---|
| **Qt-Advanced-Docking-System** (`PySide6-QtAds`) | Tabbed docks, drag-and-drop, saved layouts ("perspectives"), auto-hide sidebars | LGPL-2.1. Windows is the primary tested platform; the README says macOS is "not tested" by the maintainer; Wayland floating windows use native decorations (that last point is from a summary). | Try only if tabbed docks or named presets (R8 in the first report) outgrow `QDockWidget` plus `saveState`. Pilot on macOS and Windows first. |
| **pyqtgraph** | Plots and image items with histogram/LUT and ROIs | MIT. SciPy 2023 paper: a 4000 × 4000 image took 5.4 ms in `ImageItem`; the OpenGL image item is "limited in its interactivity". Benchmarks are three years old. | Good for **traces** (piezo, phase, frame timing). Do not use it for the main image: the one-definition-of-display-colour rule and the GL shader path already cover it. |
| **PyQtDarkTheme-fork** | One-call light/dark stylesheet | MIT. 2.3.6 released 2026-03-04; Python 3.8 to 3.14; works with PySide6; OS-synced mode, custom primary colour; macOS-only accent sync. Single maintainer. Why the fork exists was not confirmed. | Candidate for a baseline look; compare against a small hand-written token stylesheet. |
| **qt-material** | Material-style stylesheets | BSD. Version 2.17 on 2025-04-21; one maintainer; 19 fixed themes. | Material styling is a poor fit for a measurement tool. Not recommended. |
| **QFluentWidgets** | Windows 11 Fluent widgets | GPLv3 for non-commercial use, paid for commercial; PySide6 lives on a **separate branch**, not the default install; maintenance dates were not visible. | Not recommended: branch-based install, licence terms to track, and a large dependency for a styling gain. |

## Part B: image-processing and GPU frameworks

### The shape of the problem

- The per-pixel work (difference, gain, LUT, local normalisation, separable blurs) is mostly **memory-bound and simple**. For small jobs, transfer cost can exceed the compute saving: a wgpu-py author found NumPy faster than the GPU for a trivial array add on both an Intel UHD 770 and an Apple M1 (pythonspeed, 2024). Do not assume GPU wins; measure the stage.
- The existing GPU context already holds the display texture. Keeping data on the GPU from processing to display would avoid one upload, but the recorder and saver still need CPU pixels, so a readback per frame (or per saved frame) is required.
- "Whatever GPU the user has" in practice means four families: NVIDIA, AMD, Intel and Apple. No single Python framework covers all four well; the vendor-neutral choices are the graphics APIs (OpenGL, Vulkan, Metal, Direct3D) and OpenCL.

### Candidates

| Option | GPU vendors and OS | Fit | Facts | Caveats |
|---|---|---|---|---|
| **OpenCV T-API (`cv2.UMat`, OpenCL)** | Any OpenCL device; OS and driver dependent | **Cheapest experiment**: same functions, no new dependency | Calls run on an OpenCL device when one is available and fall back to the CPU silently. `OPENCV_OPENCL_RUNTIME=disabled` turns it off. Per the OpenCV wiki, data is kept in `UMat` and transfers are not implicit. | Results are "not guaranteed bit-exact" (OpenCV wiki). The page was last edited in 2017. Which of our calls are accelerated was **not** on the page. Whether the pinned pip wheel ships with OpenCL working is a one-line check (`cv2.ocl.haveOpenCL()`), not researched here. |
| **OpenGL fragment shaders (render to texture)** in the existing Qt GL context | Anything with OpenGL 3.3, so Windows, Linux and macOS, all vendors | **Strongest "any GPU" option without new dependencies** | Already the display path. Works at 3.3 core, so it avoids the macOS 4.1 limit on compute shaders. Separable blurs run as two passes; the LUT is a texture lookup. | Engineering judgement, not from a source: float render targets and multi-pass filters are standard at 3.3, but I did not verify exact format support on each driver. Needs a shared context for the worker thread. Exactness versus OpenCV needs a test. Apple's OpenGL is deprecated (general knowledge, not checked here). |
| **wgpu-py (WebGPU)** | Vulkan, Metal, Direct3D 12 and OpenGL through wgpu-native; Windows (x64, arm64), Linux (x86, aarch64), macOS (Intel, Apple silicon) | Best vendor-neutral compute option | BSD-2-Clause. v0.33.0 released 2026-11-06; releases roughly every one to four months; wheels 2.8 to 3.5 MB each, 23 MB for the whole release; **Python 3.11 or later**. No dependencies listed. Projects pygfx and fastplotlib use it. | **Python 3.10 on the Windows camera build is below the minimum.** The README says the spec "may change". WGSL is a draft standard, and a lowest-common-denominator language cannot use every hardware feature (pythonspeed). Kernels would be written in WGSL; compute support itself was not confirmed on the pages read. |
| **CuPy** | NVIDIA CUDA. AMD only through AMD's own fork on Linux ROCm Instinct GPUs; no Windows wheel documented | Optional accelerator for NVIDIA machines | NumPy-compatible API. AMD's fork is based on CuPy v13, wheels for ROCm 7.0.2 and 7.2.0 (March 2026); named GPUs are Instinct MI300-series. | Not a path for Intel or Apple, nor for AMD consumer or Windows users. Large CUDA runtime libraries; install size not researched. |
| **PyTorch / Kornia** | CUDA, Apple MPS, Intel XPU, ROCm and more (Kornia: "Same code, any device"; PyTorch status per vendor not confirmed) | Overkill for filters; relevant only if learned models arrive | Kornia 0.9.2: 1,200+ differentiable operators, 67 in `kornia.filters` (Gaussian, Sobel, Canny, bilateral, morphology). | The landing page gives no licence, OS or vendor support. PyTorch dependency size was not researched; it is normally the heaviest option for a PyInstaller binary (general knowledge, not checked). |
| **Taichi** | CUDA, Vulkan, OpenGL 4.3+, Metal, CPU | Interesting portability; maintenance risk | Apache-2.0. Latest 1.7.4 released 2025-07-31 (about 16 months before this note). Wheels about 50 to 83 MB, for Windows x64, Linux x64 and **macOS ARM64 only**. Python 3.9 to 3.13 wheel tags. | The stale release date and the missing Intel-Mac and Linux-ARM wheels. OpenGL backend needs 4.3, so not on macOS. No image-processing library of its own. |
| **Halide** (Python bindings) | Needs Python 3.12 or later; wheels for Windows x64, macOS x64 and arm64, Linux x64 | Powerful for fixed pipelines, high complexity | MIT. Wheels on PyPI since Halide 19; JIT and ahead-of-time modes. | **Python 3.12 or later excludes the Windows 3.10 build.** The Python docs page did not cover GPU targets, so CUDA, OpenCL, Metal, Vulkan and D3D12 support is **not confirmed here**. |
| **pyvkfft** (GPU FFT) | CUDA and OpenCL backends only (not Vulkan or Metal) | Only if FFT-based filtering is adopted | MIT. `pip install pyvkfft`; works with CuPy, PyCUDA, PyOpenCL; tested on macOS M1, Linux and Windows 10 (README, last results 2024). | The app uses `np.fft` only in the simulator today, so no current need. |

Not researched: Apple MLX, Intel oneAPI/dpnp, Numba CUDA, ArrayFire, pyvips, scikit-image GPU routes, and Qt's own `QRhi` compute from Python.

## Recommendations

### G0. Measure before choosing (S, do first)

Record per-stage time for each view on a realistic frame size (3072 × 2048) on the lab PC and on a Mac. The status line already reports processing time; add a developer-only per-stage breakdown. A GPU is only worth its transfer and packaging cost for stages that miss the 33 ms budget at 30 fps (the Oriented speckle filter is the first suspect). *Success check:* a table of stage, ms, CPU share for each view, attached to the PR that proposes any GPU work.

### G1. Try OpenCV's OpenCL path on the hot stages (S)

Wrap one stage (for example the blur chain) in `cv2.UMat` behind a setting, and compare time and output against the CPU result. It costs a few lines and no dependency. Stop if transfers dominate or output is not bit-exact where the saved-frame test needs it.

### G2. If more is needed, extend the GL path with fragment-shader processing (M to L)

Start with the cheapest stage that is per-pixel and exact in integer arithmetic (difference, gain, LUT). It reuses the display context, runs on every vendor on all three platforms, and adds no package. Decide the worker-thread context model and the readback path for saving and recording up front.

### G3. Treat wgpu-py as the compute option to prototype, not adopt (M)

Prototype one stage, behind an optional install. Gate on three things: it must run on the Python 3.10 Windows build (today it cannot, so this depends on raising that Python version), it must beat G1 and G2 by a margin that matters, and results must pass the exact-match test. Pin the version, since the WebGPU spec may still change.

### G4. Do not adopt CuPy, PyTorch, Taichi or Halide as core dependencies

Each is vendor-limited, heavy for three PyInstaller binaries, or excluded by the Python version. CuPy can be an optional NVIDIA-only accelerator later, with the CPU path as the default, if G0 shows a stage that needs it.

### G5. Keep the "files match the screen" guarantee explicit

Whatever the path, define the rule: either GPU processing is bit-exact with CPU for saved output, or saved output is produced by the CPU path. Add a note to `AGENTS.md` when a GPU stage lands.

### U1. UI framework: no change; two small pilots

- Pilot a token-based stylesheet (see the first report, "Visual direction"), compared with PyQtDarkTheme-fork, on Windows and macOS in light and dark.
- Pilot pyqtgraph for the piezo and phase traces only, if those become plots.
- Revisit `QRhiWidget` only if OpenGL stops being dependable on a supported platform, after checking that a Python shader workflow exists.

## Success criteria

- **GPU work is justified by numbers:** G0's table exists before any GPU code, and the chosen stage is shown to miss budget on the CPU.
- **Speed-up:** the accelerated stage runs at least 2× faster end to end (including transfers) on at least one NVIDIA, one AMD or Intel, and one Apple GPU, or it is not adopted.
- **Exactness:** saved PNGs and recordings from the GPU path match the CPU path, or the rule in G5 is changed on purpose.
- **Fallback:** with no usable GPU, or an exception in the GPU path, the app falls back to the CPU path and logs why, as the display already does.
- **Packaging:** no build gets more than a stated size increase (set the limit when the first option is chosen), and the Python 3.10 Windows build keeps working.

## Assumptions to confirm

1. Target GPUs: whatever lab machines have, probably Intel integrated or NVIDIA on Windows, Apple silicon on Macs. A short survey of the lab PCs would replace this guess.
2. Python for the Windows camera build can or cannot move beyond 3.10. It decides whether wgpu-py or Halide are possible at all.
3. A small, optional install of a GPU library is acceptable, or the binaries must stay as they are.

## Sources

Read (some pages only in part; the middle of several pages came back as tool summaries and is marked in the tables):

- Qt for Python, *User Interfaces*: https://doc.qt.io/qtforpython-6/overviews/qtdoc-topics-ui.html (guidance read from a summary)
- Qt for Python, *QRhiWidget*: https://doc.qt.io/qtforpython-6/PySide6/QtWidgets/QRhiWidget.html (version and backends from a summary)
- pythonguis, *Which Python GUI library should you use?*: https://www.pythonguis.com/faq/which-python-gui-library/
- Qt-Advanced-Docking-System: https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System
- PyQt-Fluent-Widgets: https://github.com/zhiyiYo/PyQt-Fluent-Widgets
- PyQtDarkTheme-fork: https://pypi.org/project/PyQtDarkTheme-fork/
- qt-material: https://pypi.org/project/qt-material/ (page showed conflicting version text; the verbatim line was used)
- PyQtGraph paper (SciPy 2023): https://proceedings.scipy.org/articles/gerudo-f2bc6f59-00e
- pythonspeed, *GPU programming that runs everywhere* (2024): https://pythonspeed.com/articles/gpu-without-cuda/
- wgpu-py: https://github.com/pygfx/wgpu-py and https://pypi.org/project/wgpu/
- OpenCV, *OpenCL optimizations* (2017 wiki): https://github.com/opencv/opencv/wiki/OpenCL-optimizations
- AMD, *CuPy on ROCm* (2025): https://rocm.blogs.amd.com/artificial-intelligence/cupy-v13/README.html
- Taichi: https://pypi.org/project/taichi/
- Kornia: https://kornia.readthedocs.io/en/latest/
- Halide Python bindings: https://halide-lang.org/docs/Python.html
- pyvkfft: https://github.com/vincefn/pyvkfft

Used from search-result summaries only (not opened): Qt Quick Controls styles (Fluent, Material), Dear PyGui and Tauri/Electron comparisons, napari and magicgui pattern pages, PyInstaller and QML deployment reports.

Could not be read: the Qt Quick Controls StyleKit example (404).
