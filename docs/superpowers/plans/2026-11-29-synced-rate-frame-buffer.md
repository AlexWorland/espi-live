# Synced frame rate, one piezo frequency, frame buffers: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Both FLIR cameras run at one measured, locked frame rate with
in-order Spinnaker frame queues; one piezo triangle frequency follows that rate;
an off piezo stays at 0 V; the safety checklist is gone.

**Architecture:** Spinnaker `OldestFirst` queues replace `NewestOnly`; the engine
reports processing capacity and drops; a GUI-free `rate_sync.py` measures and
watches, and the Qt window applies one rate to every synced channel and the
piezo follow. `daq.py` holds one shared triangle frequency and derives the
second driver's span.

**Tech Stack:** Python 3.12-compatible, PySpin, PySide6, pyLabLib/nidaqmx.

**Spec:** `docs/superpowers/specs/2026-11-29-synced-rate-frame-buffer-design.md`

## Global Constraints

- Rapid dev (user's choice): no new tests, no suite run; `python -m py_compile`
  on every changed file (and `tests/*.py` that import changed names) after each task.
- Python 3.12 syntax only; every new function has an `Args: ... / Returns: ...` docstring.
- `FRAME_BUFFER_MB = 512`, `MIN_FRAME_BUFFERS = 10`, `StreamBufferHandlingMode=OldestFirst`.
- Match: settle 1.5 s, measure 5 s, margin 0.9, round down to 0.1 fps, floor 1 fps.
- Behind: capacity < rate x 0.98 for 3 s, or the drop counter rises.
- Piezo levels never below `PIEZO_FLOOR_V` (0 V) and never above a driver's limit.
- Only the DaqController thread touches the NI device; only the engine worker touches PySpin.

## Review Focus

- A camera that cannot write `StreamBufferCountManual` (or lacks `OldestFirst`): log once, keep streaming as before.
- One synced camera only (or none: an iPhone or analog source displayed): Match rate disabled, rate control per camera, piezo follow falls back to the received rate.
- Thor 2 derived Top over its limit: Apply refused with a sentence; nothing written.
- A Match running while a camera closes or opens: the match restarts or ends without touching closed engines.
- Old saved DAQ settings with `piezo2_frequency_hz` etc.: load without error, shared values used.

---

### Task 1: Spinnaker frame queue

**Files:** Modify `src/espi_live/camera.py`, `tests/fake_pyspin.py` (stream nodes only), `docs/camera/acquisition-and-performance.md`.

**Produces:** `buffer_count(frame_bytes: int, maximum: int) -> int`;
`configure_buffers(log, stream_nodemap, frame_bytes: int) -> int` (frames, 0 if not set);
`CameraSession.flush() -> int` (images discarded); `CameraSession.buffer_frames: int`.

- [ ] `configure_camera` reads `PayloadSize` (else Width x Height) and calls `configure_buffers` before `BeginAcquisition`: Manual count mode, the count, then OldestFirst, each through `try_setting`; one log line "Frame buffer: N frames (M MB), oldest first".
- [ ] `flush`: `GetNextImage(0)` + `Release` until it raises, at most `buffer_frames + 1` times.
- [ ] fake_pyspin stream map gains `OldestFirst`, `StreamBufferCountMode` (Manual), `StreamBufferCountManual` (max 1000).
- [ ] py_compile camera.py, fake_pyspin.py.

### Task 2: Engine capacity, drops, flush

**Files:** Modify `src/espi_live/engine.py`.

**Consumes:** `CameraSession.flush()`. **Produces:** status keys `capacity_fps: float`, `resulting_fps: float|None`, `dropped: int`; `request("flush")`.

- [ ] Per 1 s window add processing seconds (from grab return for cameras, from `work_started` for dummy mode); `capacity_fps = frames / processing seconds`.
- [ ] At readback: `resulting_fps` number; `dropped` = StreamDroppedFrameCount + StreamLostFrameCount minus their values at first read.
- [ ] `_handle_actions` "flush": camera.flush() (cameras only), reset previous, average, frame average, peak hold, phase set; log the count.
- [ ] Module docstring: OldestFirst queue, not NewestOnly. py_compile.

### Task 3: rate_sync.py

**Files:** Create `src/espi_live/rate_sync.py`.

**Produces:** `synced(info, demo) -> bool`; `ceiling(limits: list[dict]) -> float|None`;
`matched_rate(ceiling: float, capacities: list[float]) -> float`;
`RateMatch(now, ceiling)` with `feed(now, samples: dict[key, float]) -> None`, `phase` ("settle"|"measure"|"done"), `remaining(now) -> float`, `result() -> float|None`, `describe(now) -> str`;
`Behind()` with `update(now, capacity, rate, dropped) -> bool`, `reset()`.

- [ ] Implement per the spec's constants (Global Constraints). py_compile.

### Task 4: One piezo frequency, derived span, off-piezo fix, checklist out of daq.py

**Files:** Modify `src/espi_live/daq.py`.

**Produces:** `lead_driver(s) -> int`; `synced_settings(s) -> DaqSettings`; `span_note(s) -> str`;
`follow_frequency(s, fps)`, `follow_text(s, fps)`, `followed(s, fps)` (no index);
DaqController without `arm/is_armed/checklist_done`.

- [ ] Remove `piezo2_frequency_hz`, `piezo2_follow_fps`, `piezo2_phase_per_frame_deg`; shared fields documented as both triangles'.
- [ ] `synced_settings`: both triangles on and assigned, both `phase_per_volt` known → other driver's `top_v = bottom_v + lead_span x ppv_lead / ppv_other`; `problems`/`plan` work on it; derived Top over limit or 10 V gets its own sentence. Drop the "one frequency between them" problem.
- [ ] `DaqController._write` records `synced_settings(settings)` as applied.
- [ ] `_do_piezo`: refuse when the base settings have that driver off or not HOLD (base = applied, else caller's settings), with a sentence naming Thor N.
- [ ] Remove `CHECKLIST_REQUIRED`, `checklist_items`, `driven_roles`, `_armed` and the gates in `_do_apply`/`_do_piezo`; update docstrings. py_compile.

### Task 5: DAQ window and steppers

**Files:** Modify `src/espi_live/qt_app.py` (DaqDialog, DaqChecklistDialog, `_daq_event`, `_follow_frame_rate`, auto-tune, piezo debug text).

**Consumes:** Task 4 names; Task 6's `MainWindow.piezo_fps() -> float` and `rate_matching: bool`.

- [ ] New group "Piezo triangles (both drivers)": Frequency, Follow the shared frame rate, Phase per frame, follow result; removed from each Thor group; `typed()`/`load()`/`refresh()` on shared fields.
- [ ] Thor 2 (non-lead) Top shows `synced_settings`'s value, read-only while derived, with `span_note`.
- [ ] Delete `DaqChecklistDialog`, `_ask_checklist`, `_checklist_done`, the safety line; Apply sends directly.
- [ ] `_daq_event`: a stepper only for drivers on and HOLD (applied; saved on connect, no `is_armed`).
- [ ] `_follow_frame_rate`, `_tune_target`, piezo debug: `piezo_fps()`, shared frequency; skip while `rate_matching`. py_compile.

### Task 6: Shared rate in the window

**Files:** Modify `src/espi_live/qt_app.py` (Camera section, `_poll_status`, `camera_limits`, channel open/close, StartupCameraDialog).

**Consumes:** Tasks 2-3. **Produces:** `MainWindow.shared_fps`, `set_shared_fps(v, reason="")`, `start_rate_match(reason)`, `piezo_fps()`, `rate_matching`.

- [ ] Frame-rate control: synced displayed camera → `set_shared_fps` writes every synced channel (engine + `channel.settings`), range max = ceiling; otherwise per camera as now.
- [ ] Match rate button + state label; auto match when every synced camera has frames and the synced set changed since the last match.
- [ ] `_poll_status` feeds `RateMatch`/`Behind`; on result or falling behind: `set_shared_fps`, `request("flush")` on synced engines, log.
- [ ] Startup dialog: FLIR rows' rate spins linked. py_compile.

### Task 6b: Rate readings per camera in the status bar (user request, mid-run)

**Files:** Modify `src/espi_live/qt_app.py` (status bar).

- [ ] With more than one active camera, the camera, processed (and capacity/drops) readings show every camera, grouped per camera ("63S4M: camera 13.0 · processed 13.0 · drops 0 | 200S6M: …"); one camera keeps today's layout. py_compile.

### Task 7: Control API, headless, CLI

**Files:** Modify `src/espi_live/control.py`, `qt_app.py` (ControlBackend daq parts, `_control_daq_*checklist*`), `headless_control.py`, `headless.py`, `cli.py`.

- [ ] Remove `checklist`/`approve` actions and verbs, `checklist_done`/`checklist_pending` fields, `daq_arm`, `allow_arm`, `is_armed` gates.
- [ ] `--daq-checklist-done` kept, `help=argparse.SUPPRESS`, ignored; config `"arm"` accepted and ignored.
- [ ] headless follow/tune use `engine.settings().fps` for synced sources (else processed fps) and the shared frequency. py_compile.

### Task 8: Docs, verify, PR

**Files:** `README.md`, `CHANGELOG.md`, `AGENTS.md`, `src/espi_live/user_guide.html`, `docs/notes/piezo-thorlabs-mdt694a-wiring.md` (if it names the checklist).

- [ ] Update every checklist mention, per-driver frequency, NewestOnly, rate wording; CHANGELOG entry.
- [ ] `python -m py_compile src/espi_live/*.py tests/*.py`; `PYTHONPATH=src python -m espi_live --check`.
- [ ] Offscreen demo smoke: two dummy channels, Match rate reaches "Matched"; DAQ simulated, Thor 1 triangle + Thor 2 off → ao0 stays 0 V with Phase view on the Thor 2 camera.
- [ ] Screenshots to `pr-screenshots/pr-<n>/`; commits by feature; push; `gh pr create --label enhancement --label major`.
