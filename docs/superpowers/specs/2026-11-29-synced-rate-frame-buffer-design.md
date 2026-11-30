# Synced frame rate, one piezo frequency, frame buffers (design)

Date: 2026-11-29. Branch: `feat/synced-rate-frame-buffer`.

## Intent

Two FLIR cameras look at one ESPI setup, each with its own reference piezo
(Thor 1, Thor 2) driven by the one NI USB-6251. The Previous view
(frame n minus frame n-1) only shows fringes when every pair of successive
camera frames is a fixed piezo phase step apart (180°). That needs three
things together:

1. both cameras run at **one shared frame rate**, so one triangle frequency on
   the DAQ's single AO clock serves both piezos;
2. **no dropped frames**: a dropped frame doubles the step to 360° and the
   fringes vanish;
3. the shared rate is one **processing can sustain**, since a buffer only
   absorbs hiccups and cannot make up a steady shortfall (a 20 MP camera
   falling 6 fps behind needs 120 MB/s more memory).

Also: fix an "off" piezo sitting at a steady non-zero voltage while the other
runs a triangle, and remove the NI DAQ safety checklist (no longer needed).

## Goals

- One frame rate for every synced camera (FLIR cameras and dummy-mode
  channels); analog capture and iPhones keep their own rate.
- **Measure, then lock** (user's choice): shortly after the cameras start, and
  on a **Match rate** button, run at the slowest camera's highest rate for a
  few seconds, measure each camera's processing capacity, then set every synced
  camera and the piezo to min(slowest camera's max, slowest capacity x 0.9).
  The rate control still takes a typed value.
- **Spinnaker's own queue** (user's choice): FLIR cameras use
  `StreamBufferHandlingMode=OldestFirst` with a manual buffer count sized to a
  memory budget, so frames queue in order instead of being overwritten.
- **One triangle frequency** for both drivers, following the shared rate (not
  each camera's processed rate).
- **Thor 2's span set automatically** (user's choice) so both cameras get the
  same phase per frame at the shared frequency.
- A switched-off driver is never stepped and stays at 0 V.
- The safety checklist is gone from every path (window, controller, control
  API, headless).

## Non-goals / anti-goals

- No app-side frame queue for demo, analog or iPhone sources.
- No Match rate in headless runs (they keep their config rates; their piezo
  follow uses the requested rate).
- Never let a buffer grow without bound, and never drop frames silently: drops
  are counted, logged and lower the rate.

## Approaches considered

- **Shared rate:** *measure then lock* (picked) vs *one rate the user sets*
  (simpler, but the user has to find the rate by watching for drops).
- **Buffer:** *Spinnaker OldestFirst queue* (picked: the SDK already acquires on
  its own thread, the engine keeps its one-thread rule for `CameraSession`, and
  the existing stream counters report drops) vs *app-side grab thread + FIFO*
  (works for every source, but every PySpin call would have to move to the grab
  thread).
- **Two calibrations, one frequency:** *derive the second driver's span*
  (picked: span2 = span1 x phase-per-volt1 / phase-per-volt2, independent of
  the frame rate) vs *keep typed spans* (phase per frame differs when the
  calibrations differ).

## Design

### Frame buffer (camera.py)

- `configure_camera` (before `BeginAcquisition`): `StreamBufferCountMode=Manual`,
  `StreamBufferCountManual` = `FRAME_BUFFER_MB` (512 MB per camera, my call) /
  frame size (`PayloadSize`, else Width x Height), at least `MIN_FRAME_BUFFERS`
  (10) and at most the node's max; then `StreamBufferHandlingMode=OldestFirst`.
  Logged as "Frame buffer: N frames (… MB), oldest first". 63S4M full frame:
  ~81 frames (2.7 s at 30 fps); 200S6M: ~25 frames (1.3 s at 19 fps).
- `CameraSession.flush()` discards queued images (`GetNextImage(0)` + `Release`,
  no copy) and returns how many; used after a rate change.

### Engine (engine.py)

- Status gains `capacity_fps` (frames / processing seconds over the 1 s window;
  for a camera, the time after `grab` returns, so waiting for the camera does
  not count; for dummy mode the frame synthesis counts), `resulting_fps`
  (number) and `dropped` (StreamDroppedFrameCount + StreamLostFrameCount since
  the camera opened).
- New `request("flush")`: `camera.flush()`, then reset previous, averaging,
  peak hold and the Phase set (the chain of successive frames restarts).

### Rate sync (new rate_sync.py, GUI- and camera-free)

- `synced(info, demo)`: FLIR cameras and dummy-mode channels take the shared rate.
- `ceiling(limits)`: lowest `AcquisitionFrameRate` max of the synced cameras.
- `RateMatch`: settle (1.5 s), measure (5 s, one capacity sample per camera per
  engine window), then `rate = min(ceiling, floor_0.1(min median capacity x 0.9))`,
  at least 1 fps.
- `Behind`: a camera whose capacity stays under the rate x 0.98 for 3 s, or
  whose drop counter rises, is falling behind.

### Window (qt_app.py)

- `MainWindow.shared_fps`. The Camera section's frame-rate control writes the
  shared rate to every synced channel when a synced camera is displayed (its
  maximum is the ceiling); for an iPhone or analog camera it stays per camera.
- **Match rate** button and a one-line state beside the control ("Matching… 3 s",
  "Matched 13.0 fps: processing 14.5, camera max 19.0").
- Auto match once every synced camera is streaming, and again when the set of
  synced cameras changes. When matching ends: set the rate, flush every synced
  engine, log it.
- Falling behind on any synced camera lowers the shared rate to that camera's
  capacity x 0.9, flushes and logs it (the rate is never raised automatically;
  Match rate or a typed value raises it).
- The startup dialog's FLIR rows share one rate (changing one changes all).
- Piezo follow and auto-tune use the shared rate (fallback: the displayed
  camera's received rate when no camera is synced); follow waits while a match
  runs.

### One piezo frequency (daq.py, DAQ window)

- `DaqSettings`: `piezo_frequency_hz`, `piezo_follow_fps` and
  `piezo_phase_per_frame_deg` are shared by both triangles;
  `piezo2_frequency_hz`, `piezo2_follow_fps`, `piezo2_phase_per_frame_deg` are
  removed (old saved values are ignored by `from_dict`). Each driver keeps its
  own Bottom, Top, scale (calibrated/manual) and limits.
- Lead driver: the first switched-on triangle (Thor 1, else Thor 2). Follow
  computes the frequency from the lead's span and phase per volt.
- `synced_settings(s)`: with both triangles on and both scales known, the other
  driver's Top = its Bottom + lead span x ppv_lead / ppv_other. `problems()`,
  `plan()` and the controller use it, so every path (Apply, follow, auto-tune,
  headless) gets the same derived Top; a derived Top over that driver's safety
  limit or 10 V is refused with a sentence saying so. With a scale unknown, the
  typed Top is kept and the window says the phase per frame may differ.
- DAQ window: a "Piezo triangles (both drivers)" group holds Frequency, Follow
  the shared frame rate, Phase per frame and the follow result; each Thor group
  keeps its own levels; Thor 2's Top is read-only while derived.

### Off-piezo bug (daq.py, qt_app.py)

Cause: `_daq_event("applied")` built a phase stepper for every assigned driver,
including one switched off. When its camera was in the Phase view (which main
selects by itself when a stepper arrives), `DaqController._do_piezo` wrote
`on=True, mode=HOLD, voltage_v=…` to that driver on top of the other's
triangle. Fix: steppers only for drivers switched on in Hold mode (applied, or
saved on connect), and `_do_piezo` refuses a driver that the applied settings
have off or not in Hold.

### Checklist removal

Remove `DaqChecklistDialog`, `DaqController.arm/is_armed/checklist_done`,
`CHECKLIST_REQUIRED`, `checklist_items`, `driven_roles`, the control API's
`checklist`/`approve` actions and status fields, headless `daq_arm`. Kept
harmless for old command lines and configs: `--daq-checklist-done` (hidden,
ignored) and the config's `"arm"` key (ignored). The 0 V floor, safety limits,
readback, watchdog and 0 V on connect/close stay.

## Impact to call out

- Default frame rate: cameras still start at the requested 30 fps (clamped),
  but the automatic match changes it a few seconds later; recordings follow
  the shared rate.
- Memory: up to 512 MB of frame buffer per FLIR camera.
- When processing falls behind, the display lags by the queued frames until the
  rate is lowered (about 3 s).
- Saved DAQ settings: Thor 2's own frequency, follow and phase per frame are
  dropped; it uses the shared ones.

## Left to the builder

Wording, exact layout, constants within the stated ranges. Rapid dev (user's
choice): `py_compile` only, no new tests, no suite run.

## Amendments during the build (2026-11-29, from the user)

These replace the matching parts above.

1. **Frame-queue size**: fixed tiers of 4 GB, 2 GB, 1 GB or 512 MB per FLIR
   camera (Spinnaker allocates the whole queue when acquisition starts, so the
   size is an allocation, not a ceiling). A check when the first FLIR camera
   opens picks the largest tier whose total over the connected FLIR cameras
   fits in half the free memory; it is logged. The user can choose a tier by
   hand (Auto, 4 GB, 2 GB, 1 GB, 512 MB), saved across restarts (QSettings
   `camera/frame_buffer`; headless config `"frame_buffer"`); it applies to
   cameras opened afterwards.
2. **Control server**: `GET /acquisition` reports the shared rate, ceiling,
   Match state, frame-buffer choice and tier, and every camera's rate readings;
   `POST /acquisition` sets the rate (`rate`), starts a match (`match`) or sets
   the frame buffer (`buffer`). The piezo checkbox and follow threshold go
   through `POST /daq` (`piezo` action, settings field). CLI:
   `espi_live control acquisition ...`.
3. **Status bar**: with more than one camera, the camera, processed and other
   rate readings show every camera, grouped by camera.
4. **Piezo on/off**: one **Piezo on** checkbox for both piezos, in the main
   window's controls and in the NI DAQ window. Ticked, every assigned driver
   runs a triangle from 0 V to 9.5 V (hard-coded; nothing above 9.5 V is ever
   sent) at the one frequency the program computes from the shared frame rate:
   f = phase per frame x fps / (2 x 9.5 V x phase per volt), phase per volt
   from Thor 1's numbers (Thor 2's when Thor 1 is unassigned). Unticked, every
   output goes to 0 V. The program does every frequency check (range, the
   shared AO clock beside a sine generator) and says why when it cannot start.
   If no device is connected, ticking it connects the saved one.
   Removed: Hold and Sine modes, Bottom/Top, safety limits, Step, Phase-view
   stepping (`PiezoStepper`, `move_piezo`), Calibrate phase step's piezo, the
   piezo/camera pairing, and auto-tune. Kept per driver: the output and the
   scale numbers (calibrated volts per 90° as a typed number, or manual µm/V,
   gain, angle; default Manual). Kept shared: phase per frame (180°).
   The "derived Thor 2 span" of the design above is dropped: both spans are
   0–9.5 V, so with different calibrations Thor 2's phase per frame differs;
   the DAQ window shows it.
5. **Follow threshold**: the re-apply tolerance (was `FOLLOW_TOLERANCE` 3%) is
   a saved setting, `piezo_follow_tolerance_pct` (0.1–50 %, default 3), in
   the DAQ window and the control server.
6. The off-piezo bug disappears with the steppers; the controller no longer
   has any path that writes a held level.
