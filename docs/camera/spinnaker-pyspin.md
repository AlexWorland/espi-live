# Spinnaker SDK and PySpin coding context

## Model of the SDK

Spinnaker uses GenICam node maps for configuration and an acquisition engine for
streamed image buffers. PySpin exposes both the generic node-map API and
QuickSpin-style camera properties. Prefer a cached, checked node handle when a
feature must work across firmware variations; QuickSpin properties are concise
when the property is known to exist.

The relevant node maps are:

- `cam.GetNodeMap()` — camera GenICam features.
- `cam.GetTLDeviceNodeMap()` — transport-layer device identity/information.
- `cam.GetTLStreamNodeMap()` — host stream settings, including buffer handling.

## Required ownership and lifecycle

Use this ordering and make cleanup exception-safe:

1. `system = PySpin.System.GetInstance()`; then `cam_list = system.GetCameras()`.
2. Get a camera, call `cam.Init()`, and configure writable nodes.
3. Call `cam.BeginAcquisition()`.
4. Repeatedly call `cam.GetNextImage(timeout_ms)`.
5. In an inner `finally`, call `cam.EndAcquisition()` only if acquisition began.
6. In an outer `finally`, call `cam.DeInit()` only if initialization completed;
   release camera references with `del cam`; clear the camera list; finally call
   `system.ReleaseInstance()`.

Never retain a camera-owned image buffer without releasing it. Every successful
`GetNextImage()` needs `image.Release()` in a `finally`, including incomplete or
failed frames. `Image.IsIncomplete()` and/or `GetImageStatus()` must be checked
before processing. A timeout is preferable to an unbounded wait in an
interactive application.

`image.GetNDArray()` can reference SDK-managed memory. Call `.copy()` before
releasing the image if the NumPy data must outlive that image buffer. Likewise,
if a converted `Image` is used, release the converted image after making a safe
copy or completing immediate processing.

## Node-access patterns

Retrieve and cast generic nodes by type, then verify access before using them:

```python
node = PySpin.CFloatPtr(cam.GetNodeMap().GetNode("ExposureTime"))
if PySpin.IsReadable(node) and PySpin.IsWritable(node):
    value = max(node.GetMin(), min(requested_us, node.GetMax()))
    node.SetValue(value)
```

For enumerations, verify both the enumeration node and the desired entry:

```python
node = PySpin.CEnumerationPtr(nodemap.GetNode("AcquisitionMode"))
entry = PySpin.CEnumEntryPtr(node.GetEntryByName("Continuous"))
if PySpin.IsWritable(node) and PySpin.IsReadable(entry):
    node.SetIntValue(entry.GetValue())
```

Cache nodes outside the frame loop; repeated node-map lookups add unnecessary
per-frame work. Treat unavailable/read-only nodes as a capability difference,
not an exceptional condition, unless the requested feature is mandatory.

## macOS (source checkout)

FLIR's macOS PySpin wheels ship inside `Spinnaker-4.4.0.246.dmg` (its `.pkg` has `pyspin-38/39/310/312` sub-packages; the app uses `cp312-macosx_14_0_arm64`). There is no macOS wheel on PyPI or as a separate download. `_PySpin.cpython-312-darwin.so` links `/usr/local/lib/libSpinnaker.4.dylib`, `libSpinUpdate.4.dylib` and `libSpinVideo.4.dylib` by absolute path; those link the GenApi `*_clang140_v3_0` libraries by `@rpath`, Homebrew `libomp` and `libusb`, and `ffmpeg@6` (`libSpinVideo`).

- The private SDK repo carries an unchanged copy in `spinnaker-4.4/macos-arm64/` (`lib/`, `gentl/`, the wheel). `spinnaker_runtime.prepare()`, called by `camera.load_pyspin()`, `ctypes`-loads `lib/` with `RTLD_GLOBAL` in dependency order; dyld then reuses those images for the wheel's `/usr/local/lib/...` and `@rpath/...` references. No `DYLD_LIBRARY_PATH`, install or re-signing is needed.
- `System.GetInstance()` fails with error -1012 ("Could not load producer") unless `SPINNAKER_GENTL64_CTI` names `Spinnaker_GenTL.cti`. FLIR's installer sets it only in `~/.zprofile`; `prepare()` sets it (and `GENICAM_GENTL64_PATH`) when missing, for the copy or for a FLIR install.
- A clone without its LFS files has pointer text instead of libraries; `prepare()` says to run `git lfs pull --include="spinnaker-4.4/macos-arm64/**"`. A missing Homebrew library is reported with the library that needed it. Either way the app runs on without FLIR cameras.
- Spinnaker 4.4 on macOS needs macOS 14 or later. GigE cameras also need the network tuning in the dmg's README (jumbo frames, `gev_nettweak`); the lab's Blackflys are USB3.

## Local and official references

- Start with the matching local vendor example in
  `third_party/flir-spinnaker-4.2/Examples/Python3/` (`Acquisition.py`, `Trigger.py`,
  `BufferHandling.py`, `ImageFormatControl.py`, and the `*_QuickSpin.py`
  variants).
- Python guide: <https://softwareservices.flir.com/Spinnaker/4.4/guides/python-programmer-guide.html>
- Python getting-started acquisition and buffer-lifetime guidance: <https://softwareservices.flir.com/Spinnaker/4.4/getting-started/python.html>
- Core GenICam/node-map guide: <https://softwareservices.flir.com/Spinnaker/4.4/guides/programmer-guide.html>

