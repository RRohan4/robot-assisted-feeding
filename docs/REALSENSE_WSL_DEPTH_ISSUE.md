# RealSense D435 in WSL2: V4L2 capture failure and working RSUSB backend

Status as of 2026-10-26: depth, IR, and colour streaming work using the RSUSB
backend installed in the project's `.venv`. The default V4L2 backend still
fails on this WSL kernel/USB-IP path. Firmware is now **5.17.0.10**.

## Resolution

The decisive comparison used the same firmware, camera, cable, port, SDK
version, and usbipd attachment:

| Backend in WSL | Result |
| --- | --- |
| V4L2, normal user | Depth timed out. |
| V4L2, root | Depth timed out. |
| RSUSB, root | Three depth start/stop cycles passed, 60 frames each. |
| RSUSB, normal user | Three colour+depth cycles and three paired-IR cycles passed, 60 framesets each. |
| Installed RSUSB, normal user | All four streams together with `rs.align` passed 300 framesets in 10.68 s. Unique frames: depth 299, IR1 298, IR2 298, colour 300. Aligned depth was 85–86% valid in this scene. |
| Installed RSUSB, after detach/reattach | Two further depth start/stop cycles passed, 60 frames each, as the normal user. |

This isolates the reproduced **capture failure to the V4L2/uvcvideo path over
USB/IP**. The precise kernel/usbipd defect has not been identified. USB/IP can
carry the simultaneous streams through RSUSB, so generic bandwidth exhaustion
does not explain the reproduced failure. The firmware update alone did not
resolve it, and disabling autosuspend did not help.

Installed changes:

- Firmware upgraded from 5.8.15 to the SDK-matched 5.17.0.10, with a full
  pre-update flash backup retained.
- Built upstream SDK tag `v2.56.5` (commit prefix `38a4144`) with
  `FORCE_RSUSB_BACKEND=ON`, `BUILD_PYTHON_BINDINGS=ON`, DDS/examples/tools off,
  and the project's Python 3.12.14 interpreter and development files.
- Replaced only `.venv/lib/python3.12/site-packages/pyrealsense2/`'s core Python
  extension, retaining the original binary for rollback. Added its matching
  `librealsense2.so.2.56` beside it. The extension's runtime library path is
  `$ORIGIN`, so the installation does not depend on `/tmp`.
- Added `/etc/udev/rules.d/99-feeding-realsense.rules`, granting `plugdev`
  read/write USB access only to vendor `8086`, product `0b07`, USB serial
  `739213021817`. Normal project use requires no root privileges.
- Restored the USB runtime power policy to its original `auto` setting.

Use the project's existing `.venv/bin/python` normally. Restart Python
processes that imported the old SDK. Reinstalling the PyPI wheel or recreating
the venv will replace this locally built backend. Saved binaries can be
reapplied, or the original V4L2 binary restored, with:

```bash
.venv/bin/python outputs/realsense-diagnosis-2026-10-26/switch_backend.py rsusb
# To restore the original capture backend:
.venv/bin/python outputs/realsense-diagnosis-2026-10-26/switch_backend.py v4l2
```

Repeat the simultaneous-stream check with:

```bash
.venv/bin/python outputs/realsense-diagnosis-2026-10-26/stress.py
```

These results cover short captures and repeated stream restarts; they are not
an hours-long reliability test or proof that every USB hotplug issue is fixed.
An immediate detach/reattach attempt raced with removal of the old virtual USB
device and failed. Recovery succeeded by stopping the auto-attach monitor,
detaching, allowing 4 s for cleanup, attaching again, and allowing 4 s for
enumeration. After successful capture, the auto-attach monitor was restored.
The camera is left attached on Windows busid `2-14`.

## Live diagnosis, 2026-10-26

Controlled comparison with SDK 2.56.5.9235, the same camera, port, cable,
640x480 Z16 at 30 fps, and original firmware 5.8.15:

| Path | Result |
| --- | --- |
| Native Windows Python SDK | Three successful start/stop cycles, 60 depth frames each; first frame in 0.51–0.56 s; 68–69% valid depth in this scene. |
| WSL V4L2 SDK, after Windows test | First depth start timed out after 5 s; zero frames. Kernel logged video completion status `-62`, then UVC `SET_CUR` timeouts (`-110`). Camera became unavailable on Windows and needed replugging. |

This localizes the reproduced failure to the WSL capture path or its interaction
with the old firmware. It does **not** establish a usbipd defect, or eliminate
intermittent physical faults. In this comparison, a fresh attach did not make
the first depth stream work.

The SDK serial is **801212071312**. **739213021817** is the camera's
`firmware_update_id`, not its normal SDK serial.

Firmware 5.8.15 has a documented V4L2 compatibility problem: the official
[SDK 2.16.1 release notes](https://github.com/realsenseai/librealsense/wiki/Release-Notes/5f623657988dbaa02a5de49b40befadc6da389a7)
warn that stricter uvcvideo buffer overflow handling requires updating this
firmware. The [SDK 2.56.5 supported camera table](https://github.com/realsenseai/librealsense/releases/tag/v2.56.5)
lists firmware 5.17.0.10 or later for D400 cameras. This is concrete evidence
for a compatibility issue, but a post-update comparison is needed to determine
whether it explains this failure.

Firmware repair and backend comparison:

- Created a full 2,097,152-byte flash backup on native Windows before updating.
- Downloaded the vendor's `D4XX_FW_Image-5.17.0.10.bin` and verified its SHA-1
  against `common/fw/CMakeLists.txt` in SDK tag `v2.56.5`:
  `e7a67224fd0bd823df03dc7f1135a59db93746fd`.
- The camera's SDK firmware compatibility check passed.
- Applied the signed image through native Windows Python SDK. The update
  reached 100% and returned successfully. A physical reconnect was required
  after it remained in DFU mode for at least 30 s. Firmware **5.17.0.10** was
  subsequently verified through the SDK.
- Native Windows depth passed another three start/stop cycles (180 frames).
- WSL V4L2 depth still timed out on its first start, although the camera stayed
  attached this time. The firmware mismatch was real but updating it alone
  did **not** fix this capture failure.
- Setting only this USB device's runtime power policy to `on` also failed to
  fix depth. Restored the original `auto` policy after testing.
- Paired IR delivered 60 frame pairs in about 17 s (frame number 504 at the
  end), showing substantial loss. A second cycle did not complete within the
  diagnostic process timeout.
- V4L2 depth also failed as root, ruling out normal-user permissions as the
  explanation for that backend's failure.
- The isolated SDK 2.56.5 RSUSB build passed the comparisons above and was
  installed in the project virtualenv.

Local logs, the probe script, and the pre-update flash backup are retained in
`outputs/realsense-diagnosis-2026-10-26/` (git-ignored). Backup SHA-256:
`93dd51eb7ac81d1bd2e1285a5bb48621eef93e9899096f88195be6ca244aa8e7`.

The camera auto-attach process was stopped for the native Windows comparison;
the robot's CH343 USB attachment was left in place.

## Original setup and observations before repair

- Laptop: ThinkPad P14s, Windows host, WSL2 Ubuntu, kernel `6.18.33.2-microsoft-standard-WSL2`, networking mode `mirrored`.
- Camera: Intel RealSense D435, USB `8086:0b07`, serial `739213021817`, firmware **5.8.15** (SDK reports recommended **5.17.0.10**).
- Passed to WSL with usbipd-win: `usbipd attach --wsl --busid <id> --auto-attach` (busid has been 2-13, then 2-14 after a port change).
- Host SDK: `~/feeding/.venv`, pip `pyrealsense2 2.56.5.9235` (V4L2 backend, uses the kernel `uvcvideo` driver).
- Enumerates in WSL at **5000M (USB 3)** on the `vhci_hcd` 10000M root hub; 5 uvcvideo interfaces; `/dev/video*` nodes appear (depth node lists `Z16`, IR node lists `GREY/UYVY/Y8I/Y12I`). User is in groups `video` and `plugdev`.
- An older project script, `experiments/realsense_ik.py` (colour+depth 640x480@30), worked on this camera in the past.

## Symptoms

- `color` alone: works every time, on every port.
- `depth` (Z16), alone or with colour: usually `RuntimeError: Frame didn't arrive within 5000/10000`. Often the camera then **disappears from the Windows host itself** — usbipd logs
  `Device 2-14 is now detached` / `Device BUSID 2-14 is not available on host`, at the exact second streaming starts. Sometimes it needs a physical replug to come back.
- Raw V4L2 bypassing librealsense also gets **zero** depth frames:
  `v4l2-ctl -d /dev/videoN --set-fmt-video=width=640,height=480,pixelformat='Z16 ' --stream-mmap --stream-count=10` hangs. Even 480x270 @ 6 fps fails. So it is below librealsense.
- Depth with the IR emitter disabled (`emitter_enabled=0`): 0 frames, but the device stayed attached that time.
- IR only (`infrared` 1 and 2, Y8 640x480@30): **worked** right after a fresh replug (60 frames, extrinsics read: baseline 0.04998 m, fx 390.69). Raw V4L2 on the IR node also produced frames once.
- Colour + IR1 + IR2 together: timed out and dropped the device.
- After that, colour alone worked; then IR alone **failed** with the device still attached.

## What worked once

After moving the camera to a different laptop port, colour+depth 640x480@30 with `rs.align` streamed 60 frames with plausible depth (84% valid, hand/gripper close, wall about 2 m). Later attempts (camera repositioned, busid 2-14) failed again.

## Observed pattern / hypotheses (not yet confirmed)

1. **First stream after a fresh attach works; later restarts of the stereo module fail.** Every success came right after a replug or re-attach. That suggests usbipd/vhci mishandling a UVC interface re-configuration (alt-setting/endpoint reset) on the stereo module.
2. **Power/brown-out at stream start.** The device leaves the Windows bus when depth starts, and the emitter-off run did not drop it. Hubs, front ports and long cables are suspects. USB speed itself is fine.
3. **Outdated firmware 5.8.15 vs SDK 2.56** (recommended 5.17.0.10). The SDK may send commands old firmware mishandles. Raw V4L2 failing argues against a pure SDK issue, but firmware could still matter.
4. Bandwidth through usbipd for multiple simultaneous streams (colour+IR+IR dropped).

## Original suggested next steps (historical)

- Test hypothesis 1: replug, attach, start depth once (works?), stop, start again (fails?). Repeat for IR. Capture `sudo dmesg | tail -60` after each failure (uvcvideo/usb disconnect messages).
- Compare on Windows natively (detach from WSL, run RealSense Viewer/`rs-enumerate-devices`): does depth start/stop/restart reliably there? If yes, the problem is the usbipd path.
- Update firmware to 5.17.0.10 via RealSense Viewer on Windows (camera detached from WSL), then retest.
- Try a powered USB 3 port, a short Intel cable, no hub.
- Try librealsense built with `-DFORCE_RSUSB_BACKEND=ON` (libusb userspace backend, bypasses uvcvideo). It is often recommended for VMs and WSL.
- If WSL can't be made reliable: run the camera on the Windows side (pyrealsense2 for Windows) and send frames into WSL over a socket, or use a native Linux machine.

## Workarounds in the project

- External-camera calibration (`src/feeding/external_camera.py`) is colour-only: clicked gripper-tip pixels + FK, solved by reprojection, so it does not need depth.
- Laptop-side stereo from IR1/IR2 with OpenCV SGBM was tried. It is fine on mid/far surfaces (40–225 ms per frame), but the near-table region is noisy where the projector dots dominate. It is not yet a replacement for on-chip depth.
