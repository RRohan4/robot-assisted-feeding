#!/usr/bin/env python3
"""Calibrate wrist-camera intrinsics (not camera-to-wrist extrinsics) with an ArUco/AprilTag marker grid.

    python scripts/calibrate_wrist_camera.py --camera /dev/video0 --marker-length-mm 23.8

Only the outside edge of one black marker is required. The dictionary, the grid layout (which marker
sits where) and the white gap between markers are all inferred from the captured views; pass
--marker-separation-mm only if you want to override the estimated gap. Markers or views that do not fit
the solution (misreads, motion blur) are dropped automatically. The raw detections are saved in the output
JSON, so a run can be recalibrated without the camera:

    python scripts/calibrate_wrist_camera.py --recalibrate config/calibration/wrist_camera_calibration.json

Controls (preview window or this terminal): Space capture view | u undo | c calibrate and save | q/Esc quit
"""

import argparse
import heapq
import json
import platform
import queue
from collections import Counter, defaultdict
from pathlib import Path

from .paths import WRIST_CALIBRATION

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from lerobot.cameras import ColorMode
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.utils.keyboard_input import TerminalKeyListener

aruco = cv2.aruco
DICTIONARIES = sorted({getattr(aruco, n): n for n in dir(aruco) if n.startswith("DICT_")}.values())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="/dev/video0", help="Camera index or device path")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--marker-length-mm", type=float, default=23.8)
    p.add_argument("--marker-separation-mm", type=float, help="Default: estimate from the views")
    p.add_argument("--dictionary", choices=DICTIONARIES, help="Default: auto-detect")
    p.add_argument("--min-markers", type=int, default=8, help="Markers required to capture a view")
    p.add_argument("--min-views", type=int, default=12, help="Views required to calibrate")
    p.add_argument("--output", type=Path, default=WRIST_CALIBRATION)
    p.add_argument(
        "--recalibrate", type=Path, help="Re-run on the detections saved in a previous output JSON"
    )
    return p.parse_args()


def local_offsets(corners, length: float):
    """Yield (index_i, index_j, top-left of j in marker i's metric frame) for every marker pair in one view."""
    square = np.array([[0, 0], [length, 0], [length, length], [0, length]], np.float32)
    flat = [c.reshape(4, 2) for c in corners]
    for i, ci in enumerate(flat):
        h = cv2.getPerspectiveTransform(ci.astype(np.float32), square)
        tops = cv2.perspectiveTransform(np.array([[c[0] for c in flat]], np.float32), h)[0]
        for j, top in enumerate(tops):
            if i != j:
                yield i, j, top


def estimate_pitch(views, length: float) -> float:
    """Median distance from each marker to its nearest axis-aligned neighbour (marker length + gap)."""
    nearest = []
    for corners, _ in views:
        best = defaultdict(lambda: np.inf)
        for i, _, off in local_offsets(corners, length):
            major, minor = sorted(np.abs(off))[::-1]
            if minor < 0.25 * major:
                best[i] = min(best[i], major)
        nearest += [d for d in best.values() if np.isfinite(d)]
    if not nearest:
        raise RuntimeError("No neighbouring markers seen; capture views showing more of the board.")
    return float(np.median(nearest))


def infer_layout(views, length: float, pitch: float) -> dict[int, tuple[int, int]]:
    """Assign each marker id an integer (column, row) from neighbour offsets, trusting the most-seen pairs first."""
    votes = defaultdict(Counter)
    for corners, ids in views:
        ids = ids.ravel()
        for i, j, off in local_offsets(corners, length):
            cell = np.rint(off / pitch)
            if np.abs(off / pitch - cell).max() < 0.2 and np.abs(cell).max() == 1:
                votes[int(ids[i])][(int(ids[j]), int(cell[0]), int(cell[1]))] += 1
    seen = Counter(int(i) for _, ids in views for i in ids.ravel())

    def walk(root: int) -> dict[int, tuple[int, int]]:
        # Maximum-spanning-tree order, so a pair seen once in a misread view cannot override well-observed pairs.
        layout, heap = {root: (0, 0)}, []

        def push(i: int) -> None:
            for (j, dc, dr), n in votes[i].items():
                heapq.heappush(heap, (-n, i, j, dc, dr))

        push(root)
        while heap:
            _, i, j, dc, dr = heapq.heappop(heap)
            if j not in layout:
                layout[j] = (layout[i][0] + dc, layout[i][1] + dr)
                push(j)
        return layout

    # Views that never overlap split the board into pieces with unknown relative offsets; keep the most-seen piece.
    pieces, placed = [], set()
    for root in sorted(seen, key=seen.get, reverse=True):
        if root not in placed:
            pieces.append(walk(root))
            placed |= pieces[-1].keys()
    return max(pieces, key=lambda piece: sum(seen[i] for i in piece))


def agrees_with_neighbours(views, layout, length: float, pitch: float):
    """Per view, flag markers whose id disagrees with where their detected neighbours place them (misreads)."""
    flags = []
    for corners, ids in views:
        ids, agree, disagree = ids.ravel().tolist(), Counter(), Counter()
        for i, j, off in local_offsets(corners, length):
            if ids[i] in layout and ids[j] in layout:
                expected = np.subtract(layout[ids[j]], layout[ids[i]])
                if np.abs(expected).max() <= 2:
                    ok = np.abs(off / pitch - expected).max() < 0.3
                    (agree if ok else disagree)[i] += 1
        flags.append([agree[k] > disagree[k] for k in range(len(ids))])
    return flags


def board_points(views, layout, length: float, pitch: float):
    square = np.array([[0, 0, 0], [length, 0, 0], [length, length, 0], [0, length, 0]], np.float32)
    object_points, image_points = [], []
    for corners, ids in views:
        keep = [k for k, i in enumerate(ids.ravel()) if int(i) in layout]
        cells = [layout[int(ids.ravel()[k])] for k in keep]
        object_points.append(
            np.concatenate([square + (c * pitch, r * pitch, 0) for c, r in cells]).astype(np.float32)
        )
        image_points.append(np.concatenate([corners[k].reshape(4, 2) for k in keep]).astype(np.float32))
    return object_points, image_points


def subset(views, keep):
    """Keep the markers where keep(view_index, marker_index) is true; drop views left with fewer than 4 markers."""
    out = []
    for v, (corners, ids) in enumerate(views):
        ks = [k for k in range(len(ids)) if keep(v, k)]
        if len(ks) >= 4:
            out.append((tuple(corners[k] for k in ks), ids[ks]))
    return out


def calibrate(views, image_size, length: float, separation: float | None):
    pitch = length + separation if separation is not None else estimate_pitch(views, length)
    layout = infer_layout(views, length, pitch)
    captured, markers = len(views), sum(len(ids) for _, ids in views)
    flags = agrees_with_neighbours(views, layout, length, pitch)
    views = subset(views, lambda v, k: flags[v][k])

    def solve(p: float):
        return cv2.calibrateCameraExtended(*board_points(views, layout, length, p), image_size, None, None)

    # One misread marker or blurred view drags the whole solution; drop markers that do not fit it and re-solve.
    for _ in range(5):
        _, matrix, distortion, rvecs, tvecs, *_ = solve(pitch)
        errors = [
            np.linalg.norm(cv2.projectPoints(o, r, t, matrix, distortion)[0].reshape(-1, 2) - i, axis=1)
            .reshape(-1, 4)
            .max(1)
            for o, i, r, t in zip(*board_points(views, layout, length, pitch), rvecs, tvecs, strict=True)
        ]
        limit = max(2.0, 4 * float(np.median(np.concatenate(errors))))
        if all(e.max() <= limit for e in errors):
            break
        views = subset(views, lambda v, k, errors=errors, limit=limit: errors[v][k] <= limit)
    kept = sum(len(ids) for _, ids in views)
    if kept < markers:
        print(
            f"Dropped {markers - kept} of {markers} marker detections ({captured - len(views)} whole views) as outliers."
        )

    if separation is None:
        # The gap is identifiable from the images: a wrong pitch bends the board model and raises the error.
        pitch = minimize_scalar(
            lambda p: solve(p)[0], bounds=(0.97 * pitch, 1.03 * pitch), method="bounded"
        ).x
    return pitch, layout, len(views), solve(pitch)


def save(args: argparse.Namespace, views, image_size, dictionary: str) -> None:
    pitch, layout, used, (rms, matrix, distortion, *_, per_view) = calibrate(
        views, image_size, args.marker_length_mm, args.marker_separation_mm
    )
    columns, rows = (max(v) - min(v) + 1 for v in zip(*layout.values(), strict=True))
    print(f"Board: {columns}x{rows} grid, {len(layout)} markers, gap {pitch - args.marker_length_mm:.2f} mm")
    args.output.write_text(
        json.dumps(
            {
                "camera": args.camera,
                "image_size": {"width": image_size[0], "height": image_size[1]},
                "board": {
                    "dictionary": dictionary,
                    "marker_length_mm": args.marker_length_mm,
                    "marker_separation_mm": pitch - args.marker_length_mm,
                    "separation_estimated": args.marker_separation_mm is None,
                    "columns": columns,
                    "rows": rows,
                    "marker_cells": {str(i): layout[i] for i in sorted(layout)},
                },
                "views": used,
                "rms_reprojection_error_px": rms,
                "mean_per_view_error_px": float(per_view.mean()),
                "camera_matrix": matrix.tolist(),
                "distortion_coefficients": distortion.ravel().tolist(),
                "detections": [
                    {"ids": ids.ravel().tolist(), "corners": [c.reshape(4, 2).tolist() for c in corners]}
                    for corners, ids in views
                ],
            },
            indent=2,
        )
    )
    print(f"Saved {args.output.resolve()} (RMS reprojection error {rms:.3f} px, {used} views)")
    if rms > 1.0:
        print(
            "WARNING: RMS above 1 px; this calibration is not usable. Recapture sharper, more varied views."
        )


def make_camera(camera_name, width, height):
    return OpenCVCamera(
        OpenCVCameraConfig(
            index_or_path=int(camera_name) if camera_name.isdecimal() else Path(camera_name),
            width=width,
            height=height,
            color_mode=ColorMode.BGR,
            # UVC modules only offer 720p+ as MJPG, and OpenCV's default backend cannot set it on a device path.
            fourcc="MJPG",
            backend=Cv2Backends.V4L2 if platform.system() == "Linux" else Cv2Backends.ANY,
        )
    )


def main() -> None:
    args = parse_args()
    if args.recalibrate:
        saved = json.loads(args.recalibrate.read_text())
        views = [
            (
                tuple(np.array(c, np.float32).reshape(1, 4, 2) for c in d["corners"]),
                np.array(d["ids"]).reshape(-1, 1),
            )
            for d in saved["detections"]
        ]
        size = saved["image_size"]
        save(args, views, (size["width"], size["height"]), saved["board"]["dictionary"])
        return

    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detectors = {
        n: aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, n)), params)
        for n in ([args.dictionary] if args.dictionary else DICTIONARIES)
    }
    camera = make_camera(args.camera, args.width, args.height)
    views = []
    # Keys work from the preview window or from this terminal (the window may not get focus under WSL).
    keys = queue.SimpleQueue()
    listener = TerminalKeyListener(keys.put)
    camera.connect()
    listener.start()
    try:
        while True:
            frame = camera.async_read()
            results = {n: d.detectMarkers(frame)[:2] for n, d in detectors.items()}
            name = max(results, key=lambda n: 0 if results[n][1] is None else len(results[n][1]))
            corners, ids = results[name]
            count = 0 if ids is None else len(ids)
            if len(detectors) > 1 and count >= args.min_markers:
                detectors = {name: detectors[name]}
                print(f"Detected dictionary: {name}")

            display = frame.copy()
            if ids is not None:
                aruco.drawDetectedMarkers(display, corners, ids)
            status = f"{name if len(detectors) == 1 else 'Searching'} | markers {count}/{args.min_markers} | views {len(views)}/{args.min_views}"
            color = (0, 220, 0) if count >= args.min_markers else (0, 165, 255)
            cv2.putText(display, status, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("Wrist camera calibration", display)

            code = cv2.waitKey(1) & 0xFF
            if code != 0xFF:
                keys.put({32: "space", 27: "esc"}.get(code, chr(code)))
            key = None if keys.empty() else keys.get_nowait()
            if key in ("q", "esc"):
                break
            if key == "space" and count < args.min_markers:
                print(f"Not captured: {count} markers visible, need {args.min_markers}.")
            elif key == "space":
                views.append((corners, ids))
                gap = estimate_pitch(views, args.marker_length_mm) - args.marker_length_mm
                print(f"Captured view {len(views)} with {count} markers (rough gap estimate {gap:.2f} mm).")
            elif key == "u" and views:
                views.pop()
                print(f"Removed last view; {len(views)} remain.")
            elif key == "c" and len(views) < args.min_views:
                print(f"Need {args.min_views} views to calibrate; have {len(views)}.")
            elif key == "c":
                save(args, views, frame.shape[1::-1], name)
                break
    finally:
        listener.stop()
        camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
