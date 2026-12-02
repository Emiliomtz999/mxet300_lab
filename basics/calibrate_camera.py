#!/usr/bin/env python3
"""Calibrate a pinhole webcam over SSH using a printed 9x6-inner-corner board.

python -u calibrate_camera.py --source 0 --web
Stop delivery_vision.py first. View http://SCUTTLE-27:8081 while moving the board.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from vision_io import atomic_json
from vision_range import validate_calibration


def board_points(pattern, square_m):
    points = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    points[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    return points


def find_board(frame, pattern):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    else:
        ok, corners = cv2.findChessboardCorners(gray, pattern,
                        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, .001))
    return corners if ok else None


def fit_calibration(image_points, image_size, pattern=(9, 6), square_m=.02, source="0"):
    if len(image_points) < 12:
        raise ValueError("Need at least 12 usable, varied views; aim for 20")
    normalized = [p.reshape(-1, 2) / image_size for p in image_points]
    centers = np.array([p.mean(axis=0) for p in normalized])
    spans = np.ptp(centers, axis=0)
    areas = [abs(cv2.contourArea(np.array([p[0], p[pattern[0]-1], p[-1], p[-pattern[0]]], np.float32))) for p in normalized]
    if min(spans) < .15 or min(areas) <= 0 or max(areas) / min(areas) < 1.5:
        raise ValueError("Views lack diversity: move the board left/right/up/down and closer/farther")
    objects = [board_points(pattern, square_m) for _ in image_points]
    rms, k, d, rotations, translations = cv2.calibrateCamera(
        objects, image_points, tuple(image_size), None, None)
    per_view = []
    normals = []
    for obj, observed, rv, tv in zip(objects, image_points, rotations, translations):
        predicted = cv2.projectPoints(obj, rv, tv, k, d)[0]
        per_view.append(float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=2)))))
        normal = cv2.Rodrigues(rv)[0][:, 2]
        normals.append(normal if normal[2] >= 0 else -normal)
    if np.min(np.ptp(np.asarray(normals)[:, :2], axis=0)) < .20:
        raise ValueError("Views lack tilt: tilt the board toward/away from the camera about BOTH axes")
    if not np.isfinite(rms) or rms > 1.5 or max(per_view) > 2.5:
        raise ValueError(f"Calibration fit too poor (RMS {rms:.3f} px, worst view {max(per_view):.3f} px). Use a flat, sharp board and varied views")
    width, height = image_size
    if (not .2 * width < k[0, 0] < 5 * width or not .2 * width < k[1, 1] < 5 * width
            or not .7 < k[0, 0] / k[1, 1] < 1.3):
        raise ValueError("Implausible webcam intrinsics; check the board dimensions and capture variety")
    result = {"schema_version": 1, "model": "opencv_pinhole",
              "image_size": list(image_size), "capture_source": str(source),
              "camera_matrix": k.tolist(), "dist_coeffs": d.ravel().tolist(),
              "rms_px": float(rms), "per_view_rms_px": per_view,
              "views": len(image_points), "pattern_inner_corners": list(pattern),
              "square_size_m": square_m, "created_unix": time.time(),
              "note": "Validate range with a ruler. Same lens, focus, zoom, crop and native capture mode required."}
    return validate_calibration(result)


def capture_views(args, pattern):
    from vision_web import PreviewServer
    folder = Path(args.save_images)
    folder.mkdir(parents=True, exist_ok=False)
    capture, viewer = None, None
    observations, previous_shapes = [], []
    size = None
    try:
        if args.web:
            viewer = PreviewServer("0.0.0.0", args.web_port)
            print(f"Calibration preview: http://SCUTTLE-27:{viewer.port} (or use the Pi IP)", flush=True)
        source = int(args.source) if args.source.isdigit() else args.source
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise OSError("Cannot open camera. Stop the detector/streamer, then verify --source")
        if isinstance(source, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print("Move the FLAT board to different positions, sizes, and tilts. Hold still for each view.", flush=True)
        print("Automatic capture every >=2 seconds when a new steady board pose is visible; Ctrl+C cancels.", flush=True)
        last_save = 0
        previous = None
        steady = 0
        last_log = 0
        deadline = time.monotonic() + args.timeout
        while len(observations) < args.views:
            if time.monotonic() > deadline:
                raise TimeoutError("Calibration capture timed out; saved images remain for --images or inspection")
            ok, frame = capture.read()
            if not ok or frame is None:
                raise OSError("Camera read failed during calibration")
            actual_size = (frame.shape[1], frame.shape[0])
            if size is not None and actual_size != size:
                raise ValueError("Camera resolution changed during calibration")
            size = actual_size
            corners = find_board(frame, pattern)
            overlay = frame.copy()
            note = "Show the full checkerboard, including its white margin"
            if corners is not None:
                cv2.drawChessboardCorners(overlay, pattern, corners, True)
                norm = corners.reshape(-1, 2) / size
                motion = float(np.sqrt(np.mean((norm - previous) ** 2))) if previous is not None else float("inf")
                steady = steady + 1 if motion < .004 else 0
                previous = norm
                novel = all(np.sqrt(np.mean((norm - p) ** 2)) >= .035 for p in previous_shapes)
                margin_ok = np.min(norm) > .025 and np.max(norm) < .975
                note = "Hold still" if steady < 2 else "Move/tilt board to a new position"
                if steady >= 2 and novel and margin_ok and time.monotonic() - last_save >= 2:
                    path = folder / f"view_{len(observations)+1:02d}.png"
                    if not cv2.imwrite(str(path), frame):
                        raise OSError(f"Could not save {path}")
                    observations.append(corners.astype(np.float32))
                    previous_shapes.append(norm)
                    last_save = time.monotonic()
                    print(f"Saved {len(observations)}/{args.views}: {path}", flush=True)
                elif not margin_ok:
                    note = "Keep all board corners away from image edges"
            else:
                previous, steady = None, 0
            title = f"Calibration {len(observations)}/{args.views}: {note}"
            cv2.putText(overlay, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3)
            cv2.putText(overlay, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            if viewer:
                viewer.update({"status": f"calibrating {len(observations)}/{args.views}",
                               "target_name": "checkerboard", "frame_id": len(observations),
                               "live_source": True, "captured_unix": time.time(),
                               "stable": False, "target": None, "error": note,
                               "target_candidate_count": int(corners is not None)},
                              frame=frame, overlay=overlay)
            if time.monotonic() - last_log >= 5:
                print(title, flush=True)
                last_log = time.monotonic()
        return observations, size
    finally:
        if capture is not None:
            capture.release()
        if viewer:
            viewer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--columns", type=int, default=9, help="INNER corners across")
    parser.add_argument("--rows", type=int, default=6, help="INNER corners down")
    parser.add_argument("--square-mm", type=float, default=20, help="Measured calibration board square; NOT the 60 mm marker")
    parser.add_argument("--views", type=int, default=20)
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--web-port", type=int, default=8081)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--save-images", default="calibration_images", help="New folder; existing data is never overwritten")
    parser.add_argument("--images", help="Fit existing PNG/JPG images instead of opening the camera")
    parser.add_argument("--output", default=str(Path(__file__).with_name("camera_calibration.json")))
    args = parser.parse_args(argv)
    if (min(args.columns, args.rows) < 3 or args.views < 12
            or not 0 < args.square_mm < 1000 or not 0 < args.timeout < float("inf")
            or not 1 <= args.web_port <= 65535):
        parser.error("Use >=3 inner corners per axis, >=12 views, positive finite square size/timeout and valid port")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"{output} exists. Use a new --output filename to keep the old calibration")
    pattern = (args.columns, args.rows)
    if args.images:
        observations, size = [], None
        for path in sorted(Path(args.images).iterdir()):
            if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            actual = (frame.shape[1], frame.shape[0])
            if size is not None and actual != size:
                raise ValueError("Calibration images have mixed resolutions")
            size = actual
            corners = find_board(frame, pattern)
            if corners is not None:
                observations.append(corners.astype(np.float32))
            print(f"{path.name}: {'found' if corners is not None else 'no board'}", flush=True)
    else:
        observations, size = capture_views(args, pattern)
    result = fit_calibration(observations, size, pattern, args.square_mm / 1000, args.source)
    atomic_json(output, result)
    print(f"Saved {output}\nViews: {result['views']}; RMS: {result['rms_px']:.3f} px", flush=True)
    print("Keep camera mode/focus/zoom fixed. Now validate the 6 cm marker at ruler-measured distances.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Calibration cancelled; saved images retained.", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Calibration error: {exc}", file=sys.stderr)
        sys.exit(1)
