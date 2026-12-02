#!/usr/bin/env python3
"""Identify poor checkerboard views and refit saved images without deleting them.

Copy beside calibrate_camera.py. Example:
python -u refit_calibration.py --images calibration_images --trim-outliers
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from calibrate_camera import board_points, find_board, fit_calibration
from vision_io import atomic_json


class RefitFailed(ValueError):
    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def view_errors(observations, image_size, pattern, square_m):
    objects = [board_points(pattern, square_m) for _ in observations]
    rms, k, distortion, rotations, translations = cv2.calibrateCamera(
        objects, observations, tuple(image_size), None, None)
    errors = []
    for obj, observed, rv, tv in zip(objects, observations, rotations, translations):
        projected = cv2.projectPoints(obj, rv, tv, k, distortion)[0]
        errors.append(float(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=2)))))
    if not np.isfinite([rms, *errors]).all():
        raise ValueError("Non-finite calibration fit; collect a sharper and more varied image set")
    return float(rms), errors


def refit_observations(observations, image_size, filenames, pattern=(9, 6),
                       square_m=.02, source="0", trim_outliers=False, log=print):
    report = {"schema_version": 1, "accepted": False, "input_views": len(observations),
              "rounds": [], "excluded_views": [], "retained_files": [],
              "limits": {"overall_rms_px": 1.5, "worst_view_rms_px": 2.5,
                         "minimum_views": 12, "maximum_exclusions": min(3, len(observations)//5)},
              "note": "Pixel reprojection error is not physical distance accuracy. Original images are unchanged."}
    def fail(message):
        report["failure"] = message
        raise RefitFailed(message, report)
    if len(observations) != len(filenames):
        fail("Observation and filename counts differ")
    if len(observations) < 12:
        fail("Need at least 12 usable checkerboard views; collect more images")
    active = list(range(len(observations)))
    max_drops = report["limits"]["maximum_exclusions"]
    while True:
        selected = [observations[i] for i in active]
        report["retained_files"] = [filenames[i] for i in active]
        try:
            rms, errors = view_errors(selected, image_size, pattern, square_m)
        except (ValueError, cv2.error) as exc:
            fail(str(exc))
        ranked = sorted(zip(active, errors), key=lambda item: item[1], reverse=True)
        report["rounds"].append({"rms_px": rms,
            "views": [{"file": filenames[i], "rms_px": err} for i, err in ranked]})
        log(f"\nFit {len(report['rounds'])}: {len(active)} views; overall RMS {rms:.3f} px")
        log("View errors, worst first (these are pixels, not centimeters):")
        for index, error in ranked:
            log(f"  {filenames[index]:30s} {error:7.3f} px" + ("  ABOVE 2.5 px" if error > 2.5 else ""))
        worst_index, worst_error = ranked[0]
        if not trim_outliers or worst_error <= 2.5:
            break
        # Exclude only a clear individual outlier, not a broadly poor dataset.
        # At most three and at most 20% of usable views; keep at least twelve.
        if worst_error <= 2 * float(np.median(errors)):
            fail("No clearly isolated outlier. Re-capture varied, sharp views instead of dropping many images")
        if len(report["excluded_views"]) >= max_drops or len(active) <= 12:
            fail("Outlier exclusion limit reached. More good views are needed")
        report["excluded_views"].append({"file": filenames[worst_index], "rms_px_when_excluded": worst_error})
        log(f"Excluding from THIS FIT only: {filenames[worst_index]}. The original file is kept.")
        active.remove(worst_index)
    try:
        # Run ALL original gates again, including coverage, scale variety,
        # tilt about both axes, RMS, worst-view error and plausible intrinsics.
        result = fit_calibration([observations[i] for i in active], image_size,
                                 pattern, square_m, source)
    except (ValueError, cv2.error) as exc:
        fail(str(exc))
    report["accepted"] = True
    result["refit_source_files"] = report["retained_files"]
    result["refit_excluded_views"] = report["excluded_views"]
    return result, report


def load_images(folder, pattern, log=print):
    observations, filenames, skipped = [], [], []
    size = None
    for path in sorted(Path(folder).iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        log(f"Reading {path.name} ...")
        frame = cv2.imread(str(path))
        if frame is None:
            skipped.append({"file": path.name, "reason": "image unreadable"})
            continue
        actual = (frame.shape[1], frame.shape[0])
        if size is not None and actual != size:
            raise ValueError("Images have mixed resolutions; use images from the same camera mode")
        size = actual
        corners = find_board(frame, pattern)
        if corners is None:
            skipped.append({"file": path.name, "reason": "complete checkerboard not detected"})
        else:
            observations.append(corners.astype(np.float32))
            filenames.append(path.name)
    for item in skipped:
        log(f"Skipped {item['file']}: {item['reason']}")
    return observations, size, filenames, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="calibration_images")
    parser.add_argument("--source", default="0", help="Original camera source used to capture these images")
    parser.add_argument("--columns", type=int, default=9, help="Inner corners across")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners down")
    parser.add_argument("--square-mm", type=float, default=20, help="Checkerboard square size, NOT the ArUco marker size")
    parser.add_argument("--trim-outliers", action="store_true", help="Refit after excluding up to 3 clear high-error views; never delete images")
    parser.add_argument("--output", default="camera_calibration_refit.json")
    parser.add_argument("--report", default="calibration_refit_report.json", help="Diagnostic report, updated each run; not a camera calibration")
    args = parser.parse_args(argv)
    if min(args.columns, args.rows) < 3 or not 0 < args.square_mm < 1000:
        parser.error("Use at least 3 inner corners per axis and a positive finite square size")
    output, report_path = Path(args.output), Path(args.report)
    if output.resolve() == report_path.resolve():
        raise ValueError("Calibration output and diagnostic report must be different files")
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new --output filename to preserve it")
    pattern = (args.columns, args.rows)
    log = lambda message: print(message, flush=True)
    observations, size, filenames, skipped = load_images(args.images, pattern, log)
    try:
        result, report = refit_observations(observations, size, filenames,
                     pattern, args.square_mm / 1000, args.source, args.trim_outliers, log)
    except RefitFailed as exc:
        exc.report["skipped_images"] = skipped
        atomic_json(report_path, exc.report)
        print(f"\nNo new calibration saved: {exc}\nDiagnostic report: {report_path}", file=sys.stderr, flush=True)
        return 1
    report["skipped_images"] = skipped
    atomic_json(report_path, report)
    atomic_json(output, result)
    print(f"\nSaved {output}; {result['views']} retained views; RMS {result['rms_px']:.3f} px", flush=True)
    print(f"Diagnostic report: {report_path}. Review excluded images and validate distances with a ruler.", flush=True)
    print(f'Set camera_calibration_file in config.json to "{output}" (relative to config.json, or an absolute path).', flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Refit cancelled. Original images are unchanged.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, cv2.error) as exc:
        print(f"Refit error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
