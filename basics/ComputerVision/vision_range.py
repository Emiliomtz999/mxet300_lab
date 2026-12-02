"""Metric ArUco range from measured marker geometry and calibrated intrinsics.

Camera axes: x right, y down, z forward. No motor imports or distance guesses.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np


def validate_calibration(data):
    if not isinstance(data, dict) or data.get("schema_version") != 1 or data.get("model") != "opencv_pinhole":
        raise ValueError("Expected an opencv_pinhole calibration, schema_version 1")
    size = data.get("image_size")
    if (not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or v < 16 for v in size)):
        raise ValueError("Calibration image_size must be [width, height] in pixels")
    k = np.asarray(data.get("camera_matrix"), dtype=np.float64)
    d = np.asarray(data.get("dist_coeffs"), dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])
            or abs(k[0, 1]) > 1e-8 or abs(k[1, 0]) > 1e-8
            or not 0 <= k[0, 2] < size[0] or not 0 <= k[1, 2] < size[1]):
        raise ValueError("Invalid calibrated camera_matrix")
    if d.ndim != 1 or d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all():
        raise ValueError("Invalid distortion coefficients")
    return data


def load_calibration(config, config_path, source=None):
    """Missing/invalid calibration disables range, not otherwise good detection."""
    filename = config.get("camera_calibration_file")
    if not filename:
        return None, "camera calibration not configured"
    path = Path(filename)
    if not path.is_absolute():
        path = Path(config_path).resolve().parent / path
    try:
        with path.open(encoding="utf-8") as stream:
            data = validate_calibration(json.load(stream))
        if source is not None and str(data.get("capture_source")) != str(source):
            return None, "camera source differs from calibration; recalibrate this source"
        return data, "loaded: " + str(path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return None, "camera calibration unavailable: " + str(exc)


def scaled_matrix(calibration, image_size, source_size=None):
    """Scale for our processing resize; reject changed native capture modes."""
    width, height = image_size
    cw, ch = calibration["image_size"]
    if source_size is not None and list(source_size) != [cw, ch]:
        raise ValueError("capture resolution changed; recalibrate in this camera mode")
    if width <= 0 or height <= 0 or abs((width / height) / (cw / ch) - 1) > .01:
        raise ValueError("image aspect ratio differs from calibration")
    k = np.array(calibration["camera_matrix"], dtype=np.float64, copy=True)
    k[0] *= width / cw
    k[1] *= height / ch
    return k


def marker_points(length):
    # ArUco corner order: decoded top-left, top-right, bottom-right, bottom-left.
    half = length / 2
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]], np.float64)


def unavailable(reason):
    return {"valid": False, "reason": reason, "range_m": None, "depth_m": None,
            "position_m": None, "reprojection_error_px": None}


def estimate_range(corners, length, calibration, image_size, source_size=None,
                   clipped=False, min_side_px=20, max_error_px=2.0):
    if calibration is None:
        return unavailable("camera not calibrated")
    if isinstance(length, bool) or not isinstance(length, (float, int)) or not math.isfinite(length) or length <= 0:
        return unavailable("marker_length_m not configured")
    if clipped:
        return unavailable("marker touches image edge")
    try:
        points = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        if not np.isfinite(points).all():
            return unavailable("invalid marker corners")
        if not cv2.isContourConvex(points.astype(np.float32).reshape(-1, 1, 2)):
            return unavailable("invalid marker quadrilateral")
        sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        if min(sides) < min_side_px:
            return unavailable("marker too small or too tilted for range")
        if (points < 1).any() or (points[:, 0] >= image_size[0] - 1).any() or (points[:, 1] >= image_size[1] - 1).any():
            return unavailable("marker touches image edge")
        k = scaled_matrix(calibration, image_size, source_size)
        distortion = np.asarray(calibration["dist_coeffs"], dtype=np.float64)
        objects = marker_points(length)
        solutions = []
        # IPPE exposes both planar solutions. Iterative also handles exactly
        # frontal cases where a particular IPPE implementation can degenerate.
        if hasattr(cv2, "SOLVEPNP_IPPE_SQUARE"):
            result = cv2.solvePnPGeneric(objects, points, k, distortion,
                                         flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if result[0]:
                solutions.extend(zip(result[1], result[2]))
        ok, rv, tv = cv2.solvePnP(objects, points, k, distortion,
                                 flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            solutions.append((rv, tv))
        accepted = []
        for rv, tv in solutions:
            if not np.isfinite(rv).all() or not np.isfinite(tv).all():
                continue
            rotation = cv2.Rodrigues(rv)[0]
            if np.min((rotation @ objects.T + tv.reshape(3, 1))[2]) <= 0:
                continue
            projected = cv2.projectPoints(objects, rv, tv, k, distortion)[0].reshape(4, 2)
            error = float(np.sqrt(np.mean(np.sum((projected - points) ** 2, axis=1))))
            accepted.append((error, tv.reshape(3)))
        if not accepted:
            return unavailable("no valid forward pose")
        accepted.sort(key=lambda item: item[0])
        error, position = accepted[0]
        if error > max_error_px:
            return unavailable("pose reprojection error too high")
        distance = float(np.linalg.norm(position))
        for other_error, other_position in accepted[1:]:
            if other_error <= error + .25 and abs(np.linalg.norm(other_position) / distance - 1) > .10:
                return unavailable("planar pose distance ambiguous")
        return {"valid": True, "reason": "ok", "range_m": distance,
                "depth_m": float(position[2]), "position_m": position.tolist(),
                "reprojection_error_px": error}
    except (ValueError, TypeError, cv2.error) as exc:
        return unavailable(str(exc))
