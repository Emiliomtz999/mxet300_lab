"""Camera-only target detection. No motor, wheel, or claw imports.

Coordinates: origin at image top-left; x grows right and y grows down.
Color profiles describe appearance, not semantic object identity.
"""
from copy import deepcopy
import json
import math

import cv2
import numpy as np

from vision_range import estimate_range


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    return config


def _number(value, lower, upper, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not lower <= value <= upper):
        raise ValueError(f"{name} must be between {lower} and {upper}")


def validate_config(config):
    if config.get("schema_version") != 1 or not config.get("profiles"):
        raise ValueError("Expected schema_version 1 and at least one profile")
    for name in ("processing_width", "stable_frames", "alignment_frames"):
        value = config[name]
        _number(value, 1, 4096, name)
        if not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    _number(config["max_frame_age_s"], 0.01, 10, "max_frame_age_s")
    _number(config["max_frame_gap_s"], 0.01, 10, "max_frame_gap_s")
    _number(config["max_center_step"], 0.001, 1, "max_center_step")
    _number(config["max_size_ratio"], 1.01, 10, "max_size_ratio")
    _number(config["max_fps"], 1, 120, "max_fps")
    if config.get("horizontal_fov_deg") is not None:
        _number(config["horizontal_fov_deg"], 1, 179, "horizontal_fov_deg")
    if config.get("camera_calibration_file") is not None and not isinstance(config["camera_calibration_file"], str):
        raise ValueError("camera_calibration_file must be a path string or null")
    for name, profile in config["profiles"].items():
        if profile["method"] not in ("color", "aruco"):
            raise ValueError(f"Unknown detection method for {name}")
        if profile["method"] == "color":
            if not profile["hsv_ranges"]:
                raise ValueError(f"No HSV range for {name}")
            for bounds in profile["hsv_ranges"]:
                if len(bounds) != 2 or any(len(v) != 3 for v in bounds):
                    raise ValueError("HSV range must be [[H,S,V], [H,S,V]]")
                for values in bounds:
                    for i, maximum in enumerate((179, 255, 255)):
                        _number(values[i], 0, maximum, "HSV component")
                        if not isinstance(values[i], int):
                            raise ValueError("HSV components must be integers")
                if bounds[0][1] > bounds[1][1] or bounds[0][2] > bounds[1][2]:
                    raise ValueError("S and V minimums cannot exceed maximums")
            kernel = profile["morphology_kernel"]
            if not isinstance(kernel, int) or kernel < 1 or kernel % 2 != 1:
                raise ValueError("morphology_kernel must be a positive odd integer")
            low, high = profile["aspect_ratio"]
            _number(low, 0.01, 100, "aspect_ratio minimum")
            _number(high, low, 100, "aspect_ratio maximum")
            _number(profile["min_solidity"], 0, 1, "min_solidity")
        else:
            if not isinstance(profile["marker_id"], int) or profile["marker_id"] < 0:
                raise ValueError("marker_id must be a nonnegative integer")
            if profile.get("marker_length_m") is not None:
                _number(profile["marker_length_m"], .001, 10, "marker_length_m")
        _number(profile["min_area_fraction"], 0.000001, 1, "min_area_fraction")
        _number(profile["max_area_fraction"], profile["min_area_fraction"], 1,
                "max_area_fraction")
        pickup = profile.get("pickup")
        if pickup is not None:
            _number(pickup["image_aspect_ratio"], 0.1, 10, "pickup.image_aspect_ratio")
            for key in ("center_x", "center_y", "width_fraction"):
                _number(pickup[key], 0.001, 0.999, f"pickup.{key}")
            for key in ("x_tolerance", "y_tolerance", "width_relative_tolerance"):
                _number(pickup[key], 0.001, 0.5, f"pickup.{key}")


def resize_frame(frame, maximum_width):
    """Preserve aspect ratio; never rely on a camera accepting set(width)."""
    height, width = frame.shape[:2]
    if width <= maximum_width:
        return frame
    new_height = max(1, round(height * maximum_width / width))
    return cv2.resize(frame, (maximum_width, new_height), interpolation=cv2.INTER_AREA)


def hsv_mask(hsv, ranges):
    """Accept multiple ranges and Hmin > Hmax for a red hue wrap around 179/0."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        if lower[0] <= upper[0]:
            part = cv2.inRange(hsv, tuple(lower), tuple(upper))
        else:
            part = cv2.bitwise_or(
                cv2.inRange(hsv, (lower[0], lower[1], lower[2]),
                            (179, upper[1], upper[2])),
                cv2.inRange(hsv, (0, lower[1], lower[2]), tuple(upper)))
        mask = cv2.bitwise_or(mask, part)
    return mask


def aruco_dictionary(name):
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("This OpenCV build lacks ArUco; use color mode or a contrib build")
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown ArUco dictionary: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


class Detector:
    """Find target candidates; report other ArUco IDs as observations only."""
    def __init__(self, config, target_name, calibration=None):
        validate_config(config)
        self.config = deepcopy(config)
        self.target_name = target_name
        self.profile = self.config["profiles"][target_name]
        self.calibration = calibration
        self.observed_markers = []
        self.aruco = None
        if self.profile["method"] == "aruco":
            dictionary = aruco_dictionary(self.profile["dictionary"])
            if self.profile["marker_id"] >= len(dictionary.bytesList):
                raise ValueError("marker_id is outside the selected dictionary")
            # Support both the newer and the older Raspberry Pi OpenCV APIs.
            if hasattr(cv2.aruco, "ArucoDetector"):
                parameters = cv2.aruco.DetectorParameters()
                parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                self.aruco = cv2.aruco.ArucoDetector(dictionary, parameters)
            else:
                self.aruco = dictionary

    def _candidate(self, contour, image_shape, marker_id=None):
        height, width = image_shape[:2]
        area = float(cv2.contourArea(contour))
        area_fraction = area / (width * height)
        profile = self.profile
        if not profile["min_area_fraction"] <= area_fraction <= profile["max_area_fraction"]:
            return None
        x, y, w, h = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            return None
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = area / hull_area if hull_area else 0
        if profile["method"] == "color":
            if not profile["aspect_ratio"][0] <= w / h <= profile["aspect_ratio"][1]:
                return None
            if solidity < profile["min_solidity"]:
                return None
        fov = self.config.get("horizontal_fov_deg")
        bearing = None
        if fov is not None:
            focal_px = width / (2 * math.tan(math.radians(fov) / 2))
            bearing = math.atan((cx - (width - 1) / 2) / focal_px)
        pickup = profile.get("pickup")
        reference_x = pickup["center_x"] if pickup else 0.5
        return {
            "name": self.target_name,
            "method": profile["method"],
            "marker_id": marker_id,
            "bbox_px": [x, y, w, h],
            "center_px": [cx, cy],
            "center_norm": [cx / width, cy / height],
            "width_fraction": w / width,
            "area_fraction": area_fraction,
            "solidity": solidity,
            "horizontal_error": cx / width - reference_x,
            "bearing_rad": bearing,
            "clipped": bool(x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1),
        }

    def detect(self, frame, source_size=None):
        """Return target candidates only; observed_markers records this frame's IDs."""
        profile = self.profile
        self.observed_markers = []
        candidates = []
        mask = None
        if profile["method"] == "color":
            mask = hsv_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), profile["hsv_ranges"])
            kernel = np.ones((profile["morphology_kernel"],) * 2, dtype=np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            for contour in contours:
                candidate = self._candidate(contour, frame.shape)
                if candidate is not None:
                    candidates.append(candidate)
        else:
            if hasattr(self.aruco, "detectMarkers"):
                corners, ids, _ = self.aruco.detectMarkers(frame)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(frame, self.aruco)
            if ids is not None:
                for points, marker_id in zip(corners, ids.flatten()):
                    marker_id = int(marker_id)
                    corner_points = points.reshape(4, 2).astype(np.float32)
                    x, y, w, h = cv2.boundingRect(corner_points)
                    observation = {
                        "marker_id": marker_id,
                        "dictionary": profile["dictionary"],
                        "corners_px": corner_points.tolist(),
                        "bbox_px": [x, y, w, h],
                        "center_px": corner_points.mean(axis=0).tolist(),
                        "is_target_id": marker_id == profile["marker_id"],
                        "accepted_target": False,
                    }
                    self.observed_markers.append(observation)
                    if int(marker_id) == profile["marker_id"]:
                        contour = points.reshape(-1, 1, 2).astype(np.float32)
                        candidate = self._candidate(contour, frame.shape, int(marker_id))
                        if candidate is not None:
                            observation["accepted_target"] = True
                            candidate["corners_px"] = points.reshape(4, 2).tolist()
                            candidate["distance"] = estimate_range(
                                points, profile.get("marker_length_m"), self.calibration,
                                (frame.shape[1], frame.shape[0]), source_size,
                                clipped=candidate["clipped"])
                            candidates.append(candidate)
        return sorted(candidates, key=lambda item: item["area_fraction"], reverse=True), mask


class Tracker:
    """Consecutive-frame validation; ambiguity/loss clears every pickup flag."""
    def __init__(self, config, target_name, calibration=None):
        self.detector = Detector(config, target_name, calibration)
        self.config = self.detector.config
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_time = None
        self.detection_streak = 0
        self.alignment_streak = 0

    def empty(self, status):
        self.reset()
        return {"status": status, "target_name": self.detector.target_name,
                "method": self.detector.profile["method"], "target_visible": False,
                "stable": False, "stable_frames": 0, "alignment_frames": 0,
                "ambiguous": False, "target_candidate_count": 0, "target": None,
                "pickup_calibrated": self.detector.profile.get("pickup") is not None,
                "aligned_for_pickup": False, "candidates": [],
                "observed_markers": [], "observed_marker_ids": []}

    def update(self, frame, captured_monotonic, source_size=None):
        candidates, mask = self.detector.detect(frame, source_size)
        # Auxiliary observations never enter candidates or the pickup state machine.
        observations = {
            "observed_markers": deepcopy(self.detector.observed_markers),
            "observed_marker_ids": sorted({m["marker_id"] for m in self.detector.observed_markers}),
        }
        if len(candidates) != 1:
            state = self.empty("ambiguous" if candidates else "target_lost")
            state.update(ambiguous=len(candidates) > 1,
                         target_candidate_count=len(candidates), candidates=candidates)
            state.update(observations)
            return state, mask
        target = candidates[0]
        continuous = False
        if self.previous is not None:
            distance = math.dist(target["center_norm"], self.previous["center_norm"])
            size_ratio = target["width_fraction"] / self.previous["width_fraction"]
            gap = captured_monotonic - self.previous_time
            continuous = (0 < gap <= self.config["max_frame_gap_s"]
                          and distance <= self.config["max_center_step"]
                          and 1 / self.config["max_size_ratio"] <= size_ratio <= self.config["max_size_ratio"])
        if not continuous:
            self.detection_streak = 0
            self.alignment_streak = 0
        self.detection_streak += 1
        pickup = self.detector.profile.get("pickup")
        geometrically_aligned = False
        if pickup and not target["clipped"]:
            cx, cy = target["center_norm"]
            geometrically_aligned = (
                abs((frame.shape[1] / frame.shape[0]) / pickup["image_aspect_ratio"] - 1) <= 0.01
                and abs(cx - pickup["center_x"]) <= pickup["x_tolerance"]
                and abs(cy - pickup["center_y"]) <= pickup["y_tolerance"]
                and abs(target["width_fraction"] / pickup["width_fraction"] - 1)
                <= pickup["width_relative_tolerance"])
        self.alignment_streak = self.alignment_streak + 1 if geometrically_aligned else 0
        stable = self.detection_streak >= self.config["stable_frames"]
        aligned = bool(stable and self.alignment_streak >= self.config["alignment_frames"])
        self.previous = target
        self.previous_time = captured_monotonic
        state = {"status": "aligned" if aligned else "tracking" if stable else "acquiring",
                 "target_name": self.detector.target_name, "method": target["method"],
                 "target_visible": True, "stable": stable,
                 "stable_frames": self.detection_streak,
                 "alignment_frames": self.alignment_streak, "ambiguous": False,
                 "target_candidate_count": 1, "target": target,
                 "pickup_calibrated": pickup is not None,
                 "aligned_for_pickup": aligned, "candidates": candidates}
        state.update(observations)
        return state, mask


def annotate(frame, state):
    output = frame.copy()
    for marker in state.get("observed_markers", []):
        if marker["accepted_target"]:
            continue  # Existing target rendering below keeps its tracking colors.
        points = np.rint(marker["corners_px"]).astype(np.int32).reshape(-1, 1, 2)
        color = (160, 160, 160) if marker["is_target_id"] else (255, 180, 0)
        cv2.polylines(output, [points], True, color, 2)
        x, y, _, _ = marker["bbox_px"]
        label = f'ID {marker["marker_id"]}: ' + ("filtered" if marker["is_target_id"] else "observed")
        origin = (max(0, x), max(12, y - 6))
        cv2.putText(output, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 3)
        cv2.putText(output, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    for target in state["candidates"]:
        x, y, w, h = target["bbox_px"]
        color = (0, 180, 255) if state["ambiguous"] else (0, 255, 0)
        cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.circle(output, tuple(round(v) for v in target["center_px"]), 3, color, -1)
        if target.get("marker_id") is not None:
            label = f'ID {target["marker_id"]}: target'
            origin = (max(0, x), max(12, y - 6))
            cv2.putText(output, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 3)
            cv2.putText(output, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    text = f'{state["target_name"]}: {state["status"]}'
    cv2.putText(output, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(output, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    distance = (state.get("target") or {}).get("distance")
    if state.get("stable") and distance and distance["valid"]:
        text = f"Range {distance['range_m'] * 100:.1f} cm | Z {distance['depth_m'] * 100:.1f} cm"
        cv2.putText(output, text, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 3)
        cv2.putText(output, text, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
    return output
