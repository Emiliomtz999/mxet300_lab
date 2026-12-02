"""Atomic status publishing and a conservative same-Pi consumer (standard library only)."""
import json
import math
import os
from pathlib import Path
import tempfile
import time


def boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def atomic_json(path, value, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False, encoding="utf-8") as stream:
            temp_path = stream.name
            json.dump(value, stream, allow_nan=False, indent=2)
            stream.write("\n")
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)


def read_target(path, expected_target, max_age_s=0.5, now_monotonic=None):
    """Return (usable observation, reason), or (None, reason).

    Call on EVERY control-loop iteration; never cache the last good target.
    This uses the same host's monotonic clock. For remote control, implement a
    separate receiver watchdog and a defined transport/timestamp protocol.
    """
    now = time.monotonic() if now_monotonic is None else now_monotonic
    try:
        with open(path, encoding="utf-8") as stream:
            state = json.load(stream)
        if state["schema_version"] != 1 or state["target_name"] != expected_target:
            return None, "wrong_schema_or_target"
        # Image-only diagnostics are deliberately not live robot observations.
        if state.get("live_source") is not True:
            return None, "offline_source"
        local_boot = boot_id()
        if local_boot is not None and state.get("boot_id") != local_boot:
            return None, "different_boot"
        stamp = state["captured_monotonic"]
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            return None, "invalid_timestamp"
        age = now - stamp
        if not 0 <= age <= max_age_s:
            return None, "stale_frame"
        if (state["status"] not in ("tracking", "aligned")
                or state["stable"] is not True or state["target_visible"] is not True
                or state["ambiguous"] is not False or state["target_candidate_count"] != 1):
            return None, state.get("status", "unusable")
        target = state["target"]
        if target["name"] != expected_target:
            return None, "wrong_target"
        for value in target["center_norm"]:
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                return None, "invalid_center"
        if len(target["center_norm"]) != 2:
            return None, "invalid_center"
        for key in ("width_fraction", "horizontal_error"):
            value = target[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return None, "invalid_geometry"
        if not 0 < target["width_fraction"] <= 1 or not -1 <= target["horizontal_error"] <= 1:
            return None, "invalid_geometry"
        if not isinstance(state["aligned_for_pickup"], bool):
            return None, "invalid_alignment"
        if state["aligned_for_pickup"] and (
                state["status"] != "aligned" or state["pickup_calibrated"] is not True
                or target["clipped"] is not False):
            return None, "invalid_alignment"
        return state, "ok"
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None, "missing_or_invalid_status"


def read_range(path, expected_target, max_age_s=0.5, now_monotonic=None):
    """Return a fresh stable camera-to-marker distance record, or (None, reason).

    This is NOT claw clearance or a pickup command. No last-good value is cached.
    """
    state, reason = read_target(path, expected_target, max_age_s, now_monotonic)
    if state is None:
        return None, reason
    try:
        target = state["target"]
        distance = target["distance"]
        if state.get("camera_calibrated") is not True or target["method"] != "aruco" or target["clipped"] is not False:
            return None, "range_not_calibrated_or_clipped"
        if distance["valid"] is not True:
            return None, distance.get("reason", "range_unavailable")
        for key in ("range_m", "depth_m", "reprojection_error_px"):
            value = distance[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return None, "invalid_range"
        if not 0 < distance["depth_m"] <= distance["range_m"] + 1e-9 or not 0 <= distance["reprojection_error_px"] <= 2:
            return None, "invalid_range"
        return distance, "ok"
    except (KeyError, TypeError, ValueError):
        return None, "missing_or_invalid_range"
