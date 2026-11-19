#!/usr/bin/env python3
"""
LIDAR obstacle detection for the SCUTTLE delivery robot.
Wraps the class L1_lidar.py (SICK TiM561 over network socket).
No motor code in here, so it's safe to run on its own:

    python3 lidar_avoid.py     # prints front distance + nearest object angle
"""
import time
import numpy as np

import L1_lidar as lidar_lib

# ----------------------------------------------------------------------------
# TUNING
# ----------------------------------------------------------------------------
STOP_DIST = 0.50          # m: speed goes to 0 if something is closer than this in front
SLOW_DIST = 1.00          # m: start slowing down inside this range
MIN_SPEED_FRAC = 0.35     # slowest fraction of cruise speed in the slow zone

FRONT_HALF_ANGLE = 30     # deg: width of the "in front of me" cone (each side)
FRONT_OFFSET_DEG = 0      # deg: add this if the TiM's 0 deg isn't pointing forward
LIDAR_MIN_VALID = 0.10    # m: ignore readings below this (SICK reports 0 for "no echo")

_sensor = None
_thread = None


def start():
    """Connect and start the background reader thread."""
    global _sensor, _thread
    _sensor = lidar_lib.Lidar()
    _sensor.connect()
    _thread = _sensor.run()          # keeps _sensor.ds updated
    time.sleep(1.0)
    if _sensor.ds is None:
        raise RuntimeError("No LiDAR data. Check network/IP (SENSOR_IP in L1_lidar.py) and power.")
    print("[lidar] ready")


def stop():
    if _sensor is not None:
        try:
            _sensor.kill(_thread)
        except Exception:
            pass


def _scan():
    """(distances_m, angles_deg) from the latest scan, or None if LiDAR is dead."""
    if _sensor is None or _thread is None or not _thread.is_alive():
        return None                   # reader thread died (socket timeout etc.)
    ds = _sensor.ds
    if ds is None:
        return None
    ds = np.asarray(ds, dtype=float)
    ang = np.asarray(_sensor.angles, dtype=float)
    if len(ang) != len(ds):
        ang = np.linspace(-135, 135, len(ds))
    return ds, ang


def front_distance():
    """
    Closest valid return inside the front cone (m). inf if clear.
    Reads the raw scan instead of Lidar.get(), because get() keeps the minimum
    of each bin and a 0 (no echo) would hide a real object in that bin.
    """
    s = _scan()
    if s is None:
        print("[lidar] no data / thread dead -> treating as blocked")
        return 0.0                    # fail safe
    ds, ang = s
    ang = ang + FRONT_OFFSET_DEG
    mask = (ds > LIDAR_MIN_VALID) & (np.abs(ang) <= FRONT_HALF_ANGLE)
    hits = ds[mask]
    return float(hits.min()) if hits.size else float("inf")


def nearest_overall():
    """(distance_m, angle_deg) of nearest valid point anywhere. For calibrating FRONT_OFFSET_DEG."""
    s = _scan()
    if s is None:
        return None
    ds, ang = s
    valid = ds > LIDAR_MIN_VALID
    if not valid.any():
        return None
    i = np.argmin(np.where(valid, ds, np.inf))
    return float(ds[i]), float(ang[i] + FRONT_OFFSET_DEG)


def speed_scale(d):
    """Fraction of cruise speed (0..1) allowed for a front distance d."""
    if d <= STOP_DIST:
        return 0.0
    if d >= SLOW_DIST:
        return 1.0
    frac = (d - STOP_DIST) / (SLOW_DIST - STOP_DIST)
    return MIN_SPEED_FRAC + (1 - MIN_SPEED_FRAC) * frac


if __name__ == "__main__":
    try:
        start()
        print("Hold your hand straight in front of the robot. 'nearest' angle should be ~0.")
        print("If not, set FRONT_OFFSET_DEG. Ctrl+C to quit.")
        while True:
            d = front_distance()
            n = nearest_overall()
            n_txt = f"{n[0]:.2f} m @ {n[1]:.0f} deg" if n else "none"
            print(f"front: {d:.2f} m | speed scale {speed_scale(d):.2f} | nearest: {n_txt}")
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        stop()
