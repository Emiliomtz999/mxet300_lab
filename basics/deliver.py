#!/usr/bin/env python3
"""
SCUTTLE delivery robot: hard-coded path from point A to point B with LIDAR
obstacle avoidance (slow down -> stop -> wait until the path is clear).

Uses the class L1_lidar.py (SICK TiM561 over network socket). Put this file in
the same folder as L1_lidar.py, L2_inverse_kinematics.py, L2_speed_control.py.

Usage:
    python3 deliver.py --lidar    # test: prints front distance + nearest object angle, no motors
    python3 deliver.py --test     # drive PATH with no gripper call
    python3 deliver.py            # full run

Ctrl+C stops the motors at any time.
"""
import sys
import time
import numpy as np

import L1_lidar as lidar_lib
import L2_inverse_kinematics as ik
import L2_speed_control as sc

# ----------------------------------------------------------------------------
# TUNING (change these, not the logic)
# ----------------------------------------------------------------------------
CRUISE_SPEED = 0.20       # m/s straight-line speed
TURN_RATE = 1.0           # rad/s while turning in place
DIST_CAL = 1.00           # fudge factor: if robot goes 1.8 m when you ask 2.0, set 1.11
TURN_CAL = 1.00           # same idea for turns (if 90 deg turns come out 80, set 1.125)

STOP_DIST = 0.50          # m: stop if something is closer than this in front
SLOW_DIST = 1.00          # m: start slowing down inside this range
MIN_SPEED_FRAC = 0.35     # slowest fraction of cruise speed in the slow zone

FRONT_HALF_ANGLE = 30     # deg: how wide the "in front of me" cone is (each side)
FRONT_OFFSET_DEG = 0      # deg: add this if the TiM's 0 deg isn't pointing forward
LIDAR_MIN_VALID = 0.10    # m: ignore readings below this (SICK reports 0 for "no echo")
LOOP_HZ = 20

# ----------------------------------------------------------------------------
# THE HARD-CODED PATH  (edit this for your real A -> B)
#   ("forward", meters)
#   ("turn", degrees)      + = left (counter-clockwise), - = right
#   ("wait", seconds)
#   ("deliver",)           calls deliver_item() -> hook in your gripper code
# ----------------------------------------------------------------------------
PATH = [
    ("forward", 2.0),
    ("turn", 90),
    ("forward", 1.5),
    ("deliver",),
]


# ----------------------------------------------------------------------------
# GRIPPER HOOK
# ----------------------------------------------------------------------------
def deliver_item():
    """Call your existing gripper code here (open gripper / drop item)."""
    print("[deliver] release item now (hook up gripper code here)")
    # e.g.  import gripper; gripper.open()


# ----------------------------------------------------------------------------
# LIDAR  (wraps the class Lidar in L1_lidar.py)
# ----------------------------------------------------------------------------
_sensor = None
_thread = None


def start_lidar():
    global _sensor, _thread
    _sensor = lidar_lib.Lidar()
    _sensor.connect()
    _thread = _sensor.run()          # background thread keeps _sensor.ds updated
    time.sleep(1.0)
    if _sensor.ds is None:
        raise RuntimeError("No LiDAR data. Check network/IP (SENSOR_IP in L1_lidar.py) and power.")
    print("[lidar] ready")


def stop_lidar():
    if _sensor is not None:
        try:
            _sensor.kill(_thread)
        except Exception:
            pass


def _scan():
    """Returns (distances_m, angles_deg) from the latest scan, or None if LiDAR is dead."""
    if _sensor is None or _thread is None or not _thread.is_alive():
        return None                   # reader thread died (socket timeout etc.)
    ds = _sensor.ds
    if ds is None:
        return None
    ds = np.asarray(ds, dtype=float)
    ang = np.asarray(_sensor.angles, dtype=float)
    if len(ang) != len(ds):           # rebuild angles if the scan size differs
        ang = np.linspace(-135, 135, len(ds))
    return ds, ang


def front_distance():
    """
    Closest valid return inside the front cone (m). inf if clear.
    Reads the raw scan instead of Lidar.get(), because get() keeps the *minimum*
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


# ----------------------------------------------------------------------------
# DRIVING
# ----------------------------------------------------------------------------
def drive(x_dot, theta_dot):
    """x_dot in m/s, theta_dot in rad/s (+ = left)."""
    wheel_speeds = ik.getPdTargets(np.array([x_dot, theta_dot]))
    sc.driveOpenLoop(wheel_speeds)


def stop():
    sc.driveOpenLoop(np.array([0.0, 0.0]))


def speed_for_distance(d):
    """Obstacle-based speed command (m/s)."""
    if d <= STOP_DIST:
        return 0.0
    if d >= SLOW_DIST:
        return CRUISE_SPEED
    frac = (d - STOP_DIST) / (SLOW_DIST - STOP_DIST)
    return CRUISE_SPEED * (MIN_SPEED_FRAC + (1 - MIN_SPEED_FRAC) * frac)


def drive_forward(distance_m):
    """
    Drive forward a set distance (dead reckoning). Speed is scaled down near
    obstacles and goes to 0 if something is inside STOP_DIST. Distance only
    counts while actually moving, so waiting for someone to walk past doesn't
    eat into the leg.
    """
    print(f"[path] forward {distance_m} m")
    travelled = 0.0
    v_cmd = 0.0
    blocked_since = None
    last = time.time()
    period = 1.0 / LOOP_HZ

    while travelled < distance_m:
        d = front_distance()
        now = time.time()
        dt = now - last
        last = now
        travelled += v_cmd * DIST_CAL * dt   # integrate the speed we were actually commanding

        v_cmd = speed_for_distance(d)
        if v_cmd == 0.0:
            stop()
            if blocked_since is None:
                blocked_since = now
                print(f"[avoid] blocked at {d:.2f} m, waiting...")
        else:
            if blocked_since is not None:
                print(f"[avoid] clear after {now - blocked_since:.1f} s, resuming")
                blocked_since = None
            drive(v_cmd, 0.0)

        time.sleep(period)

    stop()


def turn(angle_deg):
    """Turn in place by angle_deg (+ = left). Time-based."""
    print(f"[path] turn {angle_deg} deg")
    rate = TURN_RATE if angle_deg >= 0 else -TURN_RATE
    duration = abs(np.radians(angle_deg)) / TURN_RATE * TURN_CAL
    drive(0.0, rate)
    time.sleep(duration)
    stop()
    time.sleep(0.3)  # let it settle


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def run_path(use_gripper=True):
    for step in PATH:
        kind = step[0]
        if kind == "forward":
            drive_forward(step[1])
        elif kind == "turn":
            turn(step[1])
        elif kind == "wait":
            stop()
            time.sleep(step[1])
        elif kind == "deliver":
            stop()
            if use_gripper:
                deliver_item()
            else:
                print("[deliver] skipped (test mode)")
        else:
            print(f"[path] unknown step {step}, skipping")
    print("[done] reached point B")


def lidar_test():
    print("LIDAR test (Ctrl+C to quit). Hold your hand straight in front of the robot:")
    print("'nearest' angle should be ~0. If not, set FRONT_OFFSET_DEG to fix it.")
    while True:
        d = front_distance()
        n = nearest_overall()
        n_txt = f"{n[0]:.2f} m @ {n[1]:.0f} deg" if n else "none"
        print(f"front: {d:.2f} m | speed cmd {speed_for_distance(d):.2f} m/s | nearest: {n_txt}")
        time.sleep(0.3)


if __name__ == "__main__":
    try:
        start_lidar()
        if "--lidar" in sys.argv:
            lidar_test()
        else:
            run_path(use_gripper="--test" not in sys.argv)
    except KeyboardInterrupt:
        print("\n[abort] Ctrl+C")
    finally:
        try:
            stop()
        except Exception:
            pass
        stop_lidar()
