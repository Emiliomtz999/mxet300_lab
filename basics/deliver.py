#!/usr/bin/env python3
"""
SCUTTLE delivery robot: hard-coded path from point A to point B.
Obstacle avoidance comes from lidar_avoid.py (slow -> stop -> wait until clear).

Usage:
    python3 deliver.py --no-lidar --no-gripper   # path-only test, lidar not needed
    python3 deliver.py --no-gripper              # with lidar, no gripper
    python3 deliver.py                           # full run

WARNING: with --no-lidar the robot will NOT stop for obstacles. Keep a hand
near Ctrl+C. Ctrl+C stops the motors at any time.
"""
import sys
import time
import numpy as np

import L2_inverse_kinematics as ik
import L2_speed_control as sc

# ----------------------------------------------------------------------------
# TUNING
# ----------------------------------------------------------------------------
CRUISE_SPEED = 0.20       # m/s straight-line speed
TURN_RATE = 1.0           # rad/s while turning in place
DIST_CAL = 1.00           # actual / asked: if you ask 2.0 m and it goes 1.8 m, set 0.90
TURN_CAL = 1.00           # if a 90 deg turn comes out 80, set 1.125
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

# Filled in by main(): real lidar functions, or do-nothing stand-ins
front_distance = lambda: float("inf")
speed_scale = lambda d: 1.0


# ----------------------------------------------------------------------------
# GRIPPER HOOK
# ----------------------------------------------------------------------------
def deliver_item():
    """Call your existing gripper code here (open gripper / drop item)."""
    print("[deliver] release item now (hook up gripper code here)")
    # e.g.  import gripper; gripper.open()


# ----------------------------------------------------------------------------
# DRIVING
# ----------------------------------------------------------------------------
def drive(x_dot, theta_dot):
    """x_dot in m/s, theta_dot in rad/s (+ = left)."""
    wheel_speeds = ik.getPdTargets(np.array([x_dot, theta_dot]))
    sc.driveOpenLoop(wheel_speeds)


def stop():
    sc.driveOpenLoop(np.array([0.0, 0.0]))


def drive_forward(distance_m):
    """
    Drive forward a set distance (dead reckoning). Speed is scaled by the
    lidar module near obstacles and goes to 0 if blocked. Distance only counts
    while actually moving, so waiting for someone to pass doesn't eat the leg.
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
        travelled += v_cmd * DIST_CAL * dt   # integrate the speed we were commanding

        v_cmd = CRUISE_SPEED * speed_scale(d)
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
                print("[deliver] skipped (--no-gripper)")
        else:
            print(f"[path] unknown step {step}, skipping")
    print("[done] reached point B")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    use_lidar = "--no-lidar" not in sys.argv
    use_gripper = "--no-gripper" not in sys.argv
    lidar = None

    try:
        if use_lidar:
            import lidar_avoid as lidar   # only imported when needed
            lidar.start()
            front_distance = lidar.front_distance
            speed_scale = lidar.speed_scale
        else:
            print("[warn] LIDAR OFF - robot will not avoid obstacles!")

        run_path(use_gripper=use_gripper)
    except KeyboardInterrupt:
        print("\n[abort] Ctrl+C")
    finally:
        try:
            stop()
        except Exception:
            pass
        if lidar is not None:
            lidar.stop()
