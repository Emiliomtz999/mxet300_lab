# L2_obstacle_avoid.py
# Reactive LIDAR obstacle avoidance for SCUTTLE (SICK TiM561 via L1_lidar).
# Usage:
#   avoider = ObstacleAvoider(lidar)
#   v, w, status = avoider.get_command(goal_heading_deg)   # 0 = straight ahead, + = left
#   drive(v, w)
# status: "CLEAR" | "AVOIDING" | "BLOCKED" | "NO_DATA"

import math
import time
import numpy as np

import L2_inverse_kinematics as ik
import L2_speed_control as sc

# ---------------- CONFIG (tune these) ----------------
NUM_POINTS    = 108      # points returned by Lidar.get()
ANGLE_SIGN    = -1.0      # set to -1.0 if left/right come out swapped in the test
MOUNT_OFFSET  = 0.0      # deg: lidar zero vs robot front, if mounted rotated
HALF_WIDTH    = 0.25     # m: half robot width. MEASURE (wheelbase is 0.402 m + wheel thickness, + gripper if wider)
MARGIN        = 0.10     # m: extra side buffer (people -> keep generous)
STOP_DIST     = 0.40     # m: nothing allowed closer than this in the path
SLOW_DIST     = 1.20     # m: start slowing inside this
LOOKAHEAD     = 2.00     # m
V_MAX         = 0.25     # m/s (SCUTTLE max is 0.4)
W_MAX         = 1.2      # rad/s
K_TURN        = 1.5      # P gain on chosen heading -> turn rate
MIN_RANGE     = 0.15     # m: ignore returns closer than this (robot body/gripper), also drops 0/invalid
MAX_RANGE     = 3.0      # m
STALE_S       = 1.0      # s: scan unchanged this long -> treat as dead sensor, stop
H_STEP        = 5        # deg: candidate heading resolution
W_CLEAR, W_GOAL, W_STICK = 1.0, 0.8, 0.15
IGNORE_SECTORS = []      # robot-frame deg ranges to mask, e.g. gripper: [(-25, 25)]
# ------------------------------------------------------

CORRIDOR = HALF_WIDTH + MARGIN


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


class ObstacleAvoider:
    def __init__(self, lidar):
        self.lidar = lidar              # a connected, running L1_lidar.Lidar
        self.prev_h = 0.0
        self._last_bytes = None
        self._last_change = time.time()

    def _get_xy(self):
        """Latest scan as robot-frame x (fwd), y (left) arrays, or None if no/stale data."""
        scan = self.lidar.get(NUM_POINTS)
        if scan is None:
            return None
        raw = scan.tobytes()
        now = time.time()
        if raw != self._last_bytes:
            self._last_bytes, self._last_change = raw, now
        elif now - self._last_change > STALE_S:
            return None                  # scan frozen -> sensor/thread died

        d = scan[:, 0]
        a = ANGLE_SIGN * scan[:, 1] + MOUNT_OFFSET
        keep = (d > MIN_RANGE) & (d < MAX_RANGE)
        for lo, hi in IGNORE_SECTORS:
            keep &= ~((a >= lo) & (a <= hi))
        d, a = d[keep], np.radians(a[keep])
        return d * np.cos(a), d * np.sin(a)

    def _free_distance(self, x, y, h_deg):
        """How far we can drive along heading h before something enters the corridor."""
        h = math.radians(h_deg)
        fwd = x * math.cos(h) + y * math.sin(h)
        lat = -x * math.sin(h) + y * math.cos(h)
        hit = (fwd > 0) & (fwd < LOOKAHEAD) & (np.abs(lat) < CORRIDOR)
        return float(fwd[hit].min()) if hit.any() else LOOKAHEAD

    def get_command(self, goal_heading_deg):
        xy = self._get_xy()
        if xy is None:
            return 0.0, 0.0, "NO_DATA"
        x, y = xy

        goal = max(-90.0, min(90.0, goal_heading_deg))
        candidates = set(range(-90, 91, H_STEP)) | {goal}

        best_h, best_free, best_score = None, 0.0, -1e9
        for h in candidates:
            free = self._free_distance(x, y, h)
            if free < STOP_DIST:
                continue
            score = (W_CLEAR * free / LOOKAHEAD
                     - W_GOAL * abs(_wrap(h - goal)) / 180.0
                     - W_STICK * abs(h - self.prev_h) / 180.0)
            if score > best_score:
                best_h, best_free, best_score = h, free, score

        if best_h is None:
            return 0.0, 0.0, "BLOCKED"       # wait for the person to move

        self.prev_h = best_h
        clear_scale = max(0.15, min(1.0, (best_free - STOP_DIST) / (SLOW_DIST - STOP_DIST)))
        turn_scale = max(0.3, 1.0 - abs(best_h) / 90.0)
        v = V_MAX * clear_scale * turn_scale
        w = max(-W_MAX, min(W_MAX, K_TURN * math.radians(best_h)))
        status = "CLEAR" if abs(best_h - goal) < H_STEP else "AVOIDING"
        return v, w, status


def drive(v, w):
    """Send chassis speeds (m/s, rad/s) to the motors via your existing L2 files."""
    wheels = ik.getPdTargets(np.array([v, w]))
    sc.driveOpenLoop(wheels)


def stop():
    sc.driveOpenLoop(np.array([0., 0.]))
