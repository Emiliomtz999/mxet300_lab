"""Reactive obstacle avoidance. Importing this module never initializes GPIO.

v: forward m/s; w: left-positive rad/s. Heading is robot-relative degrees.
Requires the companion L1_lidar.py, including get_snapshot().
"""
import importlib
import math
import numpy as np

ANGLE_SIGN = -1.0       # Preserved from your code; VERIFY left/right on the robot.
MOUNT_OFFSET = 0.0      # Sensor-forward relative to robot-forward, degrees.
HALF_WIDTH = 0.25       # Measure the widest part, including the claw.
MARGIN = 0.10
STOP_DIST = 0.45        # Measured from the sensor, NOT from the front bumper.
SLOW_DIST = 1.00
LOOKAHEAD = 2.00
V_MAX = 0.10            # Reduced for initial debugging; original was 0.25.
W_MAX = 0.60            # Reduced for initial debugging; original was 1.2.
K_TURN = 1.5
STALE_S = 0.5
TURN_IN_PLACE_DEG = 15.0
H_STEP = 5
W_CLEAR, W_GOAL, W_STICK = 1.0, 0.8, 0.15
CORRIDOR = HALF_WIDTH + MARGIN
# Invalid/no-return rays are UNKNOWN. Require observed data in each candidate
# direction rather than assuming that an empty point set means a clear path.
COVERAGE_HALF_ANGLE = 12.0
MIN_VALID_FRACTION = 0.8
MIN_SECTOR_POINTS = 5


class ObstacleAvoider:
    def __init__(self, lidar):
        self.lidar = lidar
        self.prev_h = 0.0
        self.detail = "waiting for scan"

    @staticmethod
    def _observed(angles, valid, heading):
        sector = np.abs(angles - heading) <= COVERAGE_HALF_ANGLE
        if sector.sum() < MIN_SECTOR_POINTS:
            return False
        a = angles[sector]
        return (a.min() <= heading - COVERAGE_HALF_ANGLE + 2
                and a.max() >= heading + COVERAGE_HALF_ANGLE - 2
                and valid[sector].mean() >= MIN_VALID_FRACTION)

    @staticmethod
    def _free_distance(x, y, heading):
        h = math.radians(heading)
        forward = x * math.cos(h) + y * math.sin(h)
        lateral = -x * math.sin(h) + y * math.cos(h)
        hit = (forward > 0) & (forward < LOOKAHEAD) & (np.abs(lateral) <= CORRIDOR)
        return float(forward[hit].min()) if hit.any() else LOOKAHEAD

    def get_command(self, goal_heading_deg=0.0):
        snapshot = self.lidar.get_snapshot(max_age=STALE_S)
        scan = snapshot["scan"]
        if snapshot["error"] or scan is None or snapshot["age"] > STALE_S:
            self.detail = snapshot["error"] or "scan missing/stale"
            return 0.0, 0.0, "NO_DATA"
        scan = np.asarray(scan, dtype=float)
        if scan.ndim != 2 or scan.shape[1] != 2 or len(scan) == 0:
            self.detail = "invalid scan shape"
            return 0.0, 0.0, "NO_DATA"
        d = scan[:, 0]
        angles = (ANGLE_SIGN * scan[:, 1] + MOUNT_OFFSET + 180) % 360 - 180
        valid = np.isfinite(d) & (d > 0.016) & np.isfinite(angles)
        if not self._observed(angles, valid, 0):
            self.detail = "insufficient valid returns ahead"
            return 0.0, 0.0, "NO_DATA"
        if np.any(d[valid] <= STOP_DIST):
            self.detail = f"object within stop radius ({d[valid].min():.2f} m)"
            return 0.0, 0.0, "BLOCKED"
        a = np.radians(angles[valid])
        x, y = d[valid] * np.cos(a), d[valid] * np.sin(a)
        goal = float(goal_heading_deg)
        if not math.isfinite(goal):
            raise ValueError("goal heading must be finite")
        goal = max(-90.0, min(90.0, goal))
        best = None
        for heading in sorted(set(range(-90, 91, H_STEP)) | {goal}):
            if not self._observed(angles, valid, heading):
                continue
            free = self._free_distance(x, y, heading)
            if free <= STOP_DIST:
                continue
            score = (W_CLEAR * free / LOOKAHEAD
                     - W_GOAL * abs(heading - goal) / 180.0
                     - W_STICK * abs(heading - self.prev_h) / 180.0)
            # Explicit tie-breaking makes symmetric scenes repeatable.
            rank = (score, -abs(heading - self.prev_h), -abs(heading), heading)
            if best is None or rank > best[0]:
                best = (rank, heading, free)
        if best is None:
            self.detail = "no observed clear candidate corridor"
            return 0.0, 0.0, "BLOCKED"
        _, heading, free = best
        self.prev_h = heading
        front_free = self._free_distance(x, y, 0.0)
        clearance = min(free, front_free)
        scale = max(0.0, min(1.0, (clearance - STOP_DIST) / (SLOW_DIST - STOP_DIST)))
        v = V_MAX * scale
        if abs(heading) > TURN_IN_PLACE_DEG or front_free <= STOP_DIST:
            v = 0.0
        w = max(-W_MAX, min(W_MAX, K_TURN * math.radians(heading)))
        self.detail = f"front={front_free:.2f} m target={heading:+.0f} deg age={snapshot['age']:.2f} s"
        status = "CLEAR" if abs(heading - goal) < H_STEP else "AVOIDING"
        return v, w, status


class MotorBridge:
    """Verified open-loop interface from the uploaded L2_speed_control.py.

    getPdTargets returns wheel rad/s; driveOpenLoop converts rad/s to effort
    by dividing by phi_max=7.0, then calls L1_motor. No encoders are required.
    The patched L1_motor.py provides deferred initialization and cleanup.
    """
    def __init__(self):
        self.sc = self.ik = self.motor = None
        self._ready = False

    def initialize(self):
        if self._ready:
            return
        self.sc = importlib.import_module("L2_speed_control")
        self.ik = importlib.import_module("L2_inverse_kinematics")
        self.motor = self.sc.m
        for module, name in ((self.sc, "driveOpenLoop"), (self.ik, "getPdTargets"),
                             (self.motor, "initialize"), (self.motor, "stop"),
                             (self.motor, "close")):
            if not callable(getattr(module, name, None)):
                raise RuntimeError(f"Missing {module.__name__}.{name}; install all four patched files together")
        self.motor.initialize()
        self._ready = True

    @staticmethod
    def _wheel_pair(values, label):
        result = np.asarray(values, dtype=float)
        if result.shape != (2,) or not np.all(np.isfinite(result)):
            raise ValueError(f"{label} must contain two finite wheel speeds")
        return result

    def drive(self, v, w):
        if not (math.isfinite(v) and math.isfinite(w)):
            raise ValueError("Motor commands must be finite")
        if abs(v) > V_MAX + 1e-9 or abs(w) > W_MAX + 1e-9:
            raise ValueError("Command exceeds configured test speeds")
        # A zero command before initialization must NOT claim GPIO.
        if v == 0 and w == 0:
            self.stop()
            return
        self.initialize()
        targets = self._wheel_pair(self.ik.getPdTargets(np.array([v, w])), "Targets")
        # Both stages already use wheel rad/s. Do not divide by phi_max here
        # or pass these values directly to L1_motor.sendLeft/sendRight.
        self.sc.driveOpenLoop(targets)

    def stop(self):
        if self.motor is not None and callable(getattr(self.motor, "stop", None)):
            self.motor.stop()

    def close(self):
        try:
            if self.motor is not None and callable(getattr(self.motor, "close", None)):
                self.motor.close()
        finally:
            self._ready = False


_motors = MotorBridge()


def drive(v, w):
    _motors.drive(v, w)


def stop():
    _motors.stop()
