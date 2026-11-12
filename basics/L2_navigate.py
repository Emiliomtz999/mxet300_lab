# L2_navigate.py - drive toward (gx, gy) using odometry pose + LIDAR avoidance
import math
import L2_odometry as odo
import L2_obstacle_avoid as oa

POS_TOL = 0.10          # m: close enough = arrived
TURN_IN_PLACE_DEG = 60  # if target is more than this off-heading, spin first
W_ROT = 0.8             # rad/s
MIN_V = 0.06            # m/s: below this the motors may not move (deadband)


def step(avoider, gx, gy):
    """One control step (call odo.update() before this). Returns
    'ARRIVED' | 'CLEAR' | 'AVOIDING' | 'BLOCKED' | 'NO_DATA'."""
    dx, dy = gx - odo.x, gy - odo.y
    dist = math.hypot(dx, dy)
    if dist < POS_TOL:
        oa.stop()
        return "ARRIVED"

    bearing = math.degrees(math.atan2(dy, dx) - odo.theta)
    bearing = (bearing + 180.0) % 360.0 - 180.0   # + = target is to the left

    if abs(bearing) > TURN_IN_PLACE_DEG:
        oa.drive(0.0, W_ROT if bearing > 0 else -W_ROT)
        return "CLEAR"

    v, w, status = avoider.get_command(bearing)
    if v > 0:
        v = max(MIN_V, min(v, max(0.08, 0.6 * dist)))   # ease off near the goal
    oa.drive(v, w)
    return status
