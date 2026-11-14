# L3_goto_nolidar.py - drive from A (start = 0,0 facing +x) to B using odometry only. NO obstacle avoidance.
import math
import time
import L2_odometry as odo
import L2_obstacle_avoid as oa     # only used for drive()/stop(), doesn't touch the LIDAR

GOAL = (1.0, 0.0)      # B in meters: x = forward, y = left. Start with 1 m straight ahead
POS_TOL = 0.10         # m: close enough = arrived
V = 0.15               # m/s cruise speed (keep it low)
W_ROT = 0.8            # rad/s spin speed
K_HEAD = 1.5           # steering gain while driving
TIMEOUT_S = 40
DT = 0.05              # keep odo.update() at >= 10 Hz

odo.reset(0.0, 0.0, 0.0)
t0 = time.time()
try:
    while time.time() - t0 < TIMEOUT_S:
        x, y, th = odo.update()
        dx, dy = GOAL[0] - x, GOAL[1] - y
        dist = math.hypot(dx, dy)
        if dist < POS_TOL:
            print("ARRIVED")
            break
        err = math.atan2(dy, dx) - th
        err = (err + math.pi) % (2 * math.pi) - math.pi    # + = goal is to the left
        if abs(err) > math.radians(30):
            oa.drive(0.0, W_ROT if err > 0 else -W_ROT)    # spin toward B first
        else:
            oa.drive(max(0.08, min(V, 0.6 * dist)), K_HEAD * err)
        print(f"x={x:.2f} y={y:.2f} th={math.degrees(th):.0f} dist={dist:.2f}")
        time.sleep(DT)
    else:
        print("TIMEOUT")
except KeyboardInterrupt:
    pass
finally:
    oa.stop()
    print(f"Stopped at x={odo.x:.2f} y={odo.y:.2f}  (goal {GOAL})")
