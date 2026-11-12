# L3_goto_test.py - drive from A (start = 0,0 facing +x) to B, avoiding obstacles
import time
import L1_lidar
import L2_odometry as odo
import L2_obstacle_avoid as oa
import L2_navigate as nav

GOAL = (1.0, 0.0)     # B in meters: x = forward, y = left. Start with 1 m straight ahead
TIMEOUT_S = 60
DT = 0.05             # keep odo.update() at >= 10 Hz

lidar = L1_lidar.Lidar()
lidar.connect()
thread = lidar.run()
time.sleep(2)

avoider = oa.ObstacleAvoider(lidar)
odo.reset(0.0, 0.0, 0.0)
t0 = time.time()
status = ""

try:
    while time.time() - t0 < TIMEOUT_S:
        x, y, th = odo.update()
        status = nav.step(avoider, *GOAL)
        print(f"{status:9s} x={x:.2f} y={y:.2f}")
        if status == "ARRIVED":
            break
        time.sleep(DT)
    else:
        print("TIMEOUT")
except KeyboardInterrupt:
    pass
finally:
    oa.stop()
    lidar.kill(thread)
    print(f"Stopped at x={odo.x:.2f} y={odo.y:.2f} (goal {GOAL})")
