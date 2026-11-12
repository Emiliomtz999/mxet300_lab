# L3_avoid_test.py - test obstacle avoidance. DRIVE=False first!
import time
import L1_lidar
import L2_obstacle_avoid as oa

DRIVE = False          # flip to True only after the printed values look right
GOAL_HEADING = 0.0     # deg, 0 = straight ahead

lidar = L1_lidar.Lidar()
lidar.connect()
thread = lidar.run()
time.sleep(2)

avoider = oa.ObstacleAvoider(lidar)
try:
    while True:
        v, w, status = avoider.get_command(GOAL_HEADING)
        print(f"{status:9s} v={v:.2f}  w={w:+.2f}")
        if DRIVE:
            oa.drive(v, w)
        time.sleep(0.05)
except KeyboardInterrupt:
    pass
finally:
    oa.stop()
    lidar.kill(thread)
