# L3_lidar_check.py
# Prints the LIDAR points within 1 m so you can see where parts of SCUTTLE (like the camera) show up.

import L1_lidar as lidar
import L2_vector as vec
from time import sleep

sensor = lidar.Lidar()
sensor.connect()
processor = sensor.run()
sleep(2)                                    #let the first scan arrive

try:
    while True:
        scan = sensor.get()
        if scan is None:
            print("No scan from the LIDAR")
        else:
            print("----- points within 1 m -----")
            for point in vec.getValid(scan):
                if point[0] < 1.0:
                    xy = vec.polar2cart(point[0], point[1])     #x is forward, y is left (m)
                    print("dist:", round(point[0], 2), "angle:", round(point[1], 1), "x:", xy[0], "y:", xy[1])
        sleep(1)
except KeyboardInterrupt:
    print("Stopping")
finally:
    sensor.kill(processor)