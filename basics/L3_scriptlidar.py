import L1_log as log
import L1_lidar as lidar
import L2_vector as vec
from time import sleep

sensor = lidar.Lidar()
sensor.connect()
sensor.run()
sleep(2) # let the first scan arrive

while True:
    # get a scan from the sensor
    datascan = vec.getNearest(sensor.get())
    # find the nearest obstacle in that scan
    # write the distance to its own file
    log.tmpFile(datascan[0],"lidar_dist.txt")
    # write the angle to its own file
    log.tmpFile(datascan[1],"lidar_angle.txt")
    # sleep
    xy= vec.polar2cart(datascan[0], datascan[1])

    log.tmpFile(xy[0],"x.txt")
    log.tmpFile(xy[1],"y.txt")
    sleep(0.2)
