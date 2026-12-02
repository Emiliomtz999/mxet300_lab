#Drives SCUTTLE from Point A (start) to Point B, waits for someone to take the object, and (optionally) returns to Point A.
#SCUTTLE drives the list of moves in the direction it is facing at the start. There is no turn around at the beginning.
#The encoders keep track of SCUTTLE's position (x, y) and heading (theta), and the heading to the next point is corrected every loop.
#The LIDAR checks the path in front of SCUTTLE. SCUTTLE ONLY stops when something is in front of it, and drives again when it is clear.
#RUN THIS FIRST: sudo ip addr add 192.168.6.2/24 dev eth0
#then: python3 L3_delivery_path.py hi

import numpy as np
from time import sleep
import L1_encoder as enc              #reads the shaft angles of the motors (Lab 5)
import L1_lidar as lidar              #LIDAR sensor (Lab 6)
import L1_log as log                  #logs data to files for Node-RED and Excel (Labs 2, 5, 7)
import L2_vector as vec               #finds valid LIDAR points and converts them to x and y (Lab 6)
import L2_kinematics as kin           #forward kinematics (Lab 5)
import L2_inverse_kinematics as ik    #inverse kinematics (Lab 4)
import L2_speed_control as sc         #closed loop wheel speed control (Lab 7)

pi = np.pi

#path (hardcoded moves from Point A to Point B)
#each move is [direction, distance in meters]
#directions are measured from the way SCUTTLE faces when it starts: forward = straight ahead, left = to its left, right = to its right
#SCUTTLE can't slide sideways, so for left/right/back it turns in place to face that way and then drives
moves = [
    ["forward", 1.5],
    ["right",   2.0],
    ["right",   1.0],
]
delivery_wait = 10.0          #wait this long at Point B for someone to take the object (s)
return_to_a = False           #True = drive back to Point A after the wait, False = stay at Point B

#direction -> (x, y) unit vector in the path frame (x is forward, y is left)
directions = {
    "forward": (1.0, 0.0),
    "left":    (0.0, -1.0),    #flipped because SCUTTLE's turn direction is mirrored
    "back":    (-1.0, 0.0),
    "right":   (0.0, 1.0),     #flipped because SCUTTLE's turn direction is mirrored
}

#turns the list of moves into points: [name, x, y, wait]
points = []
path_x = 0.0
path_y = 0.0
for direction, distance in moves:
    path_x = path_x + directions[direction][0] * distance
    path_y = path_y + directions[direction][1] * distance
    points.append([direction + " " + str(distance) + " m", round(path_x, 3), round(path_y, 3), 0.0])

points[-1][0] = "Point B"                    #the last move ends at Point B
points[-1][3] = delivery_wait                #wait here for someone to take the object
if return_to_a:
    points.append(["Point A", 0.0, 0.0, 0.0])    #then go back to where SCUTTLE started

#test setting
use_lidar = True              #set to False to test the path without the LIDAR (NO obstacle detection, keep the area clear and be ready to hit Ctrl+C)

#driving settings
forward_velocity = 0.15       #forward speed (x dot) in m/s
turn_velocity = 0.8           #turning speed in place (theta dot) in rad/s
min_turn_velocity = 0.4       #slowest turning speed, so the wheels still turn (raise to 0.6 if SCUTTLE doesn't turn)
max_theta_dot = 1.0           #largest theta dot allowed while driving (rad/s)
k_heading = 1.5               #steering gain: theta dot = k_heading * heading error
point_tolerance = 0.10        #SCUTTLE is at the point when it is this close (m)
heading_tolerance = 0.10      #SCUTTLE is facing the point when the heading error is this small (rad, about 6 deg)
slow_down_distance = 0.40     #start slowing down when this close to a point (m)
turn_correction = 1.0         #turn calibration: if SCUTTLE under-turns raise it, if it over-turns lower it (new = old * 90 / actual degrees turned for a 90 deg turn)

#obstacle settings (Lab 6)
robot_front = 0.33            #distance from the LIDAR to the front of SCUTTLE (m)
robot_back = -0.10            #distance from the LIDAR to the back of SCUTTLE (m)
robot_half_width = 0.25       #half of the width of SCUTTLE (m)
path_half_width = 0.30        #just wider than the robot, so walls beside the path don't count
stop_distance = 0.30          #stop if something is this close to the front of SCUTTLE (m)
resume_distance = 0.40        #drive again once the path is clear out to this far (m), so it doesn't stutter
no_obstacle = 9.99            #value used when nothing is in the path

#robot state
x = 0.0                              #x position of SCUTTLE from the origin (m)
y = 0.0                              #y position of SCUTTLE from the origin (m)
theta = 0.0                          #heading of SCUTTLE from its starting direction (rad), left is positive
shaft_old = np.array([0., 0.])       #last encoder reading (deg)
count = 0                            #number of loops logged


#keeps an angle between -pi and pi (Lab 3)
def wrap_angle(angle):
    return (angle + pi) % (2 * pi) - pi


#stops the motors and clears the integral term of the speed controller
def stop_robot():
    sc.driveOpenLoop(np.array([0., 0.]))    #send zero to both motors
    sc.u_integral = np.zeros(2)             #clear the integral effort so the wheels don't keep turning after a stop


#drives SCUTTLE with a forward speed (m/s) and turning speed (rad/s) using closed loop control
def drive(x_dot, theta_dot):
    pd_targets = ik.getPdTargets(np.array([x_dot, theta_dot]))     #inverse kinematics (Lab 4)
    pd_currents = kin.getPdCurrent()                               #measured wheel speeds from the encoders (Lab 5)
    sc.driveClosedLoop(pd_targets, pd_currents, 0)                 #closed loop control (Lab 7)
    return pd_targets, pd_currents


#reads the encoders and updates the position (x, y) and heading (theta) of SCUTTLE
def update_position():
    global x, y, theta, shaft_old
    shaft_new = enc.readShaftPositions()                 #new shaft angles (deg)
    wheel_travel = kin.phiTravels(shaft_old, shaft_new)  #how far each wheel turned since the last reading (deg)
    shaft_old = shaft_new

    #skip the reading if it is too big (if it failed to read)
    if abs(wheel_travel[0]) > 90 or abs(wheel_travel[1]) > 90:
        print("Skipped a bad encoder reading")
        return

    wheel_travel = np.radians(wheel_travel)        #convert wheel travel to radians
    chassis = np.matmul(kin.A, wheel_travel)       #forward kinematics: [distance moved (m), change in heading (rad)]
    dx = chassis[0]
    dtheta = chassis[1] / turn_correction          #turn calibration

    heading_mid = theta + dtheta / 2          #average heading
    x = x + dx * np.cos(heading_mid)          #rotate the movement into the global frame
    y = y + dx * np.sin(heading_mid)
    theta = wrap_angle(theta + dtheta)


#checks the LIDAR scan for something in front of SCUTTLE
#returns the gap from the front of SCUTTLE to the closest thing in its path (m)
def check_path(scan):
    if not use_lidar:
        return no_obstacle                 #LIDAR is off for testing, so pretend the path is clear

    if scan is None:                       #no scan from the LIDAR yet
        return 0.0                         #act like the path is blocked to be safe

    valid = vec.getValid(scan)             #remove the bad readings (Lab 6)
    gap = no_obstacle

    for point in valid:
        xy = vec.polar2cart(point[0], point[1])         #convert [distance, angle] to [x, y] (Lab 6)
        px = xy[0]
        py = xy[1]

        #ignore points on the robot itself
        if robot_back < px < robot_front and abs(py) < robot_half_width:
            continue

        #points in front of SCUTTLE and inside the width of the path
        if px > robot_front and abs(py) < path_half_width:
            gap = min(gap, px - robot_front)

    return gap


#logs the position, heading, obstacle gap, and status for Node-RED and for an Excel plot of the path
def log_data(status, gap):
    global count
    count += 1
    log.tmpFile(x, "x_position.txt")
    log.tmpFile(y, "y_position.txt")
    log.tmpFile(np.degrees(theta), "heading.txt")
    log.tmpFile(gap, "obstacle_gap.txt")
    log.stringTmpFile(status, "status.txt")
    log.csv_write([count, round(x, 3), round(y, 3), round(np.degrees(theta), 1), round(gap, 2), status])


#turns SCUTTLE in place until it faces the given heading (rad)
def turn_to(target_heading):
    while True:
        update_position()
        heading_error = wrap_angle(target_heading - theta)
        if abs(heading_error) < heading_tolerance:
            stop_robot()
            return
        theta_dot = np.sign(heading_error) * max(min_turn_velocity, min(turn_velocity, k_heading * abs(heading_error)))
        drive(0.0, theta_dot)
        log_data("Turning", no_obstacle)
        sleep(0.05)


#drives SCUTTLE to one point, correcting the heading every loop. It only stops if something is in front of it.
def go_to_point(name, x_goal, y_goal):
    state = "turn"                #start by turning to face the point
    stopped = False               #True while SCUTTLE is stopped for an obstacle

    while True:
        update_position()
        dx = x_goal - x
        dy = y_goal - y
        distance = np.sqrt(dx**2 + dy**2)                        #distance to the point (m)
        heading_error = wrap_angle(np.arctan2(dy, dx) - theta)   #angle between SCUTTLE's heading and the point (rad)
        gap = check_path(sensor.get() if use_lidar else None)    #how far the closest obstacle in front is (m)

        #made it to the point
        if distance < point_tolerance:
            stop_robot()
            log_data("Arrived at " + name, gap)
            return

        #stop if something is in front, and stay stopped until it is clear
        if gap < stop_distance:
            stopped = True
        elif gap >= resume_distance:
            stopped = False

        if stopped:
            stop_robot()
            log_data(name + ": stopped for obstacle", gap)
            print(name, "| STOPPED, obstacle gap:", round(gap, 2))
            sleep(0.05)
            continue

        x_dot = 0.0
        theta_dot = 0.0

        #turn in place to face the point
        if state == "turn":
            if abs(heading_error) < heading_tolerance:
                state = "drive"
            else:
                theta_dot = np.sign(heading_error) * max(min_turn_velocity, min(turn_velocity, k_heading * abs(heading_error)))

        #drive to the point and correct the heading every loop
        if state == "drive":
            if abs(heading_error) > pi / 2:        #far off course so turn in place again
                state = "turn"
            else:
                x_dot = forward_velocity
                if distance < slow_down_distance:      #slow down near the point
                    x_dot = forward_velocity * max(0.4, distance / slow_down_distance)
                theta_dot = float(np.clip(k_heading * heading_error, -max_theta_dot, max_theta_dot))

        #send the speeds to the motors
        if x_dot == 0 and theta_dot == 0:
            stop_robot()
        else:
            drive(x_dot, theta_dot)

        log_data(name + ": " + state, gap)
        print(name, "|", state, "| x:", round(x, 2), "y:", round(y, 2), "theta (deg):", round(np.degrees(theta), 1),
              "| distance:", round(distance, 2), "| obstacle gap:", round(gap, 2))
        sleep(0.05)      #keep the loop fast so the encoders are read often


#stops at the end of a move, signals the stop, and waits
def arrive(name, wait):
    stop_robot()
    if name == "Point B":
        print("Delivery complete at", name, "- waiting", wait, "s for someone to take the object")
        log.stringTmpFile("Delivery complete", "status.txt")
        #(put the code that releases the object here, if the gripper code doesn't do it)
    else:
        print("Finished move:", name)
        log.stringTmpFile("Finished move: " + name, "status.txt")
    sleep(wait)


if __name__ == "__main__":

    #starts the LIDAR (Lab 6)
    sensor = None
    processor = None
    if use_lidar:
        sensor = lidar.Lidar()
        sensor.connect()
        processor = sensor.run()
        sleep(2)                  #let the first scan arrive
        if sensor.get() is None:
            print("No LIDAR scan. Check the ethernet cable, the ip addr command, and L1_lidar.py.")
            sensor.kill(processor)
            raise SystemExit

    log.clear_file()                        #clear the old csv file in /tmp
    shaft_old = enc.readShaftPositions()            #first encoder reading

    try:
        for point in points:                #go through each move to Point B (and back to Point A if return_to_a is True)
            print("Driving to", point[0], "at (", point[1], ",", point[2], ")")
            go_to_point(point[0], point[1], point[2])
            arrive(point[0], point[3])

        if return_to_a:
            turn_to(0.0)                    #face the starting direction again
        stop_robot()
        log.stringTmpFile("Mission complete", "status.txt")
        print("Mission complete. Final position x:", round(x, 2), "y:", round(y, 2), "theta (deg):", round(np.degrees(theta), 1))

    except KeyboardInterrupt:
        print("Stopping SCUTTLE")

    finally:
        stop_robot()           #stop the motors
        if use_lidar and sensor is not None:
            sensor.kill(processor)      #stop the LIDAR