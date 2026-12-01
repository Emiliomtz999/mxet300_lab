#Drives SCUTTLE from the origin to Point A, then to Point B, and then back to the origin.
#At the start, SCUTTLE turns around 180 deg (after the pickup) and the path is measured from the new facing direction.
#The encoders are used to keep track of SCUTTLE's position (x, y) and heading (theta), and the heading to the next point is corrected every loop, so SCUTTLE stays on the path between the points.
#The LIDAR checks the path in front of SCUTTLE. SCUTTLE stops when something is too close (like a person walking by) and steers around an obstacle that stays in the way.
#RUN THIS FIRST: sudo ip addr add 192.168.6.2/24 dev eth0
#then: python3 L3_delivery_path.py hi

import numpy as np
import time
from time import sleep
import L1_encoder as enc              #reads the shaft angles of the motors (Lab 5)
import L1_lidar as lidar
import L1_log as log                  #logs data to files for Node-RED and Excel (Labs 2, 5, 7)
import L2_vector as vec               #finds valid LIDAR points and converts them to x and y (Lab 6)
import L2_kinematics as kin           #forward kinematics (Lab 5)
import L2_inverse_kinematics as ik    #inverse kinematics (Lab 4)
import L2_speed_control as sc         #closed loop wheel speed control (Lab 7)

pi = np.pi

#path
#origin (0, 0) is where SCUTTLE starts. (points are in meters)
#the path is measured from the direction SCUTTLE faces AFTER it turns around
points = [
    ["Point A", 2.0, 0.0, 5],     #pickup location
    ["Point B", 2.0, 1.5, 5],     #delivery location
    ["Origin",  0.0, 0.0, 0],     #back to the starting location
]

#driving settings
forward_velocity = 0.2        #forward speed (x dot) in m/s
turn_velocity = 0.8           #turning speed in place (theta dot) in rad/s
min_turn_velocity = 0.4       #slowest turning speed, so the wheels still turn
max_theta_dot = 1.0           #largest theta dot allowed while driving (rad/s)
k_heading = 1.5               #steering gain: theta dot = k_heading * heading error
point_tolerance = 0.10        #SCUTTLE is at the point when it is this close (m)
heading_tolerance = 0.10      #SCUTTLE is facing the point when the heading error is this small (rad, about 6 deg)
slow_down_distance = 0.40     #start slowing down when this close to a point (m)

#obsticle settings (Lab 6)
robot_front = 0.33          #distance from the LIDAR to the front of SCUTTLE (m), just past the camera at 0.30
robot_back = -0.10          #distance from the LIDAR to the back of SCUTTLE (m), measure this
robot_half_width = 0.25     #half of the width of SCUTTLE (m), measure this
path_half_width = 0.35      #keep this about 0.10 bigger than robot_half_width
stop_distance = 0.30        #stop if an obstacle is this close to the front of SCUTTLE (m)
avoid_distance = 0.80       #start steering away if an obstacle is this close (m)
wait_time = 3.0             #wait this long for a moving obstacle to leave before going around it (s)
k_avoid = 1.2               #how hard SCUTTLE steers away from an obstacle (rad/s)
clear_time = 1.5            #drive straight at least this long after turning away from an obstacle (s)
max_clear_time = 4.0        #keep driving past the obstacle up to this much longer, until the way to the point is clear (s)
side_clearance = 0.15       #don't turn toward an obstacle that is this close to the side of SCUTTLE (m)
too_close = 0.12            #back up before turning if an obstacle is this close to the front (m), so the front corner doesn't hit it
back_up_velocity = -0.1     #speed when backing up (m/s)
back_up_time = 1.5          #back up for this long (s), about 0.15 m
max_turn_time = 6.0         #if SCUTTLE turns this long without finding a clear path, back up and try again (s)
gap_memory = 6              #number of loops (0.3 s) the closest obstacle gap is remembered
max_back_ups = 3            #give up and wait for help after backing up this many times for one obstacle
no_obstacle = 9.99          #value used when nothing is in the path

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
    pd_targets = ik.getPdTargets(np.array([x_dot, theta_dot]))     #inverse kinematics: [xdot, thetadot] to [pdl, pdr] (Lab 4)
    pd_currents = kin.getPdCurrent()                               #measured wheel speeds [pdl, pdr] from the encoders (Lab 5)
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
    dtheta = chassis[1]

    heading_mid = theta + dtheta / 2          #average heading
    x = x + dx * np.cos(heading_mid)          #rotate the movement into the global frame
    y = y + dx * np.sin(heading_mid)
    theta = wrap_angle(theta + dtheta)


# checks the LIDAR scan for obstacles in the path in front of SCUTTLE and beside it
# returns the gap from the front of SCUTTLE to the closest obstacle in the path (m), that obstacle's y value (m), and whether something is right beside the left or right side of SCUTTLE
def check_path(scan):
    if scan is None:                       #no scan from the LIDAR yet
        return 0.0, 0.0, True, True        #act like the path is blocked to be safe

    valid = vec.getValid(scan)        #remove the bad readings (Lab 6)
    gap = no_obstacle
    gap_y = 0.0
    left_blocked = False
    right_blocked = False

    for point in valid:
        xy = vec.polar2cart(point[0], point[1])         #convert [distance, angle] to [x, y] (Lab 6)
        px = xy[0]
        py = xy[1]

        #ignore points on the robot itself
        if robot_back < px < robot_front and abs(py) < robot_half_width:
            continue

        #points in front of SCUTTLE and inside the width of the path
        if px > robot_front and abs(py) < path_half_width:
            if px - robot_front < gap:
                gap = px - robot_front
                gap_y = py

        #points right beside SCUTTLE (turning toward these would hit them)
        if robot_back < px <= robot_front and robot_half_width <= abs(py) < robot_half_width + side_clearance:
            if py > 0:
                left_blocked = True
            else:
                right_blocked = True

    return gap, gap_y, left_blocked, right_blocked


#checks a path that points toward the next point instead of straight ahead (direction is the heading error in rad)
#used while going around an obstacle, so SCUTTLE only turns back toward the point once that way is clear
def check_path_toward(scan, direction):
    if scan is None or abs(direction) > np.radians(120):    #no scan, or that direction is outside the LIDAR's view
        return 0.0
    valid = vec.getValid(scan)
    gap = no_obstacle
    for point in valid:
        xy = vec.polar2cart(point[0], point[1])
        px = xy[0]
        py = xy[1]
        if robot_back < px < robot_front and abs(py) < robot_half_width:     #ignore points on the robot itself
            continue
        #rotate the point so the x axis points toward the next point
        rx = px * np.cos(direction) + py * np.sin(direction)
        ry = -px * np.sin(direction) + py * np.cos(direction)
        if rx > robot_front and abs(ry) < path_half_width:
            gap = min(gap, rx - robot_front)
    return gap


#picks which way to steer around an obstacle: away from it, or toward the point if it is straight ahead
def pick_side(gap_y, heading_error):
    if gap_y > 0.02:          #obstacle is on the left, so steer right
        return -1
    elif gap_y < -0.02:         #obstacle is on the right, so steer left
        return 1
    elif heading_error >= 0:      #obstacle is straight ahead, steer toward the point
        return 1
    else:
        return -1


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


#turns SCUTTLE around 180 deg (after the pickup), then makes the new facing direction the "forward" direction for the path
def turn_around():
    global x, y, theta
    print("Turning around")
    turn_to(pi)           #spin in place until SCUTTLE faces the opposite way (turns right)
    sleep(0.5)            #let it settle
    update_position()     #catch any last bit of movement before resetting
    x = 0.0               #new frame: SCUTTLE is at the origin
    y = 0.0               #(drops any small drift from the spin)
    theta = 0.0           #the way SCUTTLE faces now is theta = 0, so Point A is straight ahead
    print("Turned around, path frame reset")


#drives SCUTTLE to one point while staying on the path and avoiding obstacles
def go_to_point(name, x_goal, y_goal):
    state = "turn"                #start by turning to face the point
    blocked_start = 0.0
    clear_until = 0.0
    turn_start = 0.0
    back_until = 0.0
    back_ups = 0
    recent_gaps = []              #obstacle gaps from the last few loops
    side = 1

    while True:
        update_position()      #updates position of scuttle
        dx = x_goal - x
        dy = y_goal - y
        distance = np.sqrt(dx**2 + dy**2)         #distance to the point (m)
        heading_error = wrap_angle(np.arctan2(dy, dx) - theta)  #angle between SCUTTLE's heading and the point (rad)
        scan = sensor.get()
        gap_now, gap_y_now, left_blocked, right_blocked = check_path(scan)   #obstacles in the path and beside SCUTTLE

        #use the closest gap from the last few loops, so one missed LIDAR reading doesn't make SCUTTLE think the path is clear
        recent_gaps.append((gap_now, gap_y_now))
        if len(recent_gaps) > gap_memory:
            recent_gaps.pop(0)
        gap, gap_y = min(recent_gaps)
        now = time.monotonic()

        #made it to the point
        if distance < point_tolerance:
            stop_robot()
            log_data("Arrived at " + name, gap)
            return

        x_dot = 0.0
        theta_dot = 0.0

        #STATE 1: turn in place to face the point
        if state == "turn":
            if abs(heading_error) < heading_tolerance:
                state = "drive"
            else:
                theta_dot = np.sign(heading_error) * max(min_turn_velocity, min(turn_velocity, k_heading * abs(heading_error)))

        #STATE 2: drive to the point and correct the heading every loop
        if state == "drive":
            if gap < stop_distance:       #something is right in front of SCUTTLE
                state = "blocked"
                blocked_start = now
                print("Obstacle ahead, waiting")
            elif abs(heading_error) > pi / 2 and gap >= avoid_distance:   #far off course so turn in place again
                state = "turn"
            else:
                x_dot = forward_velocity
                if distance < slow_down_distance:      #slow down near the point
                    x_dot = forward_velocity * max(0.4, distance / slow_down_distance)
                theta_dot = k_heading * heading_error   #steer back toward the point

                if gap < avoid_distance:           #obstacle getting close, steer away from it
                    side = pick_side(gap_y, heading_error)
                    push = k_avoid * (avoid_distance - gap) / (avoid_distance - stop_distance)
                    theta_dot = theta_dot + side * push
                    x_dot = 0.5 * x_dot        #slow down near the obstacle

                theta_dot = float(np.clip(theta_dot, -max_theta_dot, max_theta_dot))

        #STATE 3: stopped for an obstacle (a moving obstacle should leave)
        elif state == "blocked":
            if gap >= stop_distance + 0.10:      #the obstacle moved out of the way
                state = "drive"
            elif now - blocked_start > wait_time:       #the obstacle is not moving, go around it
                side = pick_side(gap_y, heading_error)
                no_room = gap < too_close or (left_blocked and right_blocked)    #turning here could hit something
                if no_room and back_ups < max_back_ups:      #back up first to make room to turn
                    state = "back_up"
                    back_until = now + back_up_time
                    back_ups += 1
                    print("Obstacle too close to turn, backing up")
                elif no_room:                                #already backed up a few times, wait for help
                    print("Stuck: no room to get around the obstacle. Move the obstacle or SCUTTLE.")
                    blocked_start = now
                else:
                    state = "go_around"
                    turn_start = now
                    print("Obstacle did not move, going around")

        #STATE 4: turn in place away from the obstacle until the path is clear
        elif state == "go_around":
            if gap >= avoid_distance:
                state = "clear"
                clear_until = now + clear_time
            elif (left_blocked and right_blocked) or now - turn_start > max_turn_time:   #no room to turn, or turned too long
                if back_ups < max_back_ups:
                    state = "back_up"
                    back_until = now + back_up_time
                    back_ups += 1
                    print("No room to turn, backing up")
                else:
                    state = "blocked"               #wait for someone to move the obstacle
                    blocked_start = now
            else:
                if (side > 0 and left_blocked) or (side < 0 and right_blocked):
                    side = -side                    #the side is blocked so turn the other way
                theta_dot = side * turn_velocity

        #STATE 6: back up a little to make room to turn
        elif state == "back_up":
            if now > back_until:
                state = "go_around"
                turn_start = now
            else:
                x_dot = back_up_velocity

        #STATE 5: drive straight for a short time to get past the obstacle
        elif state == "clear":
            goal_gap = check_path_toward(scan, heading_error)     #is the way toward the point clear yet?
            if gap < stop_distance:
                state = "blocked"
                blocked_start = now
            elif now > clear_until and (goal_gap >= avoid_distance or now > clear_until + max_clear_time):
                state = "drive"             #past the obstacle, steer back toward the point
                back_ups = 0
            else:
                x_dot = forward_velocity

        #don't turn toward something that is right beside SCUTTLE
        if (left_blocked and theta_dot > 0) or (right_blocked and theta_dot < 0):
            theta_dot = 0.0
            if x_dot == 0 and gap >= stop_distance:     #can't turn here, so go slowly forward to get past it
                x_dot = 0.5 * forward_velocity
            elif x_dot == 0 and state != "blocked":     #can't turn AND can't go forward, so back up instead of sitting there
                if back_ups < max_back_ups:
                    state = "back_up"
                    back_until = now + back_up_time
                    back_ups += 1
                    print("Can't turn here, backing up")
                else:
                    state = "blocked"                   #wait for someone to move the obstacle
                    blocked_start = now

        #send the speeds to the motors
        if x_dot == 0 and theta_dot == 0:
            stop_robot()
        else:
            drive(x_dot, theta_dot)

        log_data(name + ": " + state, gap)
        print(name, "|", state, "| x:", round(x, 2), "y:", round(y, 2), "theta (deg):", round(np.degrees(theta), 1),
              "| distance:", round(distance, 2), "| obstacle gap:", round(gap, 2),
              "| side blocked L/R:", left_blocked, right_blocked)
        sleep(0.05)      #keep the loop fast so the encoders are read often


#stops at a point, signals the stop, and waits
def arrive(name, wait):
    stop_robot()
    if name == "Point B":
        print("Delivery complete at", name)
        log.stringTmpFile("Delivery complete", "status.txt")
    else:
        print("Arrived at", name)
        log.stringTmpFile("Arrived at " + name, "status.txt")
    sleep(wait)


if __name__ == "__main__":

    #starts the LIDAR (Lab 6)
    sensor = lidar.Lidar()
    sensor.connect()
    processor = sensor.run()
    sleep(2)                  #let the first scan arrive

    log.clear_file()                        #clear the old csv file in /tmp
    shaft_old = enc.readShaftPositions()            #first encoder reading

    try:
        turn_around()                       #turn around after the pickup, then start the path

        for point in points:                #go through each point in the path
            print("Driving to", point[0], "at (", point[1], ",", point[2], ")")
            go_to_point(point[0], point[1], point[2])
            arrive(point[0], point[3])

        turn_to(0.0)           #face the starting direction again (the direction it faced after turning around)
        stop_robot()
        log.stringTmpFile("Mission complete", "status.txt")
        print("Mission complete. Final position x:", round(x, 2), "y:", round(y, 2), "theta (deg):", round(np.degrees(theta), 1))

    except KeyboardInterrupt:
        print("Stopping SCUTTLE")

    finally:
        stop_robot()           #stop the motors
        sensor.kill(processor)      #stop the LIDAR
