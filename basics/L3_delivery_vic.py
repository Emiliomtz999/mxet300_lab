# SCUTTLE waypoint delivery path
# Route:
#   1. Forward 1.3 meters
#   2. Turn right and travel 1.5 meters
#   3. Continue in the same direction for another 1.0 meter
#
# Obstacle behavior:
#   - The LIDAR checks the path ahead.
#   - If an obstacle is too close, SCUTTLE stops immediately.
#   - It waits until the path is clear, then continues toward the SAME waypoint.
#   - It does not try to drive around obstacles.
#
# RUN BEFORE STARTING:
#   sudo ip addr add 192.168.6.2/24 dev eth0
#   python3 L3_delivery_path.py

import numpy as np
import time
from time import sleep

import L1_encoder as enc
import L1_lidar as lidar
import L1_log as log
import L2_vector as vec
import L2_kinematics as kin
import L2_inverse_kinematics as ik
import L2_speed_control as sc
import buzzer


pi = np.pi

# ---------------------------------------------------------------------
# ROUTE
# The robot starts at (0, 0), facing the +x direction.
# Positive y is LEFT; negative y is RIGHT.
# Point A: 1.3 m forward.
# Point B: 1.5 m to the right of Point A.
# Final:   another 1.0 m to the right of Point B.
# ---------------------------------------------------------------------


points = [
    ["Point A", 1.3, 0.0],
    ["Point B", 1.3, -2.2],
    ["Final destination", 0.7, -2.2],
]

# ---------------------------------------------------------------------
# DRIVING SETTINGS
# ---------------------------------------------------------------------

forward_velocity = 0.20       # maximum forward speed (m/s)
turn_velocity = 0.60          # maximum turning speed (rad/s)
min_turn_velocity = 0.25      # minimum turning speed while outside tolerance
max_theta_dot = 0.80          # maximum steering correction while driving (rad/s)

k_heading = 1.5               # heading correction gain
point_tolerance = 0.08        # stop when within this distance of waypoint (m)
heading_tolerance = 0.08      # acceptable heading error (rad)
slow_down_distance = 0.45     # begin slowing down this far from waypoint (m)

# Smooth speed changes. These limit how quickly the commanded speeds change.
linear_acceleration = 0.30    # m/s^2
angular_acceleration = 1.20   # rad/s^2
loop_time = 0.05              # control-loop period (seconds)

# ---------------------------------------------------------------------
# LIDAR / OBSTACLE SETTINGS
# Measure these values on your actual SCUTTLE and adjust if needed.
# ---------------------------------------------------------------------

robot_front = 0.33
robot_back = -0.10
robot_half_width = 0.25
path_half_width = 0.35

stop_distance = 0.40          # stop if an obstacle is this close ahead (m)
clear_margin = 0.15           # require this much extra clearance before moving
clear_scans_required = 3      # require several clear scans to avoid flickering

no_obstacle = 9.99

# ---------------------------------------------------------------------
# ROBOT STATE
# ---------------------------------------------------------------------

x = 0.0
y = 0.0
theta = 0.0

shaft_old = np.array([0.0, 0.0])
count = 0

# Last commanded speeds, used for smooth acceleration/deceleration.
last_x_dot = 0.0
last_theta_dot = 0.0


def wrap_angle(angle):
    """Keep an angle between -pi and pi."""
    return (angle + pi) % (2 * pi) - pi


def stop_robot():
    """Stop immediately. Used for obstacles and emergency stopping."""
    global last_x_dot, last_theta_dot

    sc.driveOpenLoop(np.array([0.0, 0.0]))
    sc.u_integral = np.zeros(2)

    last_x_dot = 0.0
    last_theta_dot = 0.0


def limit_change(target, current, max_change):
    """Limit how much a speed command can change in one control loop."""
    difference = target - current
    difference = np.clip(difference, -max_change, max_change)
    return current + difference


def drive_smooth(x_dot, theta_dot):
    """Drive using closed-loop wheel speed control with ramped commands."""
    global last_x_dot, last_theta_dot

    last_x_dot = limit_change(
        x_dot, last_x_dot, linear_acceleration * loop_time
    )
    last_theta_dot = limit_change(
        theta_dot, last_theta_dot, angular_acceleration * loop_time
    )

    pd_targets = ik.getPdTargets(
        np.array([last_x_dot, last_theta_dot])
    )
    pd_currents = kin.getPdCurrent()
    sc.driveClosedLoop(pd_targets, pd_currents, 0)


def update_position():
    """Read the wheel encoders and update x, y, and heading."""
    global x, y, theta, shaft_old

    shaft_new = enc.readShaftPositions()
    wheel_travel = kin.phiTravels(shaft_old, shaft_new)

    # Ignore an implausibly large encoder change.
    # Keep the previous reading so the next update can measure from it.
    if abs(wheel_travel[0]) > 90 or abs(wheel_travel[1]) > 90:
        print("Skipped a bad encoder reading")
        return

    shaft_old = shaft_new

    wheel_travel = np.radians(wheel_travel)
    chassis = np.matmul(kin.A, wheel_travel)

    dx = chassis[0]
    dtheta = chassis[1]

    heading_mid = theta + dtheta / 2.0
    x += dx * np.cos(heading_mid)
    y += dx * np.sin(heading_mid)
    theta = wrap_angle(theta + dtheta)


def check_path(scan):
    """
    Find the closest LIDAR point in the corridor directly ahead.

    Returns the gap between the robot's front and the closest obstacle.
    A missing scan is treated as blocked, so the robot stops safely.
    """
    if scan is None:
        return 0.0

    valid = vec.getValid(scan)
    gap = no_obstacle

    for point in valid:
        xy = vec.polar2cart(point[0], point[1])
        px = xy[0]
        py = xy[1]

        # Ignore LIDAR points that fall inside the robot body.
        if robot_back < px < robot_front and abs(py) < robot_half_width:
            continue

        # Only consider objects in the forward travel corridor.
        if px > robot_front and abs(py) < path_half_width:
            distance_from_front = px - robot_front
            if distance_from_front < gap:
                gap = distance_from_front

    return gap


def log_data(status, gap):
    """Log position and status for the existing Node-RED / Excel workflow."""
    global count
    count += 1

    log.tmpFile(x, "x_position.txt")
    log.tmpFile(y, "y_position.txt")
    log.tmpFile(np.degrees(theta), "heading.txt")
    log.tmpFile(gap, "obstacle_gap.txt")
    log.stringTmpFile(status, "status.txt")

    log.csv_write([
        count,
        round(x, 3),
        round(y, 3),
        round(np.degrees(theta), 1),
        round(gap, 2),
        status
    ])


def go_to_point(name, x_goal, y_goal, sensor):
    """
    Travel to one waypoint.

    The robot turns toward the waypoint, drives toward it, and continuously
    corrects its heading. If the LIDAR detects an obstacle in front, it stops
    and waits until the path has been clear for several scans.
    """
    global last_x_dot, last_theta_dot

    state = "turn"
    clear_scan_count = 0

    while True:
        update_position()

        dx = x_goal - x
        dy = y_goal - y
        distance = np.sqrt(dx**2 + dy**2)

        target_heading = np.arctan2(dy, dx)
        heading_error = wrap_angle(target_heading - theta)

        scan = sensor.get()
        gap = check_path(scan)

        # Reaching the waypoint ends this segment.
        if distance < point_tolerance:
            stop_robot()
            log_data("Arrived at " + name, gap)
            print("Arrived at", name)
            return

        x_dot = 0.0
        theta_dot = 0.0

        # If something is too close, stop immediately in every movement state.
        # The robot will not steer around it.
        if state != "blocked" and gap < stop_distance:
            state = "blocked"
            clear_scan_count = 0
            stop_robot()
            print("Obstacle detected. SCUTTLE is waiting.")
            buzzer.beep_times(3) 


        if state == "blocked":
            # Stay stopped until the obstacle has moved far enough away.
            stop_robot()

            if gap >= stop_distance + clear_margin:
                clear_scan_count += 1
            else:
                clear_scan_count = 0

            if clear_scan_count >= clear_scans_required:
                state = "drive"
                clear_scan_count = 0
                print("Path is clear. Continuing to", name)

        elif state == "turn":
            if abs(heading_error) < heading_tolerance:
                state = "drive"
            else:
                theta_dot = np.sign(heading_error) * max(
                    min_turn_velocity,
                    min(turn_velocity, k_heading * abs(heading_error))
                )

        elif state == "drive":
            # If the robot is facing very far away from the waypoint,
            # turn in place before driving again.
            if abs(heading_error) > pi / 2:
                state = "turn"
            else:
                # Slow down as the robot approaches the waypoint.
                speed_scale = min(1.0, distance / slow_down_distance)
                x_dot = forward_velocity * speed_scale

                # Continuously steer toward the waypoint.
                theta_dot = k_heading * heading_error
                theta_dot = float(np.clip(
                    theta_dot, -max_theta_dot, max_theta_dot
                ))

        # Send the movement command. Blocked state always stays stopped.
        if state == "blocked":
            stop_robot()
        else:
            drive_smooth(x_dot, theta_dot)

        log_data(name + ": " + state, gap)

        print(
            name,
            "|", state,
            "| x:", round(x, 2),
            "| y:", round(y, 2),
            "| heading:", round(np.degrees(theta), 1),
            "| distance:", round(distance, 2),
            "| obstacle gap:", round(gap, 2)
        )

        sleep(loop_time)


def main():
    global shaft_old

    sensor = lidar.Lidar()
    processor = None

    try:
        print("Connecting to LIDAR...")
        sensor.connect()
        processor = sensor.run()
        sleep(2.0)  # Allow the first LIDAR scans to arrive.

        log.clear_file()

        # Establish the initial encoder reference before moving.
        shaft_old = enc.readShaftPositions()

        print("Starting SCUTTLE route.")
        print("Route: forward 1.3 m, right 1.5 m, right another 1.0 m.")

        for point in points:
            name, x_goal, y_goal = point

            print(
                "\nDriving to", name,
                "at (", x_goal, ",", y_goal, ")"
            )

            go_to_point(name, x_goal, y_goal, sensor)

        stop_robot()
        log.stringTmpFile("Mission complete", "status.txt")

        print("\nMission complete.")
        print(
            "Final estimated position:",
            "x =", round(x, 2),
            "m, y =", round(y, 2), "m"
        )

    except KeyboardInterrupt:
        print("\nKeyboard interrupt. Stopping SCUTTLE.")

    finally:
        stop_robot()

        if processor is not None:
            sensor.kill(processor)

        print("Motors stopped and LIDAR shut down.")


if __name__ == "__main__":
    main()
