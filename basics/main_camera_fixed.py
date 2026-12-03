#!/usr/bin/env python3
"""
main.py - SCUTTLE delivery mission

Sequence:
  1. Open gripper
  2. Run camera detector, wait for the QR-coded object on the platform
  3. Close gripper (pick up)
  4. Rotate 180 degrees
  5. Drive the delivery path (LIDAR stop-and-wait on obstacles)
  6. Buzzer, open gripper, wait 10 s
  7. Drive back to the start point

RUN BEFORE STARTING:
    sudo ip addr add 192.168.6.2/24 dev eth0
    python3 main.py

FILES THAT MUST BE IN THE SAME FOLDER:
    servo.py, buzzer.py, delivery_vision.py (+ vision_core/io/range/web, config.json),
    L3_delivery_vic.py (your path file; rename the import below if yours is
    called L3_delivery_path.py)
"""
import json
import subprocess
import sys
import time
from pathlib import Path
from time import sleep

import numpy as np

import L1_encoder as enc
import L1_lidar as lidar
import L1_log as log
import servo
import buzzer
import L3_delivery_vic as path      # <-- your delivery path file (no .py)

# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------

# Vision
VISION_SCRIPT = Path(__file__).with_name("delivery_vision.py")
VISION_SOURCE = "0"                    # camera index
VISION_TARGET = "package_7"            # profile name in config.json
VISION_WEB = True                      # True = same as running with --web (browser preview on port 8081)
VISION_JSON = "/tmp/delivery_vision.json"
VISION_LOG = "/tmp/delivery_vision.log"
MAX_OBSERVATION_AGE_S = 1.0            # ignore stale detector output
PICKUP_RANGE_M = 0.25                  # used only if no pickup position was calibrated
REQUIRE_RANGE = False                  # True = refuse to grab unless range is valid
STABLE_TIME_S = 1.0                    # object must be "good" this long before grabbing
DETECTION_TIMEOUT_S = 120              # give up waiting for the object (0 = wait forever)

# Approach (creep forward so the gripper reaches the object)
APPROACH_DISTANCE_M = 3 * 0.0254       # 2 inches
APPROACH_SPEED = 0.10                  # m/s (slow and gentle)
APPROACH_TIMEOUT_S = 6

# Gripper
GRIP_SETTLE_S = 1.0                    # let the gripper finish closing before moving
RELEASE_AT_DESTINATION = True          # open gripper at drop-off so the item can be taken

# Turn
TURN_ANGLE = np.pi                     # 180 degrees
TURN_DIRECTION = 1                     # +1 = left (CCW), -1 = right (CW)
TURN_TOLERANCE = 0.06                  # rad
TURN_TIMEOUT_S = 20

# Delivery
WAIT_AT_DESTINATION_S = 10

# ---------------------------------------------------------------------
# VISION
# ---------------------------------------------------------------------

def start_vision():
    cmd = [sys.executable, "-u", str(VISION_SCRIPT),
           "--source", VISION_SOURCE,
           "--target", VISION_TARGET,
           "--output", VISION_JSON]      # default preview JPEGs in /tmp feed Node-RED
    if VISION_WEB:
        cmd.append("--web")
    logfile = open(VISION_LOG, "w")
    proc = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT)
    return proc, logfile


def stop_vision(proc, logfile):
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()                # detector handles SIGTERM cleanly
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    if logfile is not None:
        logfile.close()


def read_observation():
    """Return the detector's latest JSON if it is fresh and live, else None."""
    try:
        with open(VISION_JSON) as f:
            state = json.load(f)
    except (OSError, ValueError):
        return None

    if not state.get("live_source"):
        return None
    if state.get("error"):
        return None
    if time.time() - state.get("captured_unix", 0) > MAX_OBSERVATION_AGE_S:
        return None
    return state


def object_ready(state):
    """True when the object is stably detected and in position to grab.

    If a pickup position was calibrated (--calibrate-pickup), the detector's
    own "aligned_for_pickup" flag decides. Otherwise fall back to a stable
    single target within PICKUP_RANGE_M.
    """
    if state is None or not state.get("stable") or not state.get("target"):
        return False
    if state.get("pickup_calibrated"):
        return bool(state.get("aligned_for_pickup"))

    distance = state["target"].get("distance")
    if distance and distance.get("valid"):
        return distance["range_m"] <= PICKUP_RANGE_M
    return not REQUIRE_RANGE


def wait_for_object(proc):
    """Block until the object has been ready for STABLE_TIME_S."""
    print("Waiting for object on the platform...")
    ready_since = None
    started = time.monotonic()
    last_print = 0.0

    while True:
        if proc.poll() is not None:
            try:
                with open(VISION_LOG) as f:
                    tail = "".join(f.readlines()[-15:])
            except OSError:
                tail = "(no log)"
            raise RuntimeError("Vision process exited. Last log lines:\n" + tail)
        if DETECTION_TIMEOUT_S and time.monotonic() - started > DETECTION_TIMEOUT_S:
            raise TimeoutError("No object detected within timeout")

        state = read_observation()
        if object_ready(state):
            if ready_since is None:
                ready_since = time.monotonic()
            elif time.monotonic() - ready_since >= STABLE_TIME_S:
                print("Object detected and in range.")
                return
        else:
            ready_since = None

        if time.monotonic() - last_print > 2.0:
            status = state["status"] if state else "no data"
            print("  vision status:", status)
            last_print = time.monotonic()
        sleep(0.05)


# ---------------------------------------------------------------------
# TURN IN PLACE
# ---------------------------------------------------------------------

def turn_in_place(angle=TURN_ANGLE, direction=TURN_DIRECTION):
    """Rotate in place by 'angle' radians using the wheel encoders."""
    print("Rotating", round(np.degrees(angle)), "degrees")
    path.shaft_old = enc.readShaftPositions()
    path.x, path.y, path.theta = 0.0, 0.0, 0.0
    last_theta = path.theta
    turned = 0.0
    started = time.monotonic()

    while True:
        path.update_position()
        turned += path.wrap_angle(path.theta - last_theta)
        last_theta = path.theta

        remaining = angle - abs(turned)
        if remaining < TURN_TOLERANCE:
            break
        if time.monotonic() - started > TURN_TIMEOUT_S:
            print("Turn timed out - continuing")
            break

        speed = max(path.min_turn_velocity,
                    min(path.turn_velocity, path.k_heading * remaining))
        path.drive_smooth(0.0, direction * speed)
        sleep(path.loop_time)

    path.stop_robot()
    sleep(0.5)
    print("Turn complete (", round(np.degrees(abs(turned)), 1), "deg )")


def drive_forward(distance_m=APPROACH_DISTANCE_M, speed=APPROACH_SPEED):
    """Drive straight ahead by distance_m using the wheel encoders."""
    print("Approaching object:", round(distance_m / 0.0254, 1), "in")
    path.shaft_old = enc.readShaftPositions()
    path.x, path.y, path.theta = 0.0, 0.0, 0.0
    started = time.monotonic()

    while True:
        path.update_position()
        if path.x >= distance_m:
            break
        if time.monotonic() - started > APPROACH_TIMEOUT_S:
            print("Approach timed out - continuing")
            break
        path.drive_smooth(speed, 0.0)
        sleep(path.loop_time)

    path.stop_robot()
    sleep(0.3)
    print("Approach complete (", round(path.x / 0.0254, 1), "in )")


def reset_frame():
    """Make the current position/heading the new origin (0, 0, facing +x)."""
    path.x, path.y, path.theta = 0.0, 0.0, 0.0
    path.shaft_old = enc.readShaftPositions()


# ---------------------------------------------------------------------
# MISSION
# ---------------------------------------------------------------------

def drive_route(route, sensor):
    for name, x_goal, y_goal in route:
        print("\nDriving to", name, "at (", x_goal, ",", y_goal, ")")
        path.go_to_point(name, x_goal, y_goal, sensor)


def main():
    vision_proc = None
    vision_log = None
    sensor = None
    lidar_proc = None

    try:
        # --- 1. Gripper open, ready for the object --------------------
        print("Opening gripper...")
        servo.open_servo(smooth=False)

        # --- 2. Wait for the object -----------------------------------
        vision_proc, vision_log = start_vision()
        wait_for_object(vision_proc)
        stop_vision(vision_proc, vision_log)      # free the camera and CPU
        vision_proc = vision_log = None

        # --- 3. Creep forward, then pick up ----------------------------
        drive_forward()
        print("Closing gripper on object...")
        servo.close_servo()
        sleep(GRIP_SETTLE_S)
        # NOTE: do NOT call servo.release() here - it would drop the object.

        # --- 4. LIDAR + start frame -----------------------------------
        sensor = lidar.Lidar()
        print("Connecting to LIDAR...")
        sensor.connect()
        lidar_proc = sensor.run()
        sleep(2.0)
        log.clear_file()

        # --- 5. Rotate 180, then make "forward" the new +x direction ---
        turn_in_place()
        reset_frame()

        # --- 6. Outbound route ----------------------------------------
        print("Starting delivery route.")
        drive_route(path.points, sensor)

        # --- 7. Arrival: buzzer, release, wait ------------------------
        path.stop_robot()
        print("Arrived at destination.")
        buzzer.play_song(buzzer.SONG)       # delivery tune on the music buzzer (GPIO16)
        if RELEASE_AT_DESTINATION:
            servo.open_servo()
        print("Waiting", WAIT_AT_DESTINATION_S, "seconds...")
        sleep(WAIT_AT_DESTINATION_S)

        # --- 8. Return: back through the same waypoints to start -------
        return_route = list(reversed(path.points[:-1])) + [["Start", APPROACH_DISTANCE_M, 0.0]]
        print("Returning to start.")
        drive_route(return_route, sensor)

        path.stop_robot()
        print("\nMission complete.")

    except KeyboardInterrupt:
        print("\nKeyboard interrupt. Stopping SCUTTLE.")

    finally:
        path.stop_robot()
        stop_vision(vision_proc, vision_log)
        if lidar_proc is not None:
            sensor.kill(lidar_proc)
        servo.cleanup()
        buzzer.cleanup()
        print("Everything shut down.")


if __name__ == "__main__":
    main()
