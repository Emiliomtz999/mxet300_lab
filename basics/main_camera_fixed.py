#!/usr/bin/env python3
"""SCUTTLE delivery mission with a managed camera subprocess.

Put this file in basics, beside servo.py, buzzer.py and L3_delivery_vic.py.
Keep the camera package together in ComputerVision (or use --vision-dir).

Camera check, without importing/operating robot hardware:
    python3 -u main_camera_fixed.py --vision-dir ./ComputerVision --vision-only
Full mission, with an operator placing the object on the pickup platform:
    python3 -u main_camera_fixed.py --vision-dir ./ComputerVision

Graphs for the report:
    Every full mission is saved to run_logs/mission_<date>_<time>.csv (see L2_datalog.py).
    After the run finishes (or after Ctrl+C), make the graphs with:
    python3 plot_mission.py

The camera stays running until this program exits. Do not start a second
delivery_vision.py process, joystick controller, or route script alongside it.
"""
import argparse
import importlib
import importlib.util
import json
import math
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback

import L2_datalog as datalog   # standard library only; saves the run to run_logs/ for plot_mission.py

VISION_JSON = "/tmp/delivery_vision.json"
VISION_LOG = "/tmp/delivery_vision.log"
MAX_OBSERVATION_AGE_S = 0.5
STABLE_TIME_S = 1.0
GRIP_SETTLE_S = 1.0
WAIT_AT_DESTINATION_S = 10
TURN_ANGLE = math.pi
TURN_DIRECTION = 1
TURN_TOLERANCE = 0.06
TURN_TIMEOUT_S = 20


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vision-dir", type=Path, help="Folder containing delivery_vision.py and config.json")
    parser.add_argument("--vision-source", default="0")
    parser.add_argument("--vision-target", default="package_7")
    parser.add_argument("--vision-python", default=sys.executable,
                        help="Camera Python interpreter; defaults to the interpreter running this file")
    parser.add_argument("--vision-only", action="store_true", help="Monitor camera; do not import or use robot hardware")
    parser.add_argument("--web-port", type=int, default=8081)
    parser.add_argument("--pickup-mode", choices=("presence", "aligned", "range"), default="presence",
                        help="presence: operator places object on platform; aligned: calibrated image pose; range: distance threshold")
    parser.add_argument("--pickup-range-m", type=positive_number, default=0.25)
    parser.add_argument("--detection-timeout", type=positive_number, default=120,
                        help="Seconds to wait during a full mission; vision-only runs until Ctrl+C")
    args = parser.parse_args(argv)
    if not 1 <= args.web_port <= 65535:
        parser.error("--web-port must be from 1 to 65535")
    return args


def resolve_vision_dir(requested, base=None):
    base = Path(__file__).resolve().parent if base is None else Path(base)
    if requested is not None:
        folder = requested.expanduser().resolve()
    else:
        candidates = [base, base / "ComputerVision", base / "computer_vision", base / "computer_vision_1"]
        found = [p for p in candidates if (p / "delivery_vision.py").is_file()]
        if len(found) != 1:
            raise ValueError("Specify --vision-dir: could not choose one camera folder. Found: " + str(found))
        folder = found[0]
    required = ("delivery_vision.py", "config.json", "vision_core.py", "vision_io.py",
                "vision_range.py", "vision_web.py", "viewer.html")
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete camera folder {folder}: missing {', '.join(missing)}")
    return folder


def load_reader(folder):
    # vision_io uses only the standard library, so the mission interpreter
    # does not need OpenCV when --vision-python selects a separate environment.
    spec = importlib.util.spec_from_file_location("_mission_vision_io", folder / "vision_io.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_target


def read_json(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


class VisionRunner:
    def __init__(self, args, folder):
        self.args, self.folder = args, folder
        self.config = json.loads((folder / "config.json").read_text())
        self.profile = self.config["profiles"][args.vision_target]
        self.reader = load_reader(folder)
        self.proc = self.log = None
        self.session = None
        self.previous_session = None
        self.started = None
        self.max_age = min(MAX_OBSERVATION_AGE_S, float(self.config.get("max_frame_age_s", 0.5)))
        self.max_gap = float(self.config.get("max_frame_gap_s", 0.4))

    def command(self):
        # Do not resolve interpreter symlinks: that can bypass a virtualenv.
        interpreter = self.args.vision_python
        if "/" in interpreter:
            interpreter = str(Path(interpreter).expanduser().absolute())
        else:
            interpreter = shutil.which(interpreter)
        if not interpreter or not Path(interpreter).is_file():
            raise FileNotFoundError("Camera Python interpreter not found; check --vision-python")
        return [interpreter, "-u", str(self.folder / "delivery_vision.py"),
                "--config", str(self.folder / "config.json"),
                "--source", self.args.vision_source, "--target", self.args.vision_target,
                "--output", VISION_JSON, "--preview", "/tmp/delivery_preview.jpg",
                "--mask-preview", "/tmp/delivery_mask.jpg", "--web",
                "--web-port", str(self.args.web_port)]

    def start(self):
        command = self.command()
        self.previous_session = read_json(VISION_JSON).get("session_id")
        self.started = time.monotonic()
        print("Starting camera:", shlex.join(command), flush=True)
        print("Camera log:", VISION_LOG, flush=True)
        self.log = open(VISION_LOG, "w", buffering=1)
        try:
            self.proc = subprocess.Popen(command, cwd=str(self.folder), stdin=subprocess.DEVNULL,
                                         stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            self.log.close()
            self.log = None
            raise

    def check_process(self):
        if self.proc is None or self.proc.poll() is not None:
            try:
                tail = "\n".join(Path(VISION_LOG).read_text(errors="replace").splitlines()[-18:])
            except OSError:
                tail = "Camera log unavailable."
            raise RuntimeError("Camera process exited.\n" + tail)

    def same_run(self, state):
        session = state.get("session_id")
        stamp = state.get("captured_monotonic")
        if (not isinstance(session, str) or not session or session == self.previous_session
                or isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp) or stamp < self.started):
            return False
        if self.session is not None and session != self.session:
            return False
        return True

    def wait_started(self, timeout=15):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check_process()
            state = read_json(VISION_JSON)
            if self.same_run(state):
                age = time.monotonic() - state["captured_monotonic"]
                if (state.get("live_source") is True and not state.get("error")
                        and state.get("target_name") == self.args.vision_target
                        and isinstance(state.get("frame_id"), int) and state["frame_id"] > 0
                        and 0 <= age <= self.max_age):
                    self.session = state["session_id"]
                    print(f"Camera is producing live frames. Viewer: http://scuttle-27:{self.args.web_port}", flush=True)
                    return
            time.sleep(0.05)
        raise TimeoutError("No fresh frames from the new camera process. Check " + VISION_LOG)

    def read(self):
        self.check_process()
        state, reason = self.reader(VISION_JSON, self.args.vision_target, self.max_age)
        if state is None:
            return None, reason
        if not self.same_run(state):
            return None, "different_camera_run"
        if state.get("error"):
            return None, "camera_error"
        if self.profile["method"] == "aruco" and state["target"].get("marker_id") != self.profile["marker_id"]:
            return None, "wrong_marker_id"
        return state, "ok"

    def close(self):
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            if self.log is not None:
                self.log.close()


def pickup_decision(state, mode, range_limit):
    if state is None:
        return False, "waiting for one fresh, stable target"
    if state["target"].get("clipped") is not False:
        return False, "marker must be fully visible"
    if mode == "presence":
        return True, "marker present; operator must place object on the platform"
    if mode == "aligned":
        if state.get("pickup_calibrated") is not True:
            return False, "pickup image position has not been calibrated"
        return (state.get("aligned_for_pickup") is True, "checking calibrated pickup position")
    distance = state["target"].get("distance") or {}
    value = distance.get("range_m")
    if (state.get("camera_calibrated") is not True or distance.get("valid") is not True
            or isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        return False, "valid calibrated camera-to-marker distance required"
    return value <= range_limit, f"camera-to-marker distance {value:.3f} m; limit {range_limit:.3f} m"


class ReadyStreak:
    """Measure readiness across new frames, not repeated reads of one JSON file."""
    def __init__(self, duration=STABLE_TIME_S, max_gap=0.4):
        self.duration, self.max_gap = duration, max_gap
        self.reset()

    def reset(self):
        self.first = self.last_stamp = self.last_frame = None
        self.confirmed = False

    def update(self, state, ready):
        if not ready or state is None:
            self.reset()
            return False
        stamp, frame_id = state["captured_monotonic"], state["frame_id"]
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id <= 0:
            self.reset()
            return False
        if frame_id == self.last_frame and stamp == self.last_stamp:
            return self.confirmed
        if self.last_stamp is not None and (frame_id <= self.last_frame
                or not 0 < stamp - self.last_stamp <= self.max_gap):
            self.reset()
        if self.first is None:
            self.first = stamp
        self.last_stamp, self.last_frame = stamp, frame_id
        self.confirmed = stamp - self.first >= self.duration
        return self.confirmed


def monitor(vision, args, wait_for_pickup=False):
    gate = ReadyStreak(max_gap=vision.max_gap)
    started = time.monotonic()
    last_message, next_print = None, 0.0
    seen_logged = wrong_logged = False
    while True:
        if wait_for_pickup and time.monotonic() - started > args.detection_timeout:
            raise TimeoutError("Timed out waiting for a stable pickup target")
        state, reason = vision.read()
        ready, why = pickup_decision(state, args.pickup_mode, args.pickup_range_m)
        confirmed = gate.update(state, ready)
        status = state["status"] if state else reason
        if wait_for_pickup:
            # Times for the report: when the QR code was first seen and when pickup was confirmed.
            if state is not None and not seen_logged:
                datalog.event("marker_seen", f"{time.monotonic() - started:.2f} s after camera check started")
                seen_logged = True
            if reason == "wrong_marker_id" and not wrong_logged:
                datalog.event("wrong_marker", "a marker with a different ID was seen")
                wrong_logged = True
        label = "READY" if confirmed else "CONFIRMING" if ready else "HOLD"
        message = f"Vision: {status} | pickup: {label} | {why}"
        if message != last_message or time.monotonic() >= next_print:
            print(message, flush=True)
            last_message, next_print = message, time.monotonic() + 2
        if confirmed and wait_for_pickup:
            print("Pickup condition confirmed on consecutive fresh frames.", flush=True)
            datalog.event("pickup_confirmed", f"{time.monotonic() - started:.2f} s after camera check started")
            return
        time.sleep(0.05)


def cleanup_call(label, callback):
    try:
        callback()
    except Exception as error:
        print(f"Cleanup warning ({label}): {error}", file=sys.stderr, flush=True)


def turn_in_place(path, enc):
    print("Rotating 180 degrees", flush=True)
    path.shaft_old = enc.readShaftPositions()
    path.x = path.y = path.theta = 0.0
    last_theta, turned, started = path.theta, 0.0, time.monotonic()
    try:
        while True:
            path.update_position()
            path.record_row("Turn 180: turning", None)     # saved for the heading graph
            turned += path.wrap_angle(path.theta - last_theta)
            last_theta = path.theta
            remaining = TURN_ANGLE - TURN_DIRECTION * turned
            if remaining < TURN_TOLERANCE:
                break
            if time.monotonic() - started > TURN_TIMEOUT_S:
                raise TimeoutError("180-degree turn timed out; aborting instead of starting the route")
            speed = max(path.min_turn_velocity, min(path.turn_velocity, path.k_heading * remaining))
            path.drive_smooth(0.0, TURN_DIRECTION * speed)
            time.sleep(path.loop_time)
    finally:
        path.stop_robot()
    time.sleep(0.5)
    print(f"Turn complete ({math.degrees(turned):.1f} degrees)", flush=True)
    datalog.event("turn_complete", f"{math.degrees(turned):.1f} deg")


def drive_route(path, route, sensor):
    for name, x_goal, y_goal in route:
        print(f"Driving to {name}: ({x_goal}, {y_goal})", flush=True)
        path.go_to_point(name, x_goal, y_goal, sensor)


def run_mission(vision, args):
    # Lazy imports ensure --vision-only never initializes motor/servo GPIO.
    modules = {}
    sensor = processor = None
    completed = False
    datalog.start("mission")       # run_logs/mission_<date>_<time>.csv
    try:
        for name in ("servo", "buzzer", "L1_encoder", "L1_lidar", "L1_log", "L3_delivery_vic"):
            modules[name] = importlib.import_module(name)
        servo, buzzer = modules["servo"], modules["buzzer"]
        enc, lidar, log = modules["L1_encoder"], modules["L1_lidar"], modules["L1_log"]
        path = modules["L3_delivery_vic"]
        path.stop_robot()
        path.log_settings(path.points + [["Start", 0.0, 0.0]])
        datalog.set_phase("pickup")
        print("Opening gripper. Place the marked object on the platform.", flush=True)
        servo.open_servo(smooth=False)
        monitor(vision, args, wait_for_pickup=True)
        print("Closing gripper...", flush=True)
        servo.close_servo()
        datalog.event("gripper_closed")
        time.sleep(GRIP_SETTLE_S)
        # Keep the camera and browser preview running throughout the mission.
        sensor = lidar.Lidar()
        sensor.connect()
        processor = sensor.run()
        time.sleep(2.0)
        log.clear_file()
        datalog.set_phase("turn")
        turn_in_place(path, enc)
        # The original route's +x direction starts AFTER the 180-degree turn.
        path.x = path.y = path.theta = 0.0
        path.shaft_old = enc.readShaftPositions()
        datalog.set_phase("outbound")
        drive_route(path, path.points, sensor)
        path.stop_robot()
        print("Arrived at destination.", flush=True)
        datalog.event("arrived_destination")
        datalog.set_phase("dropoff")
        datalog.event("buzzer_song")
        buzzer.play_song(buzzer.SONG)
        servo.open_servo()
        datalog.event("gripper_opened")
        time.sleep(WAIT_AT_DESTINATION_S)
        return_route = list(reversed(path.points[:-1])) + [["Start", 0.0, 0.0]]
        datalog.set_phase("return")
        drive_route(path, return_route, sensor)
        path.stop_robot()
        print("Mission complete.", flush=True)
        datalog.event("mission_complete", f"odometry end point x={path.x:.3f} y={path.y:.3f}")
        completed = True
    finally:
        if not completed:
            datalog.event("mission_stopped", "stopped before the mission finished (Ctrl+C or error)")
        datalog.stop()
        if datalog.path():
            print("Mission data saved to", datalog.path(), "-> run: python3 plot_mission.py", flush=True)
        path = modules.get("L3_delivery_vic")
        if path is not None:
            cleanup_call("motors", path.stop_robot)
        # Release the servo/buzzer before a possibly slow LIDAR shutdown.
        for name in ("servo", "buzzer"):
            if name in modules:
                cleanup_call(name, modules[name].cleanup)
        if processor is not None:
            cleanup_call("LIDAR", lambda: sensor.kill(processor))
        elif sensor is not None and hasattr(sensor, "lidar"):
            cleanup_call("LIDAR socket", sensor.lidar.close)


def main(argv=None):
    args = parse_args(argv)
    vision = None
    try:
        folder = resolve_vision_dir(args.vision_dir)
        vision = VisionRunner(args, folder)
        print(f"Target: {args.vision_target}; method: {vision.profile['method']}; pickup mode: {args.pickup_mode}", flush=True)
        if args.vision_only:
            print("CAMERA-ONLY TEST: robot hardware modules will not be imported. Ctrl+C to stop.", flush=True)
        elif args.pickup_mode == "presence":
            print("PLATFORM MODE: place the object in the claws before presenting its marker.", flush=True)
        vision.start()
        vision.wait_started()
        if args.vision_only:
            monitor(vision, args)
        else:
            run_mission(vision, args)
        return 0
    except KeyboardInterrupt:
        print("Stopping mission and camera...", flush=True)
        return 130
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if vision is not None:
            cleanup_call("camera", vision.close)


def terminate(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main())
