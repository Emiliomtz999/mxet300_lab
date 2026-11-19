"""Standalone test: default is LiDAR-only; --drive explicitly enables motors."""
import argparse
import fcntl
import os
import signal
import sys
import time

import L1_lidar
import L2_obstacle_avoid as oa

DRIVE = False
GOAL_HEADING = 0.0  # Robot-relative; this does not maintain a global compass goal.


def _terminate(signum, frame):
    raise KeyboardInterrupt


def _close_process_gpio():
    """Only for this standalone process, which must own its motor control.

    Never call this from a shared robot application: it closes that process's
    default gpiozero factory. It cannot release another process's GPIO claims.
    """
    module = sys.modules.get("gpiozero")
    if module is not None:
        factory = module.Device.pin_factory
        if factory is not None:
            factory.close()
            module.Device.pin_factory = None


def cleanup(motors, lidar, release_gpio):
    errors = []
    actions = [("motor stop", motors.stop), ("motor close", motors.close),
               ("LiDAR close", lidar.kill)]
    if release_gpio:
        actions.append(("GPIO close", _close_process_gpio))
    for name, action in actions:
        try:
            action()
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", action="store_true", default=DRIVE)
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Seconds to run after startup; 0 means until Ctrl+C")
    parser.add_argument("--ip", default=L1_lidar.SENSOR_IP)
    args = parser.parse_args(argv)
    if not 0 <= args.duration < float("inf"):
        parser.error("duration must be a finite nonnegative number")
    lidar, motors = L1_lidar.Lidar(args.ip), oa.MotorBridge()
    lock_file = None
    old_term = signal.signal(signal.SIGTERM, _terminate)
    exit_code = 0
    try:
        # Blocks duplicate copies of THIS test run by the same Pi user.
        # Other robot programs still need to be stopped separately.
        lock_path = f"/tmp/mxet300_lidar_avoid_{os.getuid()}.lock"
        lock_file = open(lock_path, "a")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another copy of this LiDAR test is still running") from exc
        print("Mode: " + ("DRIVE enabled; verified open-loop motor interface" if args.drive
                         else "LiDAR only; no motor imports"), flush=True)
        lidar.connect()
        lidar.run()
        deadline = time.monotonic() + 5.0
        while True:
            snapshot = lidar.get_snapshot()
            if snapshot["error"]:
                raise RuntimeError(snapshot["error"])
            if snapshot["scan"] is not None:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Connected, but no fresh LiDAR scan arrived within 5 seconds")
            time.sleep(0.05)
        avoider = oa.ObstacleAvoider(lidar)
        start, next_print = time.monotonic(), 0.0
        while args.duration == 0 or time.monotonic() - start < args.duration:
            v, w, status = avoider.get_command(GOAL_HEADING)
            if args.drive:
                # Recheck after potentially slow GPIO imports/initialization.
                if status not in ("NO_DATA", "BLOCKED"):
                    motors.initialize()
                    v, w, status = avoider.get_command(GOAL_HEADING)
                motors.drive(v, w)
            now = time.monotonic()
            if now >= next_print:
                print(f"{status:9s} v={v:.2f} m/s w={w:+.2f} rad/s | {avoider.detail}", flush=True)
                next_print = now + 0.25
            if lidar.get_snapshot()["error"]:
                raise RuntimeError(lidar.get_snapshot()["error"])
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Stopping test.", flush=True)
    except Exception as exc:
        exit_code = 1
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "GPIO busy" in str(exc):
            print("A GPIO line is already claimed. Stop the identified motor-control owner before retrying.", file=sys.stderr)
    finally:
        # Ignore a second Ctrl+C/SIGTERM while issuing the stop and closing TCP.
        old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            errors = cleanup(motors, lidar, release_gpio=args.drive)
            for error in errors:
                print("Cleanup error: " + error, file=sys.stderr)
            if errors:
                exit_code = 1
        finally:
            if lock_file is not None:
                lock_file.close()
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
