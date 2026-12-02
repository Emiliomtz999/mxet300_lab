#!/usr/bin/env python3
"""Diagnose this Python environment and optionally probe a camera. No motors."""
import argparse
import ast
import glob
import json
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Optional camera index, e.g. 0, or raw MJPEG URL")
    parser.add_argument("--target", default="lab_color")
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args(argv)
    if not 0 < args.timeout < 120:
        parser.error("--timeout must be between 0 and 120 seconds")
    root = Path(__file__).resolve().parent
    print("Delivery camera diagnostics", flush=True)
    print(f"Python: {sys.executable}\nVersion: {sys.version.split()[0]}", flush=True)
    print(f"Virtual environment: {sys.prefix != sys.base_prefix}\nFolder: {root}", flush=True)
    failures = 0
    for name in ("delivery_vision.py", "vision_core.py", "vision_io.py", "vision_web.py",
                 "vision_range.py", "calibrate_camera.py", "viewer.html", "config.json"):
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            print(f"FAIL: {name} is missing or empty", flush=True)
            failures += 1
            continue
        print(f"OK: {name} ({path.stat().st_size} bytes)", flush=True)
        if name.endswith(".py"):
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except (SyntaxError, UnicodeError) as exc:
                failures += 1
                print(f"FAIL: Python syntax/encoding: {exc}", flush=True)
    try:
        import cv2
        import numpy as np
        print(f"OpenCV: {cv2.__version__} from {cv2.__file__}", flush=True)
        print(f"NumPy: {np.__version__}; ArUco available: {hasattr(cv2, 'aruco')}", flush=True)
        from vision_core import load_config, Detector
        config = load_config(root / "config.json")
        Detector(config, args.target)
        print(f"OK: config and target {args.target!r}", flush=True)
        from vision_range import load_calibration
        calibration, note = load_calibration(config, root / "config.json", args.source)
        print(f"Range calibration: {note}", flush=True)
        if calibration is None:
            print("Detection can still work; metric range remains unavailable until calibration.", flush=True)
    except Exception as exc:
        failures += 1
        print(f"FAIL: imports/config: {type(exc).__name__}: {exc}", flush=True)
        print("Run the package installation with this same Python interpreter.", flush=True)
    try:
        result = subprocess.run([sys.executable, "-u", str(root / "delivery_vision.py"), "--help"],
                                capture_output=True, text=True, timeout=args.timeout)
        if result.returncode != 0 or "--source" not in result.stdout:
            failures += 1
            print("FAIL: delivery_vision.py --help did not run normally.", flush=True)
            print(result.stdout + result.stderr or "No output: file may be incomplete or lack its main entry point.", flush=True)
        else:
            print("OK: delivery_vision.py entry point and command-line parser", flush=True)
    except subprocess.TimeoutExpired:
        failures += 1
        print("FAIL: script startup timed out; inspect its imports and the installed file.", flush=True)
    print(f"Linux video devices: {glob.glob('/dev/video*') or 'none found'}", flush=True)
    for name in ("delivery_vision.json", "delivery_preview.jpg", "delivery_mask.jpg"):
        path = Path("/tmp") / name
        if path.exists():
            stat = path.stat()
            print(f"{path}: {stat.st_size} bytes, mode {oct(stat.st_mode & 0o777)}, owner UID {stat.st_uid}", flush=True)
            if path.suffix == ".json":
                try:
                    state = json.loads(path.read_text())
                    print(f"  Last status: {state.get('status')}; error: {state.get('error')}", flush=True)
                except (ValueError, OSError, AttributeError) as exc:
                    print(f"  Cannot parse status: {exc}", flush=True)
        else:
            print(f"{path}: absent (expected before the first successful startup)", flush=True)
    if args.source is not None:
        print(f"Probing source {args.source!r} in a separate process (timeout {args.timeout:g}s)...", flush=True)
        # A subprocess bounds native VideoCapture open/read calls that can block.
        code = '''import cv2, sys
source = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]
camera = cv2.VideoCapture(source)
try:
    print("Camera opened:", camera.isOpened(), flush=True)
    if not camera.isOpened():
        sys.exit(2)
    ok, frame = camera.read()
    print("Frame received:", bool(ok and frame is not None), flush=True)
    if ok and frame is not None:
        print("Image dimensions:", frame.shape, flush=True)
    sys.exit(0 if ok and frame is not None else 3)
finally:
    camera.release()
'''
        try:
            result = subprocess.run([sys.executable, "-u", "-c", code, args.source],
                                    capture_output=True, text=True, timeout=args.timeout)
            print(result.stdout + result.stderr, end="", flush=True)
            if result.returncode:
                failures += 1
                print("FAIL: camera probe. Check device/index, permissions, cable and other camera programs.", flush=True)
        except subprocess.TimeoutExpired as exc:
            failures += 1
            output = exc.stdout or b""
            print(output.decode(errors="replace") if isinstance(output, bytes) else output, flush=True)
            print("FAIL: camera probe timed out. Its child process was stopped.", flush=True)
    else:
        print("Camera hardware not tested. After stopping other camera programs, use --source 0.", flush=True)
    print(f"Finished: {failures} failed check(s).", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
