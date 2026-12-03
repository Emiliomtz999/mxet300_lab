#!/usr/bin/env python3
"""Camera-only detector. For SSH: python3 -u delivery_vision.py --source 0 --web"""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
import signal
import sys
import time
import uuid
from pathlib import Path

VERSION = "3.1-multi-marker"
if __name__ == "__main__":
    print(f"Delivery vision {VERSION}\nFile: {Path(__file__).resolve()}\nPython: {sys.executable}", flush=True)

import cv2
import numpy as np

from vision_core import Tracker, annotate, load_config, resize_frame, validate_config
from vision_io import atomic_json, boot_id
from vision_range import load_calibration


def camera_source(value):
    return int(value) if str(value).isdigit() else str(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--target", default="lab_color", help="Profile name in config.json")
    parser.add_argument("--source", default="0", help="USB index, raw MJPEG URL, or video path")
    parser.add_argument("--image", help="Analyze one image; output cannot be consumed as live control data")
    parser.add_argument("--offline", action="store_true", help="Required for replay video; blocks live-control use")
    parser.add_argument("--output", default="/tmp/delivery_vision.json")
    parser.add_argument("--show", action="store_true", help="OpenCV windows; requires a graphical desktop")
    parser.add_argument("--preview", default="/tmp/delivery_preview.jpg",
                        help="Latest annotated JPEG for Node-RED")
    parser.add_argument("--mask-preview", default="/tmp/delivery_mask.jpg")
    parser.add_argument("--web", action="store_true", help="Serve browser preview; no graphical desktop needed")
    parser.add_argument("--web-host", default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=8081)
    parser.add_argument("--demo", action="store_true", help="Synthetic NON-LIVE frames; no camera access")
    parser.add_argument("--duration", type=float, default=0, help="Run seconds; 0 means until Ctrl+C")
    parser.add_argument("--hsv", type=int, nargs=6, metavar=("HMIN", "SMIN", "VMIN", "HMAX", "SMAX", "VMAX"),
                        help="Temporary color limits; disables pickup calibration for this run")
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--calibrate-pickup", action="store_true",
                        help="With --show: press p at the real pickup position to save its image geometry")
    parser.add_argument("--max-frames", type=int, help="Optional diagnostic frame limit")
    args = parser.parse_args(argv)
    if args.calibrate_pickup and (not args.show or args.image or args.offline or args.demo or args.hsv):
        parser.error("--calibrate-pickup requires --show and a live camera")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not 0 <= args.duration < float("inf"):
        parser.error("--duration must be finite and nonnegative")
    if not 1 <= args.web_port <= 65535:
        parser.error("--web-port must be between 1 and 65535")
    if args.web and args.image:
        parser.error("Use --demo --web for a persistent offline preview; --image exits after one frame")
    return args


def save_preview(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    if not cv2.imwrite(str(temporary), frame):
        raise OSError(f"Could not write preview: {path}")
    temporary.chmod(0o644)
    temporary.replace(path)


@contextmanager
def output_lock(path):
    """Prevent two copies from publishing competing observations to one file."""
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another detector is writing {path}; stop that process first") from exc
        yield


def demo_frame(profile, sequence):
    if profile["method"] != "color":
        raise ValueError("--demo uses a color profile; try --target lab_color")
    lower, upper = profile["hsv_ranges"][0]
    hue = (lower[0] + ((upper[0] - lower[0]) % 180) // 2) % 180
    color = cv2.cvtColor(np.uint8([[[hue, (lower[1] + upper[1]) // 2,
                                    (lower[2] + upper[2]) // 2]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame = np.zeros((240, 320, 3), np.uint8)
    x = 120 + int(12 * np.sin(sequence / 15))
    cv2.rectangle(frame, (x, 80), (x + 79, 159), color.tolist(), -1)
    cv2.putText(frame, "OFFLINE DEMO", (8, 228), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    return frame


def calibrate_pickup(config, target_name, target, config_path, image_size):
    """Record image appearance only; the operator establishes the physical pose."""
    if target["clipped"]:
        raise ValueError("Keep the whole target visible before pickup calibration")
    profile = config["profiles"][target_name]
    profile["pickup"] = {
        "image_aspect_ratio": image_size[0] / image_size[1],
        "center_x": target["center_norm"][0],
        "center_y": target["center_norm"][1],
        "width_fraction": target["width_fraction"],
        "x_tolerance": 0.03,
        "y_tolerance": 0.04,
        "width_relative_tolerance": 0.1,
    }
    validate_config(config)
    atomic_json(config_path, config)


def run(args):
    # Preserve programmatic compatibility with the original run() arguments.
    for name, value in dict(web=False, web_host="0.0.0.0", web_port=8081,
                            demo=False, duration=0, hsv=None, mask_preview=None).items():
        if not hasattr(args, name):
            setattr(args, name, value)
    if args.show and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        raise RuntimeError("--show needs a graphical display. Over VS Code SSH use --web instead.")
    config = load_config(args.config)
    if args.hsv:
        profile = config["profiles"][args.target]
        if profile["method"] != "color":
            raise ValueError("--hsv requires a color profile")
        profile["hsv_ranges"] = [[args.hsv[:3], args.hsv[3:]]]
        profile["pickup"] = None
        validate_config(config)
    calibration, calibration_note = load_calibration(config, args.config, args.source)
    tracker = Tracker(config, args.target, calibration)
    session = str(uuid.uuid4())
    current_boot = boot_id()
    source = camera_source(args.source)
    is_file = isinstance(source, str) and Path(source).is_file()
    live = not (args.image or args.offline or is_file or args.demo)
    if args.calibrate_pickup and not live:
        raise ValueError("Pickup calibration requires a live camera, not video playback")
    sequence = 0
    dimensions = None
    capture = None
    viewer = None
    end_status = "stopped"
    error_text = None
    last_frame = None

    def publish(state, stamp=None, unix=None):
        state.update(schema_version=1, session_id=session, boot_id=current_boot,
                     frame_id=sequence, image_size=dimensions, live_source=live,
                     captured_monotonic=time.monotonic() if stamp is None else stamp,
                     captured_unix=time.time() if unix is None else unix,
                     published_unix=time.time())
        state.update(hsv_ranges=tracker.detector.profile.get("hsv_ranges"),
                     source_label="synthetic demo" if args.demo else str(source),
                     program_version=VERSION, error=error_text,
                     camera_calibrated=calibration is not None,
                     camera_calibration_note=calibration_note)
        # Node-RED can run as another service user. These observations contain
        # no credentials; publish as owner-writable and readable by other users.
        atomic_json(args.output, state, mode=0o644)
        if viewer is not None:
            viewer.update(state)
        return state

    def render(frame, state, mask=None):
        overlay = annotate(frame, state)
        if args.preview:
            save_preview(args.preview, overlay)
        if args.mask_preview:
            save_preview(args.mask_preview, mask if mask is not None else np.zeros(frame.shape[:2], np.uint8))
        if viewer is not None:
            viewer.update(state, frame=frame, overlay=overlay, mask=mask)
        return overlay

    # Invalidate any previous run before attempting to open the camera.
    publish(tracker.empty("starting"))
    try:
        print(f"OpenCV: {cv2.__version__}; ArUco: {hasattr(cv2, 'aruco')}", flush=True)
        print(f"Config: {Path(args.config).resolve()}\nTarget: {args.target}\nStatus: {args.output}", flush=True)
        if tracker.detector.profile["method"] == "aruco":
            print(f"Range calibration: {calibration_note}\nMarker black-square side: {tracker.detector.profile.get('marker_length_m')} m", flush=True)
        if args.web:
            from vision_web import PreviewServer
            viewer = PreviewServer(args.web_host, args.web_port)
            viewer.update(publish(tracker.empty("starting")))
            print(f"Browser preview listening on {args.web_host}:{viewer.port}; open http://PI_ADDRESS:{viewer.port}", flush=True)
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                raise OSError(f"Could not read image: {args.image}")
            source_size = (frame.shape[1], frame.shape[0])
            frame = resize_frame(frame, config["processing_width"])
            dimensions = [frame.shape[1], frame.shape[0]]
            sequence += 1
            state, mask = tracker.update(frame, time.monotonic(), source_size)
            state = publish(state)
            render(frame, state, mask)
            print(json.dumps(state, indent=2), flush=True)
            # Preserve this non-live diagnostic snapshot; consumer rejects it.
            return 0
        if args.demo:
            print("OFFLINE DEMO: synthetic object; this does not test your physical camera.", flush=True)
        else:
            print(f"Opening camera/source {source!r} ...", flush=True)
            capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                end_status = "camera_error"
                raise OSError(f"Could not open {source!r}. Check camera index and stop the process owning the camera.")
            if isinstance(source, int):
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Backend may ignore this request.
        print(f"Tracking {args.target!r}; Ctrl-C or q to stop. Leave this terminal running.", flush=True)
        previous_status = None
        previous_ids = None
        next_log = 0.0
        started = time.monotonic()
        while args.max_frames is None or sequence < args.max_frames:
            if args.duration and time.monotonic() - started >= args.duration:
                break
            # Stamp BEFORE read: a slow read must not make an old frame look fresh.
            stamp, unix = time.monotonic(), time.time()
            if args.demo:
                ok, frame = True, demo_frame(tracker.detector.profile, sequence)
            else:
                ok, frame = capture.read()
            sequence += 1
            if not ok or frame is None:
                end_status = "camera_error" if live else "stopped"
                error_text = "Camera read failed" if live else None
                print(error_text or "End of replay", file=sys.stderr, flush=True)
                return 1 if live else 0
            source_size = (frame.shape[1], frame.shape[0])
            frame = resize_frame(frame, config["processing_width"])
            last_frame = frame
            dimensions = [frame.shape[1], frame.shape[0]]
            if time.monotonic() - stamp > config["max_frame_age_s"]:
                state, mask = tracker.empty("frame_timeout"), None
            else:
                state, mask = tracker.update(frame, stamp, source_size)
                if time.monotonic() - stamp > config["max_frame_age_s"]:
                    state = tracker.empty("frame_timeout")
            state = publish(state, stamp, unix)
            observed_ids = state.get("observed_marker_ids", [])
            if (state["status"] != previous_status or observed_ids != previous_ids
                    or time.monotonic() >= next_log):
                distance = (state.get("target") or {}).get("distance")
                range_text = ""
                if distance:
                    range_text = (f"; range={distance['range_m']:.3f} m; depth={distance['depth_m']:.3f} m"
                                  if distance["valid"] and state["stable"]
                                  else "; range unavailable: " + (distance["reason"] if not distance["valid"] else "acquiring"))
                marker_text = f'; seen_ids={observed_ids}' if tracker.detector.profile["method"] == "aruco" else ""
                print(f'Frame {sequence}: {state["status"]}; matches={state["target_candidate_count"]}; stable={state["stable"]}; live={live}{marker_text}{range_text}', flush=True)
                previous_status = state["status"]
                previous_ids = observed_ids
                next_log = time.monotonic() + 2
            if args.show or args.preview or args.mask_preview or viewer:
                overlay = render(frame, state, mask)
                if args.show:
                    cv2.imshow("Delivery target (q: quit)", overlay)
                    if mask is not None:
                        cv2.imshow("Selected color mask", mask)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("p") and args.calibrate_pickup:
                        if state["stable"] and state["target"] and not state["target"]["clipped"]:
                            calibrate_pickup(config, args.target, state["target"], args.config, dimensions)
                            tracker = Tracker(config, args.target, calibration)
                            publish(tracker.empty("starting"))
                            print("Saved pickup image geometry. Validate tolerances on the actual robot.", flush=True)
                        else:
                            print("Calibration needs one stable, fully visible target.", flush=True)
            delay = 1 / config["max_fps"] - (time.monotonic() - stamp)
            if delay > 0:
                time.sleep(delay)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        error_text = str(exc)
        if end_status != "camera_error":
            end_status = "detector_error"
        raise
    finally:
        # On a hard process kill there is no finally; the consumer watchdog expires.
        try:
            if not args.image or end_status != "stopped":
                state = publish(tracker.empty(end_status))
                shape = last_frame.shape if last_frame is not None else (240, 320, 3)
                render(np.zeros(shape, np.uint8), state)
        finally:
            try:
                if capture is not None:
                    capture.release()
            finally:
                if viewer is not None:
                    viewer.close()
                if args.show:
                    cv2.destroyAllWindows()
        print(f"Vision finished: {end_status}", flush=True)


def _terminate(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    try:
        args = parse_args()
        with output_lock(args.output):
            sys.exit(run(args))
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        print(f"Vision error: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
