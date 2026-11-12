#!/usr/bin/env python3
"""Run: python3 delivery_vision.py --target lab_color --source 0 --show"""
import argparse
import json
import signal
import sys
import time
import uuid
from pathlib import Path

import cv2

from vision_core import Tracker, annotate, load_config, resize_frame, validate_config
from vision_io import atomic_json, boot_id


def camera_source(value):
    return int(value) if str(value).isdigit() else str(value)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--target", default="lab_color", help="Profile name in config.json")
    parser.add_argument("--source", default="0", help="USB index, raw MJPEG URL, or video path")
    parser.add_argument("--image", help="Analyze one image; output cannot be consumed as live control data")
    parser.add_argument("--offline", action="store_true", help="Required for replay video; blocks live-control use")
    parser.add_argument("--output", default="/tmp/delivery_vision.json")
    parser.add_argument("--show", action="store_true", help="OpenCV windows; requires a graphical desktop")
    parser.add_argument("--preview", help="Optional path to the latest annotated JPEG (atomic updates)")
    parser.add_argument("--calibrate-pickup", action="store_true",
                        help="With --show: press p at the real pickup position to save its image geometry")
    parser.add_argument("--max-frames", type=int, help="Optional diagnostic frame limit")
    args = parser.parse_args()
    if args.calibrate_pickup and (not args.show or args.image or args.offline):
        parser.error("--calibrate-pickup requires --show and a live camera")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    return args


def save_preview(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    if not cv2.imwrite(str(temporary), frame):
        raise OSError(f"Could not write preview: {path}")
    temporary.replace(path)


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
    config = load_config(args.config)
    tracker = Tracker(config, args.target)
    session = str(uuid.uuid4())
    current_boot = boot_id()
    source = camera_source(args.source)
    is_file = isinstance(source, str) and Path(source).is_file()
    live = not (args.image or args.offline or is_file)
    if args.calibrate_pickup and not live:
        raise ValueError("Pickup calibration requires a live camera, not video playback")
    sequence = 0
    dimensions = None
    capture = None
    end_status = "stopped"

    def publish(state, stamp=None, unix=None):
        state.update(schema_version=1, session_id=session, boot_id=current_boot,
                     frame_id=sequence, image_size=dimensions, live_source=live,
                     captured_monotonic=time.monotonic() if stamp is None else stamp,
                     captured_unix=time.time() if unix is None else unix,
                     published_unix=time.time())
        atomic_json(args.output, state)
        return state

    # Invalidate any previous run before attempting to open the camera.
    publish(tracker.empty("starting"))
    try:
        if args.image:
            frame = cv2.imread(args.image)
            if frame is None:
                raise OSError(f"Could not read image: {args.image}")
            frame = resize_frame(frame, config["processing_width"])
            dimensions = [frame.shape[1], frame.shape[0]]
            sequence += 1
            state, _ = tracker.update(frame, time.monotonic())
            state = publish(state)
            if args.preview:
                save_preview(args.preview, annotate(frame, state))
            print(json.dumps(state, indent=2))
            # Preserve this non-live diagnostic snapshot; consumer rejects it.
            return 0
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            end_status = "camera_error"
            raise OSError(f"Could not open camera/source {source!r}")
        if isinstance(source, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Backend may ignore this request.
        print(f"Tracking {args.target!r}; status: {args.output}; Ctrl-C or q to stop")
        previous_status = None
        while args.max_frames is None or sequence < args.max_frames:
            # Stamp BEFORE read: a slow read must not make an old frame look fresh.
            stamp, unix = time.monotonic(), time.time()
            ok, frame = capture.read()
            sequence += 1
            if not ok or frame is None:
                end_status = "camera_error" if live else "stopped"
                print("Camera read failed" if live else "End of replay", file=sys.stderr)
                return 1 if live else 0
            frame = resize_frame(frame, config["processing_width"])
            dimensions = [frame.shape[1], frame.shape[0]]
            if time.monotonic() - stamp > config["max_frame_age_s"]:
                state, mask = tracker.empty("frame_timeout"), None
            else:
                state, mask = tracker.update(frame, stamp)
                if time.monotonic() - stamp > config["max_frame_age_s"]:
                    state = tracker.empty("frame_timeout")
            state = publish(state, stamp, unix)
            if state["status"] != previous_status:
                print(f'Status: {state["status"]}; matches: {state["target_candidate_count"]}')
                previous_status = state["status"]
            if args.show or args.preview:
                overlay = annotate(frame, state)
                if args.preview:
                    save_preview(args.preview, overlay)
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
                            tracker = Tracker(config, args.target)
                            publish(tracker.empty("starting"))
                            print("Saved pickup image geometry. Validate tolerances on the actual robot.")
                        else:
                            print("Calibration needs one stable, fully visible target.")
            delay = 1 / config["max_fps"] - (time.monotonic() - stamp)
            if delay > 0:
                time.sleep(delay)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception:
        if end_status != "camera_error":
            end_status = "detector_error"
        raise
    finally:
        # On a hard process kill there is no finally; the consumer watchdog expires.
        if not args.image or end_status != "stopped":
            publish(tracker.empty(end_status))
        if capture is not None:
            capture.release()
        if args.show:
            cv2.destroyAllWindows()


def _terminate(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _terminate)
    try:
        sys.exit(run(parse_args()))
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        print(f"Vision error: {error}", file=sys.stderr)
        sys.exit(1)
