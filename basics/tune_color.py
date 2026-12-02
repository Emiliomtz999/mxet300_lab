#!/usr/bin/env python3
"""Tune a color profile: s saves, q exits. Requires OpenCV GUI support."""
import argparse
from copy import deepcopy
from pathlib import Path

import cv2

from delivery_vision import camera_source
from vision_core import Detector, annotate, load_config, resize_frame
from vision_io import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--target", default="lab_color")
    parser.add_argument("--source", default="0")
    parser.add_argument("--image", help="Optional target photo; tune on a laptop without the robot")
    args = parser.parse_args()
    config = load_config(args.config)
    original = config["profiles"][args.target]
    if original["method"] != "color":
        raise ValueError("Choose a color profile, not an ArUco profile")
    bounds = original["hsv_ranges"][0]
    capture = None
    still = cv2.imread(args.image) if args.image else None
    if args.image and still is None:
        raise OSError(f"Could not read {args.image}")
    try:
        if still is None:
            capture = cv2.VideoCapture(camera_source(args.source))
            if not capture.isOpened():
                raise OSError("Camera could not open; stop the other camera process first")
        cv2.namedWindow("HSV controls")
        sliders = [("H min", bounds[0][0], 179), ("S min", bounds[0][1], 255),
                   ("V min", bounds[0][2], 255), ("H max", bounds[1][0], 179),
                   ("S max", bounds[1][1], 255), ("V max", bounds[1][2], 255)]
        for label, value, limit in sliders:
            cv2.createTrackbar(label, "HSV controls", value, limit, lambda position: None)
        print("s: save HSV (clears old pickup calibration); q: quit. H min > H max wraps red.")
        print("Saving replaces this profile's HSV ranges with the one displayed range.")
        while True:
            if still is None:
                ok, frame = capture.read()
                if not ok:
                    raise OSError("Camera read failed")
            else:
                frame = still.copy()
            frame = resize_frame(frame, config["processing_width"])
            values = [cv2.getTrackbarPos(label, "HSV controls") for label, _, _ in sliders]
            lower, upper = values[:3], values[3:]
            valid = lower[1] <= upper[1] and lower[2] <= upper[2]
            if valid:
                candidate_config = deepcopy(config)
                candidate_config["profiles"][args.target]["hsv_ranges"] = [[lower, upper]]
                detector = Detector(candidate_config, args.target)
                candidates, mask = detector.detect(frame)
                state = {"target_name": args.target, "status": f"{len(candidates)} matches",
                         "ambiguous": len(candidates) > 1, "candidates": candidates}
                cv2.imshow("Target preview", annotate(frame, state))
                cv2.imshow("Mask: target should be white", mask)
            else:
                cv2.imshow("Target preview", frame)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                if not valid:
                    print("S and V minimums must not exceed their maximums")
                    continue
                candidate_config["profiles"][args.target]["pickup"] = None
                atomic_json(args.config, candidate_config)
                config = candidate_config
                print(f"Saved {args.target}: {lower} to {upper}. Recalibrate pickup geometry.")
    finally:
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, cv2.error) as error:
        raise SystemExit(str(error))
