#!/usr/bin/env python3
"""Read-only integration example. This script never moves the robot or claws."""
import argparse
import time

from vision_io import read_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="lab_color")
    parser.add_argument("--path", default="/tmp/delivery_vision.json")
    parser.add_argument("--max-age", type=float, default=0.5)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        state, reason = read_target(args.path, args.target, args.max_age)
        if state is None:
            print(f"HOLD: {reason}")
        elif state["aligned_for_pickup"]:
            print("IMAGE ALIGNED: mission controller must stop, validate pickup conditions, then grip")
        else:
            target = state["target"]
            print(f'TRACK: x error={target["horizontal_error"]:+.3f}, '
                  f'width fraction={target["width_fraction"]:.3f}, '
                  f'pickup calibrated={state["pickup_calibrated"]}')
        if args.once:
            break
        time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
