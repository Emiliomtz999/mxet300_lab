#!/usr/bin/env python3
"""Generate an exact ArUco marker PNG with a white margin."""
import argparse
from pathlib import Path

import cv2

from vision_core import aruco_dictionary


def marker_image(dictionary_name, marker_id, pixels=360):
    dictionary = aruco_dictionary(dictionary_name)
    if not 0 <= marker_id < len(dictionary.bytesList):
        raise ValueError("Marker ID is outside this dictionary")
    if pixels < 60:
        raise ValueError("Use at least 60 pixels")
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)
    else:
        marker = cv2.aruco.drawMarker(dictionary, marker_id, pixels)
    margin = max(20, pixels // 6)
    return cv2.copyMakeBorder(marker, margin, margin, margin, margin,
                              cv2.BORDER_CONSTANT, value=255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, default=7)
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    parser.add_argument("--pixels", type=int, default=360)
    parser.add_argument("--output", default="marker_7.png")
    args = parser.parse_args()
    frame = marker_image(args.dictionary, args.id, args.pixels)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), frame):
        raise OSError(f"Could not write {output}")
    print(f"Saved {output}: {args.dictionary}, ID {args.id}. Print square; preserve white margin.")


if __name__ == "__main__":
    main()
