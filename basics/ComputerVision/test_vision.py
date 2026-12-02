"""Synthetic image and integration checks; these do NOT replace robot testing."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from delivery_vision import calibrate_pickup, run
from make_marker import marker_image
from vision_core import Detector, Tracker, hsv_mask, load_config, resize_frame, validate_config
from vision_io import atomic_json, boot_id, read_target


ROOT = Path(__file__).resolve().parents[1]


def scene(rectangles=()):
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for x, y, w, h, hue in rectangles:
        bgr = cv2.cvtColor(np.uint8([[[hue, 180, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), bgr.tolist(), -1)
    return image


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "config.json")
        self.frame = scene([(120, 80, 80, 80, 35)])

    def track(self, tracker, frame=None, start=1.0, count=5):
        frame = self.frame if frame is None else frame
        for index in range(count):
            state, _ = tracker.update(frame, start + index * 0.05)
        return state

    def calibrated_config(self):
        config = deepcopy(self.config)
        target = Detector(config, "lab_color").detect(self.frame)[0][0]
        config["profiles"]["lab_color"]["pickup"] = {
            "image_aspect_ratio": 320 / 240,
            "center_x": target["center_norm"][0], "center_y": target["center_norm"][1],
            "width_fraction": target["width_fraction"], "x_tolerance": 0.03,
            "y_tolerance": 0.04, "width_relative_tolerance": 0.1}
        return config

    def test_color_and_centroid(self):
        candidates, _ = Detector(self.config, "lab_color").detect(self.frame)
        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0]["center_px"][0], 159.5)
        self.assertAlmostEqual(candidates[0]["width_fraction"], 0.25)
        self.assertIsNone(candidates[0]["bearing_rad"])

    def test_wrong_color_is_rejected(self):
        targets, _ = Detector(self.config, "lab_color").detect(scene([(80, 80, 70, 70, 120)]))
        self.assertEqual(targets, [])

    def test_many_tiny_blobs_do_not_discard_target(self):
        frame = scene([(120, 80, 80, 80, 35)] + [(x, 10, 3, 3, 35) for x in range(10, 300, 15)])
        self.assertEqual(len(Detector(self.config, "lab_color").detect(frame)[0]), 1)

    def test_red_wrap_selects_both_sides_but_not_blue(self):
        hsv = np.uint8([[[0, 180, 220], [178, 180, 220], [120, 180, 220]]])
        ranges = self.config["profiles"]["red_demo"]["hsv_ranges"]
        self.assertEqual(hsv_mask(hsv, ranges).tolist(), [[255, 255, 0]])

    def test_multiple_matching_objects_are_ambiguous(self):
        tracker = Tracker(self.calibrated_config(), "lab_color")
        self.track(tracker)
        state, _ = tracker.update(scene([(20, 70, 50, 60, 35), (180, 70, 70, 70, 35)]), 1.25)
        self.assertTrue(state["ambiguous"])
        self.assertIsNone(state["target"])
        self.assertFalse(state["aligned_for_pickup"])

    def test_no_calibration_never_allows_pickup_alignment(self):
        state = self.track(Tracker(self.config, "lab_color"))
        self.assertTrue(state["stable"])
        self.assertFalse(state["aligned_for_pickup"])

    def test_alignment_needs_consecutive_frames_and_calibration(self):
        tracker = Tracker(self.calibrated_config(), "lab_color")
        state = self.track(tracker, count=4)
        self.assertFalse(state["aligned_for_pickup"])
        state, _ = tracker.update(self.frame, 1.2)
        self.assertTrue(state["aligned_for_pickup"])

    def test_loss_clears_alignment_and_requires_reacquisition(self):
        tracker = Tracker(self.calibrated_config(), "lab_color")
        self.assertTrue(self.track(tracker)["aligned_for_pickup"])
        state, _ = tracker.update(scene(), 1.25)
        self.assertEqual(state["status"], "target_lost")
        self.assertFalse(state["aligned_for_pickup"])
        state, _ = tracker.update(self.frame, 1.3)
        self.assertFalse(state["stable"])

    def test_jump_or_time_gap_restarts_validation(self):
        tracker = Tracker(self.config, "lab_color")
        self.track(tracker)
        state, _ = tracker.update(scene([(20, 80, 80, 80, 35)]), 1.25)
        self.assertFalse(state["stable"])
        self.track(tracker, start=2)
        state, _ = tracker.update(self.frame, 4.0)
        self.assertFalse(state["stable"])

    def test_leaving_alignment_resets_alignment_streak(self):
        tracker = Tracker(self.calibrated_config(), "lab_color")
        self.track(tracker)
        state, _ = tracker.update(scene([(140, 80, 80, 80, 35)]), 1.25)
        self.assertTrue(state["stable"])
        self.assertFalse(state["aligned_for_pickup"])
        self.assertEqual(state["alignment_frames"], 0)

    def test_border_target_cannot_align(self):
        config = self.calibrated_config()
        frame = scene([(0, 80, 80, 80, 35)])
        config["profiles"]["lab_color"]["pickup"]["center_x"] = 39.5 / 320
        state = self.track(Tracker(config, "lab_color"), frame)
        self.assertTrue(state["target"]["clipped"])
        self.assertFalse(state["aligned_for_pickup"])

    def test_aspect_ratio_filter(self):
        frame = scene([(80, 80, 150, 20, 35)])
        self.assertEqual(Detector(self.config, "lab_color").detect(frame)[0], [])

    def test_resize_preserves_aspect_ratio(self):
        self.assertEqual(resize_frame(np.zeros((480, 640, 3), np.uint8), 320).shape, (240, 320, 3))

    def test_invalid_hsv_config_is_rejected(self):
        self.config["profiles"]["lab_color"]["hsv_ranges"][0][0][0] = 255
        with self.assertRaises(ValueError):
            validate_config(self.config)

    @unittest.skipUnless(hasattr(cv2, "aruco"), "ArUco is not installed")
    def test_marker_id_selects_correct_object(self):
        frame = np.full((300, 520, 3), 255, np.uint8)
        for marker_id, offset in ((7, 20), (8, 280)):
            marker = cv2.cvtColor(marker_image("DICT_4X4_50", marker_id, 150), cv2.COLOR_GRAY2BGR)
            h, w = marker.shape[:2]
            frame[50:50 + h, offset:offset + w] = marker
        candidates, _ = Detector(self.config, "package_7").detect(frame)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["marker_id"], 7)
        self.assertLess(candidates[0]["center_px"][0], 250)

    @unittest.skipUnless(hasattr(cv2, "aruco"), "ArUco is not installed")
    def test_duplicate_marker_id_is_ambiguous(self):
        frame = np.full((300, 520, 3), 255, np.uint8)
        marker = cv2.cvtColor(marker_image("DICT_4X4_50", 7, 150), cv2.COLOR_GRAY2BGR)
        h, w = marker.shape[:2]
        frame[50:50 + h, 20:20 + w] = marker
        frame[50:50 + h, 280:280 + w] = marker
        state, _ = Tracker(self.config, "package_7").update(frame, 1.0)
        self.assertTrue(state["ambiguous"])

    def test_pickup_calibration_saves_actual_observed_geometry(self):
        target = Detector(self.config, "lab_color").detect(self.frame)[0][0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            calibrate_pickup(self.config, "lab_color", target, path, [320, 240])
            saved = load_config(path)
            self.assertAlmostEqual(saved["profiles"]["lab_color"]["pickup"]["width_fraction"], 0.25)

    def test_changed_frame_aspect_disables_pickup_alignment(self):
        config = self.calibrated_config()
        config["profiles"]["lab_color"]["pickup"]["image_aspect_ratio"] = 16 / 9
        state = self.track(Tracker(config, "lab_color"))
        self.assertFalse(state["aligned_for_pickup"])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "status.json"
        config = load_config(ROOT / "config.json")
        tracker = Tracker(config, "lab_color")
        for i in range(5):
            self.state, _ = tracker.update(scene([(120, 80, 80, 80, 35)]), 1 + i * 0.05)
        self.state.update(schema_version=1, captured_monotonic=10.0, boot_id=boot_id(), live_source=True)

    def read(self, state=None, now=10.1, target="lab_color"):
        atomic_json(self.path, self.state if state is None else state)
        return read_target(self.path, target, now_monotonic=now)

    def test_fresh_target_is_usable(self):
        self.assertIsNotNone(self.read()[0])

    def test_stale_or_future_target_is_unusable(self):
        self.assertIsNone(self.read(now=10.6)[0])
        self.assertIsNone(self.read(now=9.9)[0])

    def test_wrong_target_is_unusable(self):
        self.assertIsNone(self.read(target="package_7")[0])

    def test_offline_frame_is_unusable(self):
        self.state["live_source"] = False
        self.assertIsNone(self.read()[0])

    def test_different_boot_is_unusable(self):
        self.state["boot_id"] = "previous-boot"
        with patch("vision_io.boot_id", return_value="this-boot"):
            self.assertIsNone(self.read()[0])

    def test_invalid_file_or_nonfinite_geometry_is_unusable(self):
        self.path.write_text("{bad json", encoding="utf-8")
        self.assertIsNone(read_target(self.path, "lab_color")[0])
        self.state["target"]["horizontal_error"] = float("nan")
        self.path.write_text(json.dumps(self.state), encoding="utf-8")
        self.assertIsNone(read_target(self.path, "lab_color", now_monotonic=10.1)[0])

    def test_camera_failure_overwrites_old_good_status(self):
        from types import SimpleNamespace
        args = SimpleNamespace(config=str(ROOT / "config.json"), target="lab_color", source="0",
                               image=None, offline=False, output=str(self.path), show=False,
                               preview=None, calibrate_pickup=False, max_frames=3)
        self.read()
        with patch("delivery_vision.cv2.VideoCapture") as mocked:
            mocked.return_value.isOpened.return_value = True
            mocked.return_value.read.return_value = (False, None)
            self.assertEqual(run(args), 1)
            mocked.return_value.release.assert_called_once()
        self.assertEqual(json.loads(self.path.read_text())["status"], "camera_error")
        self.assertIsNone(read_target(self.path, "lab_color")[0])


if __name__ == "__main__":
    unittest.main()
