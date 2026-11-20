# MXET 300 Delivery Robot — Camera Component

**Version 2.0-camera-preview:** start with [QUICK_START.md](QUICK_START.md).
It covers your VS Code SSH setup, the normal `.venv` prompt, startup diagnostics,
the browser preview, and the new Node-RED dashboard flow. Use `--web` over SSH.

This package extends the HSV approach in your uploaded `L3_color_tracking.py`
and `L3_image_filter.py`. It detects a requested target, checks whether its
location is consistent across frames, and publishes an observation for the
team's mission controller. It also supports a printed ArUco ID when objects
look similar.

**Implemented:** color detection, marker ID selection, noise filtering,
duplicate-target detection, image-based pickup alignment, a color tuner,
annotated preview, and a JSON interface with a freshness check.

**Still requires your robot:** target-specific tuning, camera mounting and
pickup calibration, motor/claw integration, and physical pickup validation.
No target photo, camera specification, gripper dimensions, or claw control
code was included in the supplied project files.

## 1. Files

| File | Purpose |
|---|---|
| `delivery_vision.py` | Runs the camera, writes observations, displays preview, and records pickup image geometry. |
| `camera_check.py` | Checks this interpreter, installed files, config, script startup, and optionally the camera. |
| `vision_web.py`, `viewer.html` | Browser image, mask, status, and click-to-sample HSV; enabled by `--web`. |
| `node_red/MXET300_Camera_Monitor_Flow.json` | Importable flow with classic `/ui` dashboard widgets. |
| `vision_core.py` | Color/marker detection and consecutive-frame validation. |
| `config.json` | Target profiles, filtering limits, and pickup calibration. |
| `tune_color.py` | Sliders to tune HSV limits using a camera or saved photo. |
| `make_marker.py` | Generates a printable ArUco marker with its white margin. |
| `vision_io.py` | Atomic JSON writes and same-Pi freshness checks. |
| `mission_reader.py` | Read-only example showing how the mission code receives detections. |
| `tests/test_vision.py` | Synthetic image and interface tests. |
| `examples/` | Generated test images, annotated outputs, and marker 7; these are not robot measurements. |

Your original two Python files are not modified. The new detector does not
import the wheel or claw libraries. The team's mission controller should be
the only program issuing drive commands so that navigation, LiDAR avoidance,
pickup, and emergency stopping can be coordinated.

## 2. Setup on the Pi

Extract the ZIP and place the entire `delivery_camera` folder in your project.
Run the following commands **inside that folder**. Start by checking the
Python environment that already worked in Lab 8:

```bash
python3 -c "import cv2, numpy; print('OpenCV:', cv2.__version__); print('ArUco available:', hasattr(cv2, 'aruco'))"
```

If that succeeds, try the detector before changing any packages. Color mode
does not require the ArUco module. The code supports both the current
`ArucoDetector` API and the older `detectMarkers` API.

If dependencies are missing, use an isolated environment rather than replacing
the environment used by your other labs. For a computer/Pi with a desktop:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For SSH-only use, install `requirements-headless.txt` instead. Headless OpenCV
cannot open the tuner or `--show` windows. Do not install both OpenCV packages
in the same environment. Raspberry Pi OS/CPU compatibility varies; if pip has
no compatible binary wheel, use the lab's existing OpenCV installation or
send the installation error and your Pi OS/architecture before changing it.

## 3. Start with color detection

Stop the original tracking program and any streamer that owns the USB camera.
Camera index `0` is the starting assumption; change `--source` if yours differs.
Run only one process that opens the USB camera at a time.

```bash
python3 -u delivery_vision.py --source 0 --target lab_color --web
```

Keep the terminal running and open `http://PI_ADDRESS:8081` in your laptop's
browser to see the annotated camera image and threshold mask. Ctrl-C stops
the program. `--show` is an alternative for a local graphical desktop, not
an ordinary VS Code SSH session. For snapshot output without a web server:

```bash
python3 delivery_vision.py --source 0 --target lab_color --preview /tmp/delivery_preview.jpg
```

The status is written to `/tmp/delivery_vision.json`. Annotated and mask JPEGs
are written to `/tmp/delivery_preview.jpg` and `/tmp/delivery_mask.jpg` by
default. A JPEG path alone is not a web page; `--web` starts the browser viewer.
To read the status from another terminal on the same Pi:

```bash
python3 mission_reader.py --target lab_color
```

The default `lab_color` HSV limits are copied from your lab tracker:
`[15,100,80]` through `[80,210,255]`. They are a starting point, **not a
calibration for the final-project object**. The range spans several hues and
excludes some highly saturated pixels. `red_demo` and `blue_demo` are also
uncalibrated examples. Select one with `--target red_demo` or duplicate a
profile in `config.json` and give it your own target name. One requested
profile is processed per run; this is not a general object classifier.

## 4. Tune the real object

Over SSH, click the real object in the `--web` viewer to read its HSV values.
Use the temporary `--hsv HMIN SMIN VMIN HMAX SMAX VMAX` override or edit the
profile as described in QUICK_START.md. The following slider method requires
a graphical desktop; it is not required for the browser viewer.

1. Stop the detector and place the real object in the camera view under the
   lighting you will use for the demonstration.
2. Open the tuner:

   ```bash
   python3 tune_color.py --source 0 --target lab_color
   ```

3. Adjust H/S/V until the object is mostly white in the mask and the background
   is mostly black. Repeat with the actual distractor objects in view.
4. Press `s` to save; press `q` to exit. Saving clears any old pickup calibration
   because a changed mask can change the detected size and center.
5. Restart `delivery_vision.py` and check near/far positions and different
   orientations. Adjust `min_area_fraction`, `aspect_ratio`, or `min_solidity`
   in the profile if the desired target is rejected. Area and shape limits
   must be chosen from actual images, not assumed object names.

For standard 8-bit OpenCV HSV, H is 0–179 and S/V are 0–255. A range with
H minimum greater than H maximum wraps around red, such as 170 through 10.
The tuner saves one range; hand-edited profiles can contain multiple ranges.
For offline tuning on a laptop with a GUI:

```bash
python3 tune_color.py --image target_photo.jpg --target lab_color
```

HSV reduces dependence on raw RGB intensity, but shadows, glare, white balance,
and illumination still affect detection. Two separate objects matching the
same profile produce `ambiguous` and no selected target. Touching matching
objects can merge into one contour; use distinct marker IDs if color cannot
provide adequate discrimination.

## 5. Select a specific package using a marker

An ArUco marker is a black-and-white square pattern with a decoded ID. If
labels are permitted, attach a unique marker to the visible face of each
package. This is useful when packages share the same color/shape.

```bash
python3 make_marker.py --id 7 --output marker_7.png
python3 delivery_vision.py --source 0 --target package_7 --web
```

The included `examples/marker_7.png` is already generated with dictionary
`DICT_4X4_50`. Print it square, preserve the white margin, and place it where
the camera can see it throughout approach. A marker's ID only has meaning
within its dictionary; use the same dictionary in the generator and profile.
Test the printed size at your farthest required distance before deciding on
the final label size. Do not mirror the image or use the same ID on two
different packages. If two matching IDs appear, the detector reports ambiguity.

In marker mode, the reported bounding box and center describe the **marker**,
not the whole package. Position it consistently relative to the grasp point.
The program recognizes that ID; it does not infer that the object is a cup,
book, or medicine box. Semantic recognition would require a separate model
and representative images, and is not included here.

## 6. Calibrate image alignment for the claws

Pickup calibration starts as `null`, so `aligned_for_pickup` remains false
until you calibrate. It is an image alignment condition, not a grip sensor.

1. Fix the camera and claws in their final positions. Keep the drive/claw
   controller stopped while doing this manual calibration.
2. Place the object at the actual position where the claws can grasp it.
   Keep the detected colored region or marker completely visible.
3. Run the detector with calibration enabled:

   ```bash
   python3 delivery_vision.py --source 0 --target lab_color --show --calibrate-pickup
   ```

   Use `--target package_7` instead for marker-based pickup.
4. After the target is stable, press `p`. This writes the observed center,
   apparent width, and image aspect ratio into that profile's `pickup` field.
5. Move the object slightly left/right and nearer/farther. Confirm that the
   flag turns on only in a position the claws can actually reach. Tighten the
   default tolerances if needed. Recalibrate after changing the camera mount,
   crop/zoom, object size, marker placement, or detection thresholds.

The program checks horizontal position, vertical position, width, full
visibility, and several consecutive frames. A changed image aspect ratio
disables alignment until recalibrated. A single camera's apparent size does
not uniquely determine 3D position or orientation. Slanted objects, partial
occlusion, or different object sizes can invalidate this simple approach.
The main controller must still stop and verify the mechanical pickup state.

## 7. Interface for your teammates

`vision_io.read_target()` is the recommended reader on the same Pi:

```python
from vision_io import read_target

# Run this on every iteration of the team's existing control loop.
observation, reason = read_target(
    "/tmp/delivery_vision.json", expected_target="lab_color", max_age_s=0.5
)
```

| Observation | Meaning for the mission controller |
|---|---|
| `None` | Do not continue camera-guided approach using an old observation. Hold/stop that behavior and handle loss or reacquisition. |
| `observation["target"]["horizontal_error"]` | Positive means target is to the right of the calibrated alignment point; negative means left. Units are a fraction of image width. |
| `observation["target"]["width_fraction"]` | Detected box width divided by image width; this is not a distance measurement. |
| `observation["aligned_for_pickup"]` | Image matches the calibrated pickup appearance for the required number of frames. |
| `observation["target"]["bearing_rad"]` | Approximate camera-center bearing, positive right; `null` unless horizontal FOV is supplied. |

The reader rejects missing, malformed, stale, wrong-target, offline, and
ambiguous observations. It checks the Linux boot ID and monotonic timestamp
so a previous run/reboot cannot silently reuse an old target. Call the reader
continuously; caching its last successful result defeats the watchdog. A
process that hangs or is killed will stop updating the file, causing it to
expire after the maximum age. Camera read/processing failures and normal
shutdown also write a nontracking status.

Typical mission sequence: navigate to pickup area, acquire a stable target,
align, approach slowly, stop when image alignment is met, operate the claws,
confirm pickup, then resume delivery. LiDAR obstacle detection must still be
able to stop motion throughout this sequence. Target disappearance alone is
not proof of pickup. Use your available claw/limit/position sensing, or another
validated pickup check, to confirm it. The claw wiring, servo commands, wheel
units, and motion state machine were not supplied, so no hardware calls are
guessed in this package.

If your robot uses positive counterclockwise angular velocity, a target on the
right generally calls for a negative angular correction. Verify the camera
orientation and wheel convention on your robot. The appropriate gains and
approach speed depend on the mechanism. Width typically increases on approach
only when the object orientation and visible region remain comparable.

For Node-RED, read the JSON file into an object and display `status`,
`target_candidate_count`, and the target fields. For motor decisions, use the
Python freshness check or implement an equivalent continuously evaluated
watchdog in the controller. Never trigger the claw from a dashboard value
that can remain displayed after the producer stops.

## 8. Camera and timing notes

Use a raw USB camera or raw low-latency stream. The uploaded image filter
returns three vertically stacked panels (image, threshold, mask). Do not feed
that diagnostic composite into this detector as if it were a single camera
image. If an MJPEG streamer owns the USB camera, either stop it or use its
**unfiltered** stream as `--source 'http://PI_ADDRESS:8090/?action=stream'`.

Processing preserves aspect ratio and downsizes to at most 320 pixels wide.
Capture-resolution and buffer-size requests may be ignored by a camera
backend. Timestamps are taken before capture; slow reads and processing are
rejected. A network stream may contain buffered old frames or a frozen image
that still arrives repeatedly. Software receipt timestamps cannot prove the
scene is current. Prefer direct USB, measure end-to-end latency, and have the
mission controller handle unavailable/late observations.

`max_fps=15` is a processing cap, not a measured Pi frame rate. The default
watchdog is 0.5 s and continuity gap is 0.4 s. Measure performance on the actual
Pi and choose limits consistent with approach speed and stopping distance.
No metric range is reported. The optional FOV bearing assumes a pinhole
camera with a centered principal point and no distortion correction; leave
FOV `null` unless you have a measured value and understand that approximation.

## 9. What changed from the lab tracker

- Uses measured frame geometry. Your tracker requests 240-pixel width but sets
  `target_width=400`; that target width is unreachable if the camera supplies
  the requested size. This package uses a calibrated fraction of image width.
- Filters small blobs and considers all remaining candidates. Your tracker
  only handles frames with one or two contours, so extra noise can cause it
  to discard a visible target.
- Rejects ambiguous matches rather than always choosing the largest blob.
- Uses contour moments for the color-region center, and provides a known-ID
  option for similar-looking objects.
- Separates vision from motor control and publishes an invalid state at exit.
  Your original tracker's `finally` block does not explicitly stop the wheels
  or release the camera; its camera-error path can exit without a stop command.
- Opens the configured camera directly without requiring network/IP discovery
  at module import. It also avoids dependence on the six Node-RED HSV files.

## 10. Verification and next steps

Run the included checks from this folder:

```bash
python3 -m unittest discover -s tests -v
python3 delivery_vision.py --image examples/color_scene.png --target lab_color --output /tmp/vision_image_test.json --preview /tmp/vision_image_test.jpg
python3 delivery_vision.py --image examples/marker_scene.png --target package_7 --output /tmp/vision_marker_test.json --preview /tmp/vision_marker_test.jpg
```

An image-only run intentionally reports `live_source=false` and is not allowed
to drive the integration reader. For video replay use `--source video.mp4
--offline`. A single still image cannot satisfy a consecutive-frame condition.

Development checks use generated images and mocked camera failure; they do
not establish real-world detection accuracy, frame rate, or successful pickup.
See `VALIDATION.md` for the recorded checks. Before integrating motion, test
the actual target, distractors, near/far positions, lighting, occlusion,
multiple matches, and camera disconnection. Then validate the approach and
claws together at a speed appropriate to the mechanism.

To tailor this package, provide a camera photo showing the real target and
distractors, the target dimensions, the camera model/mount view, and whether
printed IDs are allowed. For direct hardware integration, also provide the
team's current mission/motor and claw-control files.

## References

- OpenCV, [Changing Colorspaces](https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html): BGR/HSV conversion, HSV ranges, and color masking.
- OpenCV, [Contour Features](https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html): contour areas, moments, hulls, and bounding boxes.
- OpenCV, [Detection of ArUco Markers](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html): marker dictionaries, generation, and ID detection.
- Project inputs: your uploaded `L3_color_tracking.py`, `L3_image_filter.py`, supply-delivery proposal PDF, and proposal slides.
