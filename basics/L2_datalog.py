# L2_datalog.py
# Saves one row of mission data every control loop (about 20 rows per second) to a CSV file,
# so the run can be plotted afterwards with plot_mission.py or opened in Excel.
#
# Files are saved in basics/run_logs/ (NOT /tmp), so they are still there after a reboot:
#     run_logs/run_2026-12-02_14-30-05.csv
#
# CSV columns:
#   time_s            seconds since the mission started
#   phase             pickup / turn / outbound / dropoff / return
#   status            what the navigation code is doing (e.g. "Point A: drive", "Point B: blocked")
#   x_m, y_m          SCUTTLE position from the encoders (odometry), in meters
#   heading_deg       SCUTTLE heading from the encoders, in degrees
#   gap_m             distance from the front of SCUTTLE to the closest obstacle in its path
#                     (9.99 = nothing in the path, blank = LIDAR not checked)
#   xdot_cmd          forward speed command after the acceleration limit (m/s)
#   thetadot_cmd      turning speed command after the acceleration limit (rad/s)
#   phiL_target, phiR_target   wheel speed targets from inverse kinematics (rad/s)
#   phiL_actual, phiR_actual   wheel speeds measured by the encoders (rad/s)
#   event, detail     filled only on rows that mark an event (gripper closed, arrived, buzzer, ...)
#
# This file only uses the Python standard library. Every function is wrapped so that a logging
# problem (full disk, missing folder, ...) prints one warning and never stops the robot.
#
# Nothing to run in the terminal for this file. It is used by L3_delivery_vic.py and
# main_camera_fixed.py. To make the graphs after a run:
#     python3 plot_mission.py

import csv
import os
import time
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_logs")
COLUMNS = ["time_s", "phase", "status", "x_m", "y_m", "heading_deg", "gap_m",
           "xdot_cmd", "thetadot_cmd", "phiL_target", "phiR_target", "phiL_actual", "phiR_actual",
           "event", "detail"]

_file = None
_writer = None
_t0 = None
_phase = "pickup"
_path = None
_warned = False


def _warn(error):
    global _warned
    if not _warned:
        print("Data log warning (the robot keeps running):", error, flush=True)
        _warned = True


def _num(value, digits=4):
    """Round a number for the CSV; blank if it is missing."""
    try:
        if value is None:
            return ""
        return round(float(value), digits)
    except (TypeError, ValueError):
        return ""


def start(name=None):
    """Open a new CSV file for this run. Called once at the start of the mission."""
    global _file, _writer, _t0, _phase, _path
    stop()
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        _path = os.path.join(LOG_DIR, (name or "run") + "_" + stamp + ".csv")
        _file = open(_path, "w", newline="", buffering=1)      # line buffered: each row is saved right away
        _writer = csv.writer(_file)
        _writer.writerow(COLUMNS)
        _t0 = time.monotonic()
        _phase = "pickup"
        print("Saving mission data to", _path, flush=True)
    except Exception as error:
        _file = _writer = None
        _warn(error)
    return _path


def _row(values):
    global _phase
    if _writer is None:
        start()                     # running L3_delivery_vic.py (or main.py) by itself also gets a log
        _phase = "route"
    if _writer is None:
        return
    try:
        _writer.writerow(values)
    except Exception as error:
        _warn(error)


def elapsed():
    return 0.0 if _t0 is None else time.monotonic() - _t0


def set_phase(phase):
    """pickup / turn / outbound / dropoff / return"""
    global _phase
    _phase = phase
    event("phase", phase)


def record(status, x, y, heading_deg, gap, xdot_cmd=None, thetadot_cmd=None,
           pd_targets=None, pd_actual=None):
    """One row per control loop."""
    pt = pd_targets if pd_targets is not None else (None, None)
    pa = pd_actual if pd_actual is not None else (None, None)
    _row([_num(elapsed(), 3), _phase, status, _num(x), _num(y), _num(heading_deg, 2), _num(gap, 3),
          _num(xdot_cmd), _num(thetadot_cmd), _num(pt[0], 3), _num(pt[1], 3), _num(pa[0], 3), _num(pa[1], 3),
          "", ""])


def event(name, detail=""):
    """A row that marks something that happened (no sensor values)."""
    _row([_num(elapsed(), 3), _phase, "", "", "", "", "", "", "", "", "", "", "", name, detail])


def stop():
    """Close the file. Safe to call more than once."""
    global _file, _writer
    if _file is not None:
        try:
            _file.close()
        except Exception:
            pass
    _file = _writer = None


def path():
    return _path
