#!/usr/bin/env python3
# plot_mission.py
# Makes the report graphs from a mission log saved by L2_datalog.py (run_logs/*.csv).
#
# ---------------------------------------------------------------------------------------------
# TERMINAL INSTRUCTIONS
#
# 1) Run the robot like normal (this saves the data automatically):
#        sudo ip addr add 192.168.6.2/24 dev eth0
#        python3 -u main_camera_fixed.py --vision-dir ./ComputerVision
#    When it finishes (or after Ctrl+C) it prints where the data was saved, for example
#        Mission data saved to .../basics/run_logs/mission_2026-12-02_14-30-05.csv
#
# 2) Make the graphs for the newest run (run this from the basics folder):
#        cd ~/mxet300_lab/basics            (or wherever your basics folder is)
#        python3 plot_mission.py
#
#    Other options:
#        python3 plot_mission.py run_logs/mission_2026-12-02_14-30-05.csv   one specific run
#        python3 plot_mission.py --compare                                  all runs on one path map
#        python3 plot_mission.py --compare run_logs/a.csv run_logs/b.csv    only these runs
#
# 3) The graphs are saved as PNG files in a folder next to the log, for example
#        run_logs/plots_mission_2026-12-02_14-30-05/
#            path.png            where SCUTTLE drove (x vs y)
#            timeline.png        speed, heading and obstacle distance vs time
#            obstacle_gap.png    obstacle distance vs time with the stop distance (basic module)
#            wheel_speeds.png    wheel speed targets vs measured (PI control)
#            summary.txt         numbers to quote in the report
#
# 4) If it says "No module named matplotlib", install it once on the Pi:
#        sudo apt install python3-matplotlib
#    (or: pip3 install matplotlib --break-system-packages)
#    You can also copy the CSV to a laptop with Python + matplotlib and run this script there.
#
# 5) To get the PNGs onto your laptop: in VS Code (Remote SSH), right-click the PNG in the
#    file explorer and choose Download. Or from a laptop terminal:
#        scp <user>@<robot-name>:~/mxet300_lab/basics/run_logs/plots_*/*.png .
#
# The CSV files also open in Excel if you want to make your own charts (one row per loop).
# ---------------------------------------------------------------------------------------------

import argparse
import csv
import glob
import math
import os
import sys

try:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")                     # no screen needed (works over SSH)
    import matplotlib.pyplot as plt
except ImportError as error:
    print("Missing package:", error)
    print("Install it with:  sudo apt install python3-matplotlib python3-numpy")
    sys.exit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "run_logs")

PHASE_COLORS = {"pickup": "#E8E1F0", "turn": "#FFF1CC", "outbound": "#DCEBF7",
                "dropoff": "#DFF0DF", "return": "#FBE3D2", "route": "#DCEBF7"}
LINE = {"outbound": "#1F5C99", "return": "#C0602B"}
BLOCKED = "#B23B3B"

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})


# ----------------------------------------------------------------- reading the log
def fnum(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def load(path):
    rows, events = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = fnum(r.get("time_s"))
            if r.get("event"):
                events.append({"t": t, "name": r["event"], "detail": r.get("detail", ""), "phase": r.get("phase", "")})
            else:
                rows.append(r)
    if not rows:
        raise SystemExit("No data rows in " + path + " (did the robot start driving?)")
    d = {"phase": [r["phase"] for r in rows], "status": [r["status"] for r in rows]}
    for key in ("time_s", "x_m", "y_m", "heading_deg", "gap_m", "xdot_cmd", "thetadot_cmd",
                "phiL_target", "phiR_target", "phiL_actual", "phiR_actual"):
        d[key] = np.array([fnum(r.get(key)) for r in rows])
    d["blocked"] = np.array(["blocked" in s for s in d["status"]])
    d["phase"] = np.array(d["phase"])
    d["events"] = events
    d["name"] = os.path.splitext(os.path.basename(path))[0]
    return d


def driving(d):
    """Rows where SCUTTLE is driving the route (not picking up, turning in place, or dropping off)."""
    return ~np.isin(d["phase"], ["pickup", "turn", "dropoff"])


def settings(d):
    out = {"stop_distance": 0.40, "clear_distance": 0.55}
    waypoints = []
    for e in d["events"]:
        parts = e["detail"].split("|")
        if e["name"] == "setting" and len(parts) == 2:
            out[parts[0]] = fnum(parts[1])
        elif e["name"] == "waypoint" and len(parts) == 3:
            waypoints.append((parts[0], fnum(parts[1]), fnum(parts[2])))
    out["waypoints"] = waypoints
    return out


def spans(mask, t):
    """Start and end times of each run of True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = t[i]
        if not m and start is not None:
            out.append((start, t[i])); start = None
    if start is not None:
        out.append((start, t[-1]))
    return out


def end_time(d):
    times = [d["time_s"][-1]] + [e["t"] for e in d["events"] if math.isfinite(e["t"])]
    return max(times)


def phase_spans(d):
    """(phase, start, end) for each phase, from the phase events (includes phases with no driving rows)."""
    starts = [(e["t"], e["detail"]) for e in d["events"] if e["name"] == "phase"]
    if not starts:                                   # older logs: use the rows
        return [(p, a, b) for p in PHASE_COLORS for a, b in spans(d["phase"] == p, d["time_s"])]
    t_end = end_time(d)
    return [(p, a, starts[i + 1][0] if i + 1 < len(starts) else t_end) for i, (a, p) in enumerate(starts)]


def shade_phases(ax, d, label=True):
    t_end = end_time(d)
    for phase, a, b in phase_spans(d):
        ax.axvspan(a, b, color=PHASE_COLORS.get(phase, "#EEEEEE"), alpha=0.6, lw=0, zorder=0)
        if label and b - a > 0.05 * t_end:
            ax.text((a + b) / 2, 1.0, phase, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=9, color="#555")


def last_goal(cfg):
    """The final waypoint of the run (Start for the full mission)."""
    return cfg["waypoints"][-1] if cfg["waypoints"] else ("Start", 0.0, 0.0)


def broken(t, *ys, max_dt=0.5):
    """Insert a blank point wherever no data was saved for a while (e.g. the drop-off wait),
    so the graph does not draw a straight line across that time."""
    t = np.asarray(t, float)
    cut = np.where(np.diff(t) > max_dt)[0] + 1
    out = [np.insert(t, cut, np.nan)]
    for y in ys:
        out.append(np.insert(np.asarray(y, float), cut, np.nan))
    return out


def save(fig, folder, name):
    out = os.path.join(folder, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  saved", out)


# ----------------------------------------------------------------- graphs for one run
def plot_path(d, cfg, folder):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    labels = {"outbound": "To destination", "return": "Return to start", "route": "Route"}
    for phase in ("outbound", "return", "route"):
        m = d["phase"] == phase
        if m.any():
            ax.plot(d["x_m"][m], d["y_m"][m], "-", color=LINE.get(phase, "#1F5C99"), lw=2, label=labels[phase])
    b = d["blocked"] & driving(d)
    if b.any():
        ax.plot(d["x_m"][b], d["y_m"][b], "o", color=BLOCKED, ms=7, label="Stopped for an obstacle")
    for name, x, y in cfg["waypoints"]:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            continue                                  # the start is drawn below
        ax.plot(x, y, "s", color="#222", ms=8)
        ax.annotate(name, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=10)
    ax.plot(0, 0, "^", color="#2E7D4F", ms=11, label="Start (after the 180° turn)")
    m = driving(d)
    if m.any():
        xe, ye = d["x_m"][m][-1], d["y_m"][m][-1]
        name, gx, gy = last_goal(cfg)
        ax.plot(xe, ye, "X", color="#222", ms=11, label=f"End ({math.hypot(xe - gx, ye - gy) * 100:.1f} cm from {name}, by odometry)")
    ax.set_xlabel("x (m), forward from start")
    ax.set_ylabel("y (m), left of start")
    ax.set_title("SCUTTLE path from encoder odometry")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=9)
    save(fig, folder, "path.png")


def plot_timeline(d, cfg, folder):
    t = d["time_s"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax = axes[0]
    shade_phases(ax, d)
    tb, xd, td = broken(t, d["xdot_cmd"], d["thetadot_cmd"])
    ax.plot(tb, xd, color="#1F5C99", lw=1.6, label="forward speed (m/s)")
    ax.plot(tb, td, color="#C0602B", lw=1.2, alpha=0.8, label="turn speed (rad/s)")
    ax.set_ylabel("Speed command")
    ax.legend(loc="upper right", fontsize=9)
    ax = axes[1]
    shade_phases(ax, d, label=False)
    for phase in PHASE_COLORS:          # heading restarts at each phase, so unwrap each one separately
        m = d["phase"] == phase
        h = d["heading_deg"][m]
        if m.any() and np.isfinite(h).any():
            ax.plot(t[m], np.degrees(np.unwrap(np.radians(np.nan_to_num(h)))), color="#333", lw=1.6)
    ax.set_ylabel("Heading (deg)")
    ax = axes[2]
    shade_phases(ax, d, label=False)
    gap = np.where(d["gap_m"] > 2.0, np.nan, d["gap_m"])            # 9.99 = nothing in the path
    ax.plot(*broken(t, gap), color="#333", lw=1.4, label="obstacle distance")
    ax.axhline(cfg["stop_distance"], color=BLOCKED, ls="--", lw=1.3, label=f"stop distance ({cfg['stop_distance']:.2f} m)")
    for a, b in spans(d["blocked"], t):
        ax.axvspan(a, b, color=BLOCKED, alpha=0.18, lw=0)
    ax.set_ylim(0, 2.0)
    ax.set_ylabel("Obstacle gap (m)")
    ax.set_xlabel("Time since mission start (s)")
    ax.set_xlim(0, end_time(d))
    ax.legend(loc="upper right", fontsize=9)
    fig.suptitle("Mission timeline (shaded by phase; red = stopped for an obstacle)", y=1.0)
    fig.tight_layout()
    save(fig, folder, "timeline.png")


def plot_gap(d, cfg, folder):
    t = d["time_s"]
    m = driving(d)
    if not m.any():
        return
    fig, ax = plt.subplots(figsize=(11, 4.8))
    gap = np.where(d["gap_m"] > 2.0, np.nan, d["gap_m"])
    clear = np.where(d["gap_m"] > 2.0, 2.0, np.nan)
    ax.plot(*broken(t[m], gap[m]), color="#333", lw=1.6, label="distance to obstacle in path")
    ax.plot(*broken(t[m], clear[m]), color="#9AA5B1", lw=3, alpha=0.6, label="path clear (nothing within 2 m)")
    ax.axhline(cfg["stop_distance"], color=BLOCKED, ls="--", lw=1.5, label=f"stop distance {cfg['stop_distance']:.2f} m")
    ax.axhline(cfg["clear_distance"], color="#2E7D4F", ls=":", lw=1.5, label=f"restart distance {cfg['clear_distance']:.2f} m")
    for i, (a, b) in enumerate(spans(d["blocked"], t)):
        ax.axvspan(a, b, color=BLOCKED, alpha=0.15, lw=0, label="stopped" if i == 0 else None)
        ax.text((a + b) / 2, 1.9, f"{b - a:.1f} s", ha="center", fontsize=9, color=BLOCKED)
    ax.set_ylim(0, 2.1)
    ax.set_xlim(t[m][0], t[m][-1])
    ax.set_xlabel("Time since mission start (s)")
    ax.set_ylabel("Gap from robot front (m)")
    ax.set_title("LIDAR obstacle distance while driving")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, frameon=False)
    save(fig, folder, "obstacle_gap.png")


def plot_wheels(d, folder):
    t = d["time_s"]
    if not np.isfinite(d["phiL_actual"]).any():
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ax, side, key in ((axes[0], "Left", "L"), (axes[1], "Right", "R")):
        shade_phases(ax, d, label=False)
        tgt, act = d["phi%s_target" % key], d["phi%s_actual" % key]
        tb, tg, ac = broken(t, tgt, act)
        ax.plot(tb, tg, color="#1F5C99", lw=1.6, label="target")
        ax.plot(tb, ac, color="#C0602B", lw=1.0, alpha=0.85, label="measured")
        ok = np.isfinite(tgt) & np.isfinite(act) & (np.abs(tgt) > 0.1)
        err = np.mean(np.abs(tgt[ok] - act[ok])) if ok.any() else float("nan")
        ax.set_ylabel(f"{side} wheel (rad/s)")
        ax.set_title(f"{side} wheel: average error while driving = {err:.2f} rad/s", fontsize=11)
        ax.legend(loc="upper right", fontsize=9)
    axes[1].set_xlabel("Time since mission start (s)")
    axes[1].set_xlim(0, end_time(d))
    fig.suptitle("Closed-loop (PI) wheel speed control during the mission\n"
                 "(background: purple pickup, yellow turn, blue to destination, green drop-off, orange return)",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    save(fig, folder, "wheel_speeds.png")


def summary(d, cfg, folder):
    t = d["time_s"]
    ev = d["events"]
    lines = [f"Run: {d['name']}", ""]
    t_end = end_time(d)
    lines.append(f"Total time logged: {t_end:.1f} s")
    for phase, a, b in phase_spans(d):
        lines.append(f"  {phase:<9} {a:6.1f} s to {b:6.1f} s  ({b - a:5.1f} s)")
    lines.append("")
    for e in ev:
        if e["name"] in ("marker_seen", "pickup_confirmed", "wrong_marker", "turn_complete",
                         "mission_complete", "mission_stopped"):
            lines.append(f"{e['name']:<17} at {e['t']:6.1f} s   {e['detail']}")
    lines.append("")
    # obstacle stops
    stops = spans(d["blocked"], t)
    stop_events = [e for e in ev if e["name"] == "obstacle_stop"]
    lines.append(f"Obstacle stops: {len(stops)}   (total time stopped {sum(b - a for a, b in stops):.1f} s)")
    for i, (a, b) in enumerate(stops):
        detail = stop_events[i]["detail"].replace("|", ", ") if i < len(stop_events) else ""
        lines.append(f"  stop {i + 1}: at {a:6.1f} s, waited {b - a:5.1f} s   {detail}")
    lines.append("")
    # distance driven and end point
    for phase in ("outbound", "return", "route"):
        m = d["phase"] == phase
        if m.sum() > 1:
            dist = np.nansum(np.hypot(np.diff(d["x_m"][m]), np.diff(d["y_m"][m])))
            lines.append(f"Distance driven ({phase}, odometry): {dist:.2f} m")
    m = driving(d)
    if m.any():
        xe, ye = d["x_m"][m][-1], d["y_m"][m][-1]
        name, gx, gy = last_goal(cfg)
        lines.append(f"Odometry end point: x = {xe:.3f} m, y = {ye:.3f} m  ->  {math.hypot(xe - gx, ye - gy) * 100:.1f} cm from {name}")
        lines.append(f"  (This is where the robot THINKS it stopped. Tape-measure where it really stopped compared")
        lines.append(f"   to the {name} mark on the floor; the difference is the odometry error for the report.)")
    lines.append(f"Max forward speed command: {np.nanmax(d['xdot_cmd']):.2f} m/s")
    for key, side in (("L", "left"), ("R", "right")):
        tgt, act = d["phi%s_target" % key], d["phi%s_actual" % key]
        ok = np.isfinite(tgt) & np.isfinite(act) & (np.abs(tgt) > 0.1)
        if ok.any():
            lines.append(f"Average {side} wheel speed error while driving: {np.mean(np.abs(tgt[ok] - act[ok])):.2f} rad/s")
    text = "\n".join(lines)
    with open(os.path.join(folder, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text + "\n")


# ----------------------------------------------------------------- several runs
def plot_compare(paths):
    folder = os.path.join(LOG_DIR, "plots_compare")
    os.makedirs(folder, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    rows = []
    cfg = None
    for i, p in enumerate(paths):
        d = load(p)
        cfg = cfg or settings(d)
        m = driving(d)
        if not m.any():
            continue
        ax.plot(d["x_m"][m], d["y_m"][m], "-", color=colors[i % 10], lw=1.6, label=f"Run {i + 1}")
        b = d["blocked"] & m
        ax.plot(d["x_m"][b], d["y_m"][b], "o", color=colors[i % 10], ms=5)
        xe, ye = d["x_m"][m][-1], d["y_m"][m][-1]
        ax.plot(xe, ye, "X", color=colors[i % 10], ms=10)
        stops = spans(d["blocked"], d["time_s"])
        name, gx, gy = last_goal(settings(d))
        rows.append(f"Run {i + 1}: {d['name']}  time {end_time(d):.1f} s, obstacle stops {len(stops)}, "
                    f"odometry end {math.hypot(xe - gx, ye - gy) * 100:.1f} cm from {name}")
    for name, x, y in (cfg or {}).get("waypoints", []):
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            continue
        ax.plot(x, y, "s", color="#222", ms=8)
        ax.annotate(name, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=10)
    ax.plot(0, 0, "^", color="#2E7D4F", ms=11, label="Start")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"{len(rows)} runs of the delivery route (X = end point, dots = obstacle stops)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=9, loc="best")
    save(fig, folder, "compare_paths.png")
    text = "\n".join(rows)
    with open(os.path.join(folder, "compare_summary.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


def main():
    parser = argparse.ArgumentParser(description="Make report graphs from SCUTTLE run logs.")
    parser.add_argument("logs", nargs="*", help="CSV log(s); default: newest file in run_logs/")
    parser.add_argument("--compare", action="store_true", help="overlay several runs on one path map")
    args = parser.parse_args()

    all_logs = sorted(glob.glob(os.path.join(LOG_DIR, "*.csv")), key=os.path.getmtime)
    if args.compare:
        paths = args.logs or all_logs
        if not paths:
            raise SystemExit("No logs found in " + LOG_DIR)
        plot_compare(paths)
        return
    if args.logs:
        path = args.logs[0]
    elif all_logs:
        path = all_logs[-1]
    else:
        raise SystemExit("No logs found in " + LOG_DIR + ". Run the mission first.")

    print("Reading", path)
    d = load(path)
    cfg = settings(d)
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), "plots_" + d["name"])
    os.makedirs(folder, exist_ok=True)
    plot_path(d, cfg, folder)
    plot_timeline(d, cfg, folder)
    plot_gap(d, cfg, folder)
    plot_wheels(d, folder)
    summary(d, cfg, folder)
    print("Graphs saved in", folder)


if __name__ == "__main__":
    main()
