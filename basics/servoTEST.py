"""
servo_sweep.py - find the full range of your servo (and your gripper's real
open/closed angles).

Put this file in the same folder as servo.py, then run:
    python3 servo_sweep.py

Commands (type, then press Enter):
    min       go to the minimum angle (0 degrees)
    max       go to the maximum angle (SERVO_RANGE in servo.py, usually 180)
    sweep     slowly sweep min -> max -> min, printing each angle
    +         nudge the angle UP by one step
    -         nudge the angle DOWN by one step
    a NUM     go to an exact angle (example: a 45)
    step NUM  change the nudge/sweep step size in degrees (example: step 5)
    r         release (servo goes limp)
    q         quit

HOW TO USE IT TO FIND YOUR GRIPPER'S LIMITS
    1. Use + and - to creep toward each end, one step at a time.
    2. Stop the moment the gripper reaches its mechanical limit, or you hear
       straining or buzzing. Write down that angle.
    3. Put those angles (backed off by a few degrees) into CLOSED_ANGLE and
       OPEN_ANGLE at the top of servo.py.

SAFETY
    Going to the extremes with the gripper attached can push it against a hard
    stop and stall the servo (heat and stripped gears). For a true full-range
    test, remove the gripper linkage or horn first. With it attached, use
    + and - in small steps instead of "min", "max", or "sweep".
"""
import time
import servo

step = 10                 # degrees per nudge / sweep step (change with "step NUM")
SWEEP_PAUSE = 0.3         # seconds to pause at each sweep step
current = None            # last angle we commanded (None until the first move)


def go(angle):
    """Move to an angle (clamped to 0..SERVO_RANGE) and remember it."""
    global current
    angle = max(0, min(servo.SERVO_RANGE, angle))
    print(f"-> {angle:.0f} degrees")
    servo.set_angle(angle, smooth=False)
    current = angle


def sweep():
    """Sweep from min to max and back, one step at a time. Ctrl+C to stop."""
    top = servo.SERVO_RANGE
    up = list(range(0, top + 1, step))
    if up[-1] != top:
        up.append(top)
    path = up + up[-2::-1]   # 0 ... top ... 0
    print("Sweeping (Ctrl+C to stop)...")
    try:
        for angle in path:
            go(angle)
            time.sleep(SWEEP_PAUSE)
    except KeyboardInterrupt:
        print("\nSweep stopped.")


def handle(command):
    """Run one typed command. Returns False when the user wants to quit."""
    global step
    parts = command.strip().lower().split()
    if not parts:
        return True
    key = parts[0]
    value = float(parts[1]) if len(parts) > 1 else None

    if key == "min":
        go(0)
    elif key == "max":
        go(servo.SERVO_RANGE)
    elif key == "sweep":
        sweep()
    elif key in ("+", "-"):
        if current is None:
            print("No position yet. Start with 'a NUM' (try a 45) first.")
        else:
            go(current + step if key == "+" else current - step)
    elif key == "a" and value is not None:
        go(value)
    elif key == "step" and value is not None:
        step = max(1, value)
        print(f"Step size is now {step:.0f} degrees.")
    elif key == "r":
        print("Released (servo is limp).")
        servo.release()
    elif key == "q":
        return False
    else:
        print("Unknown command. Use min, max, sweep, +, -, a NUM, step NUM, r, or q.")
    return True


def main():
    print(__doc__)
    print(f"Servo range in servo.py: 0 to {servo.SERVO_RANGE} degrees.")
    print("Note: the first move jumps straight to its target, so start with")
    print("something gentle like 'a 45'.\n")
    while True:
        try:
            command = input("sweep> ")
        except (EOFError, KeyboardInterrupt):
            break
        try:
            if not handle(command):
                break
        except ValueError:
            print("Bad number. Example: a 45 or step 5")


if __name__ == "__main__":
    try:
        main()
    finally:
        # Always runs, even on Ctrl+C: stops the signal and closes I2C.
        servo.cleanup()
        print("Cleaned up. Bye!")