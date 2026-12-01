"""
main.py - test the servo gripper from the keyboard.

Put this file in the same folder as servo.py and buzzer.py, then run:
    python3 main.py

Type a command and press Enter:
    o        open fully
    c        close fully
    h        half open
    p NUM    open to NUM percent (example: p 30)
    a NUM    go to an exact angle in degrees (example: a 45)
    r        release (servo goes limp, stops buzzing/heating)
    s        play the delivery song
    q        quit

Before testing, check the settings at the top of servo.py:
    SERVO_CHANNEL  -> which PCA9685 output the gripper is plugged into
    CLOSED_ANGLE / OPEN_ANGLE -> the angles for closed and open
    PCA_ADDRESS    -> run "i2cdetect -y 1" and confirm it matches
"""
import servo
import buzzer

USE_BUZZER = True   # set False to skip the beeps and sounds


def beep_ok():
    """Short confirmation sound after a successful move."""
    if USE_BUZZER:
        buzzer.beep(0.08, 1200)


def handle(command):
    """Run one typed command. Returns False when the user wants to quit."""
    parts = command.strip().lower().split()
    if not parts:
        return True
    key = parts[0]
    value = float(parts[1]) if len(parts) > 1 else None

    if key == "o":
        print("Opening...")
        servo.open_servo()
        beep_ok()
    elif key == "c":
        print("Closing...")
        servo.close_servo()
        beep_ok()
    elif key == "h":
        print("Half open...")
        servo.open_servo(50)
        beep_ok()
    elif key == "p" and value is not None:
        print(f"Opening to {value:.0f}%...")
        servo.open_servo(value)
        beep_ok()
    elif key == "a" and value is not None:
        print(f"Moving to {value:.0f} degrees...")
        servo.set_angle(value)
        beep_ok()
    elif key == "r":
        print("Released (servo is limp).")
        servo.release()
    elif key == "s":
        if USE_BUZZER:
            buzzer.play_song(buzzer.SONG)
    elif key == "q":
        return False
    else:
        print("Unknown command. Use o, c, h, p NUM, a NUM, r, s, or q.")
    return True


def main():
    print(__doc__)
    print("Note: the first move jumps straight to its target, so make sure")
    print("the gripper has room to move before your first command.\n")
    while True:
        try:
            command = input("command> ")
        except (EOFError, KeyboardInterrupt):
            break
        try:
            if not handle(command):
                break
        except ValueError:
            print("Bad number. Example: p 30 or a 45")


if __name__ == "__main__":
    try:
        main()
    finally:
        # Always runs, even on Ctrl+C: frees the servo and the buzzer.
        servo.cleanup()
        buzzer.cleanup()
        print("Cleaned up. Bye!")
