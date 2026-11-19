"""SCUTTLE motor outputs with deferred GPIO setup and explicit cleanup.

Preserves the uploaded BCM pins, 150 Hz PWM, channel ordering and PWM formula.
sendLeft/sendRight accept normalized effort in [-1, 1], NOT wheel rad/s.
L2_speed_control.driveOpenLoop performs the wheel-speed-to-effort conversion.
"""
import atexit
import math
import numpy as np

frq = 150
left_chA = left_chB = right_chA = right_chB = None
_PIN_NAMES = (("left_chA", 17), ("left_chB", 18),
              ("right_chA", 22), ("right_chB", 23))
_ready = False


def initialize():
    """Claim all four pins at zero output, only when explicitly needed.

    On partial failure, attempt to zero and close every successfully created
    output. The standalone runner also closes its process GPIO factory.
    """
    global _ready
    if _ready:
        return
    from gpiozero import PWMOutputDevice
    try:
        for name, pin in _PIN_NAMES:
            globals()[name] = PWMOutputDevice(pin, frequency=frq, initial_value=0)
        _ready = True
    except BaseException as exc:
        try:
            close()
        except Exception as cleanup_error:
            if hasattr(exc, "add_note"):
                exc.add_note(f"Motor initialization cleanup: {cleanup_error}")
        raise


def computePWM(speed):
    """The original complementary-PWM conversion, with input validation."""
    speed = float(speed)
    if not math.isfinite(speed) or not -1 <= speed <= 1:
        raise ValueError("Motor effort must be a finite value between -1 and 1")
    if speed == 0:
        return np.array([0.0, 0.0])
    channel_a = 0.5 * (speed + 1.0)
    return np.round(np.array([channel_a, 1.0 - channel_a]), 2)


def _send(speed, channel_b_name, channel_a_name):
    pwm = computePWM(speed)
    # A stop before startup must not initialize the hardware.
    if not _ready and float(speed) == 0:
        return
    initialize()
    try:
        globals()[channel_b_name].value = pwm[0]
        globals()[channel_a_name].value = pwm[1]
    except BaseException as exc:
        try:
            stop()
        except Exception as stop_error:
            if hasattr(exc, "add_note"):
                exc.add_note(f"Motor write failure cleanup: {stop_error}")
        raise


def sendLeft(mySpeed):
    _send(mySpeed, "left_chB", "left_chA")


def sendRight(mySpeed):
    _send(mySpeed, "right_chB", "right_chA")


def stop():
    """Try to zero ALL allocated outputs, even if one output write fails."""
    errors = []
    for name, _ in _PIN_NAMES:
        device = globals()[name]
        if device is not None:
            try:
                device.value = 0
            except Exception as exc:
                errors.append(f"{name}: {exc}")
    if errors:
        raise RuntimeError("Motor stop failed: " + "; ".join(errors))


def close():
    """Zero and close motor devices without initializing any new device.

    This does not close a shared gpiozero factory. The standalone avoidance
    runner closes that process-wide factory after all device cleanup.
    """
    global _ready
    errors = []
    try:
        stop()
    except Exception as exc:
        errors.append(str(exc))
    for name, _ in _PIN_NAMES:
        device = globals()[name]
        if device is not None:
            try:
                device.close()
            except Exception as exc:
                errors.append(f"{name} close: {exc}")
            finally:
                globals()[name] = None
    _ready = False
    if errors:
        raise RuntimeError("Motor cleanup failed: " + "; ".join(errors))


atexit.register(close)


if __name__ == "__main__":
    print("No motor motion started. Use L3_avoid_test.py --drive for the timed test.")
