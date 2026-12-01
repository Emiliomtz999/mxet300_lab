"""
servo.py - control a servo through a PCA9685 on a Raspberry Pi 5.

WIRING (PCA9685 -> Pi 5)
    VCC -> 3.3V  (pin 1)
    GND -> GND   (pin 14)
    SDA -> GPIO2 (pin 3)
    SCL -> GPIO3 (pin 5)
    Servo power goes to the PCA9685 V+ screw terminal from a separate 5-6V
    supply (share its ground with the Pi). Do NOT power servos from the Pi's
    5V pin.

SETUP
    sudo raspi-config  -> Interface Options -> I2C -> enable
    sudo apt install python3-smbus2     (or: pip install smbus2)
    i2cdetect -y 1                      (should show 0x40)

FUNCTIONS YOU CAN CALL
    open_servo(percent)      move toward OPEN_ANGLE (100 = fully open)
    close_servo()            move to CLOSED_ANGLE
    set_angle(angle)         move to an exact angle in degrees
    release()                stop holding the servo (no jitter/heat)
    cleanup()                release + close I2C when your program ends

EXAMPLE
    import servo
    servo.open_servo()        # fully open
    servo.open_servo(50)      # half open
    servo.close_servo()
    servo.release()           # servo goes limp
    servo.cleanup()           # always call this at the end
"""
import time
from smbus2 import SMBus

# ---- Settings you can change ------------------------------------------------
I2C_BUS = 0          # Pi header I2C bus
PCA_ADDRESS = 0x60   # default PCA9685 address (A5 is soldered on chip to gain 0x60 address)
SERVO_CHANNEL = 0    # which PCA9685 output (0-15) the servo is plugged into

CLOSED_ANGLE = 10     # degrees when "closed"
OPEN_ANGLE = 90      # degrees when "fully open"

MIN_PULSE_US = 500   # pulse width at 0 degrees   (tune per servo: 500-1000)
MAX_PULSE_US = 2400  # pulse width at 180 degrees (tune per servo: 2000-2500)
SERVO_RANGE = 180    # total travel of your servo in degrees (180 or 270, etc.)

MOVE_STEP_DELAY = 0.01  # seconds between 1-degree steps (bigger = slower)
# -----------------------------------------------------------------------------

# PCA9685 register addresses and constants (you shouldn't need to change these)
_MODE1 = 0x00
_PRESCALE = 0xFE
_LED0_ON_L = 0x06
_OSC_HZ = 25_000_000
_FREQ_HZ = 50  # standard servo frequency

_bus = None             # the I2C connection; opened the first time it's needed
_current_angle = None   # last angle we moved to (used for smooth movement)


def _init():
    """INTERNAL (you don't call this). Opens the I2C bus and configures the
    PCA9685 for 50 Hz servo signals. Runs automatically the first time you
    move or release the servo, and does nothing after that."""
    global _bus
    if _bus is not None:
        return
    _bus = SMBus(I2C_BUS)
    prescale = round(_OSC_HZ / (4096 * _FREQ_HZ)) - 1
    _bus.write_byte_data(PCA_ADDRESS, _MODE1, 0x10)       # sleep (needed to set prescale)
    _bus.write_byte_data(PCA_ADDRESS, _PRESCALE, prescale)
    _bus.write_byte_data(PCA_ADDRESS, _MODE1, 0x20)       # wake, auto-increment on
    time.sleep(0.005)
    _bus.write_byte_data(PCA_ADDRESS, _MODE1, 0xA0)       # restart + auto-increment


def _set_pwm(channel, on, off):
    """INTERNAL (you don't call this). Writes the raw on/off timing values for
    one PCA9685 channel over I2C. This is what actually tells the servo where
    to go."""
    _bus.write_i2c_block_data(
        PCA_ADDRESS,
        _LED0_ON_L + 4 * channel,
        [on & 0xFF, on >> 8, off & 0xFF, off >> 8],
    )


def _angle_to_ticks(angle):
    """INTERNAL (you don't call this). Converts an angle in degrees into the
    PCA9685's 0-4095 timing value, using MIN_PULSE_US / MAX_PULSE_US."""
    pulse = MIN_PULSE_US + (angle / SERVO_RANGE) * (MAX_PULSE_US - MIN_PULSE_US)
    return round(pulse / (1_000_000 / _FREQ_HZ) * 4096)


def set_angle(angle, smooth=True):
    """Move the servo to an exact angle in degrees. Pauses your program until
    the move is done.

    Use this when you need a specific angle. For simple open/close behavior,
    open_servo() and close_servo() are easier.

    angle:  target in degrees, from 0 to SERVO_RANGE (values outside this are
            clamped to the nearest limit).
    smooth: True  = move in 1-degree steps (gentle, speed set by
                    MOVE_STEP_DELAY). The very first move after starting
                    jumps straight there since the starting position is unknown.
            False = jump straight to the angle as fast as the servo can.

    Examples:
        servo.set_angle(45)
        servo.set_angle(120, smooth=False)
    """
    global _current_angle
    _init()
    angle = max(0, min(SERVO_RANGE, angle))

    if smooth and _current_angle is not None and _current_angle != angle:
        step = 1 if angle > _current_angle else -1
        a = _current_angle
        while round(a) != round(angle):
            a += step
            _set_pwm(SERVO_CHANNEL, 0, _angle_to_ticks(a))
            time.sleep(MOVE_STEP_DELAY)

    _set_pwm(SERVO_CHANNEL, 0, _angle_to_ticks(angle))
    _current_angle = angle
    time.sleep(0.15)  # let it settle


def open_servo(percent=100, smooth=True):
    """Open the servo by a percentage of its travel. Pauses until done.

    percent: 0-100. 0 = CLOSED_ANGLE, 100 = OPEN_ANGLE (default), 50 = halfway.
    smooth:  True = move gradually (default), False = jump straight there.

    Examples:
        servo.open_servo()        # fully open
        servo.open_servo(50)      # half open
    """
    percent = max(0, min(100, percent))
    set_angle(CLOSED_ANGLE + (OPEN_ANGLE - CLOSED_ANGLE) * percent / 100, smooth)


def close_servo(smooth=True):
    """Move the servo to CLOSED_ANGLE. Pauses until done.

    smooth: True = move gradually (default), False = jump straight there.
            Use smooth=False for the very first move after power-up, since
            the servo's starting position is unknown.

    Example:
        servo.close_servo()
    """
    set_angle(CLOSED_ANGLE, smooth)


def release():
    """Stop sending pulses so the servo goes limp (stops buzzing and heating).

    Call this after a move when you don't need the servo to hold position.
    The servo can be pushed by hand afterwards, and will not hold against load.

    Example:
        servo.open_servo()
        servo.release()
    """
    _init()
    _set_pwm(SERVO_CHANNEL, 0, 0x1000)


def cleanup():
    """Release the servo and close the I2C connection. Call this ONCE when
    your program is finished (ideally in a try/finally).

    Example:
        try:
            servo.open_servo()
        finally:
            servo.cleanup()
    """
    global _bus
    if _bus is not None:
        release()
        _bus.close()
        _bus = None


if __name__ == "__main__":
    # Runs only when you do:  python3 servo.py   (a quick test sweep)
    try:
        close_servo(smooth=False)
        time.sleep(1)
        open_servo(25)
        time.sleep(1)
        open_servo(100)
        time.sleep(1)
        close_servo()
    finally:
        cleanup()
