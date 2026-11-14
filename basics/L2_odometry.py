# L2_odometry.py - dead-reckoning pose from wheel encoders
import math
import L1_encoder as enc
import L2_kinematics as kin

R = kin.R          # wheel radius
L = kin.L          # half wheelbase

SIGN_L = -1    # left encoder counts backwards when driving forward
SIGN_R = 1

x, y, theta = 0.0, 0.0, 0.0   # m, m, rad. theta 0 = +x axis, + = CCW (left)
_prev = None


def reset(x0=0.0, y0=0.0, theta0=0.0):
    global x, y, theta, _prev
    x, y, theta = x0, y0, theta0
    _prev = enc.readShaftPositions()


def update():
    """Call every loop (>= 10 Hz). Returns (x, y, theta)."""
    global x, y, theta, _prev
    now = enc.readShaftPositions()
    if _prev is None:
        _prev = now
        return x, y, theta
    wheel_deg = kin.phiTravels(_prev, now)     # [left, right] wheel travel (deg), handles wrap
    _prev = now
    dl = SIGN_L * math.radians(wheel_deg[0]) * R
    dr = SIGN_R * math.radians(wheel_deg[1]) * R
    if abs(dl) > 0.1 or abs(dr) > 0.1:         # failed I2C read / glitch -> skip this step
        return x, y, theta
    ds = (dl + dr) / 2
    dth = (dr - dl) / (2 * L)
    x += ds * math.cos(theta + dth / 2)
    y += ds * math.sin(theta + dth / 2)
    theta = (theta + dth + math.pi) % (2 * math.pi) - math.pi
    return x, y, theta


if __name__ == "__main__":
    import time
    reset()
    while True:
        px, py, pth = update()
        print(f"x={px:.2f} y={py:.2f} th={math.degrees(pth):.1f}")
        time.sleep(0.05)
