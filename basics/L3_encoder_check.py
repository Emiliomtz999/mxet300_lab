# L3_encoder_check.py - shows raw accumulated wheel travel so we can see what each encoder does
import time
import numpy as np
import L1_encoder as enc
import L2_kinematics as kin

prev = enc.readShaftPositions()
total = np.zeros(2)          # accumulated wheel travel (deg) [left, right]
try:
    while True:
        time.sleep(0.05)
        now = enc.readShaftPositions()
        total += kin.phiTravels(prev, now)
        prev = now
        dist = np.radians(total) * kin.R                       # meters each wheel rolled
        theta = np.degrees((dist[1] - dist[0]) / (2 * kin.L))  # unwrapped heading, deg
        print(f"L={total[0]:8.1f} deg ({dist[0]:+.2f} m)   R={total[1]:8.1f} deg ({dist[1]:+.2f} m)   theta={theta:8.1f} deg")
except KeyboardInterrupt:
    pass
