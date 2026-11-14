# L3_motor_enc_test.py - drive both wheels forward for 2 s and show what each encoder reports. ON BLOCKS.
import time
import numpy as np
import L1_encoder as enc
import L2_kinematics as kin
import L2_speed_control as sc

prev = enc.readShaftPositions()
total = np.zeros(2)
t0 = time.time()
try:
    while time.time() - t0 < 2.0:
        sc.driveOpenLoop(np.array([3.0, 3.0]))       # both wheels "forward"
        time.sleep(0.05)
        now = enc.readShaftPositions()
        total += kin.phiTravels(prev, now)
        prev = now
finally:
    sc.driveOpenLoop(np.array([0.0, 0.0]))
print(f"wheel travel (deg): left={total[0]:.0f}  right={total[1]:.0f}")
