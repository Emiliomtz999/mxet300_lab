# L3_lidar_diag2.py - find self-hits (run with nothing in front)
import time
import numpy as np
import L1_lidar

lidar = L1_lidar.Lidar()
lidar.connect()
thread = lidar.run()
time.sleep(2)

try:
    while True:
        ds = lidar.ds
        if ds is None:
            time.sleep(0.5)
            continue
        ang = np.linspace(-135, 135, len(ds))
        close = (ds > 0.05) & (ds < 0.6)
        print(f"{close.sum()} pts under 0.6 m")
        if close.any():
            print(f"  angle range: {ang[close].min():+.0f} to {ang[close].max():+.0f} deg")
            # group into clusters
            idx = np.where(close)[0]
            splits = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
            for s in splits:
                print(f"  {ang[s[0]]:+6.1f} to {ang[s[-1]]:+6.1f} deg  "
                      f"min {ds[s].min():.2f} m")
        print()
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    lidar.kill(thread)
