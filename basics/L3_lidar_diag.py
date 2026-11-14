# L3_lidar_diag.py - raw lidar sanity check, no driving
import time
import numpy as np
import L1_lidar

lidar = L1_lidar.Lidar()
lidar.connect()
thread = lidar.run()
time.sleep(2)

edges = np.arange(-135, 136, 30)   # 9 sectors of 30 deg

try:
    while True:
        ds = lidar.ds
        if ds is None:
            print("no data yet")
            time.sleep(0.5)
            continue

        ang = np.linspace(-135, 135, len(ds))
        print(f"n={len(ds)} (expect 811)  zeros={np.sum(ds == 0)}  "
              f"valid={np.sum(ds > 0.05)}")

        row = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ang >= lo) & (ang < hi) & (ds > 0.05)
            row.append(f"{ds[m].min():4.2f}" if m.any() else " -- ")
        print("sector(deg): " + " ".join(f"{lo:+4d}" for lo in edges[:-1]))
        print("nearest(m):  " + " ".join(f"{r:>4s}" for r in row))
        print()
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    lidar.kill(thread)
