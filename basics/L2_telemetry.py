import L1_ina as vol
import L1_log as log
import time

while True:
    Batteryvoltage = vol.readVolts()
    log.tmpFile(Batteryvoltage,"volsend.txt")
    time.sleep(0.2)

