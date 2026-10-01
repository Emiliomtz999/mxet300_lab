import time
import L2_kinematics as L2Kin # giving it a short alias
import L1_log as Log# giving it a short alias

while True:
    col_cha_sp = L2Kin.getMotion() # get the chassis speeds [xdot, thetadot]
    col_wl_sp = L2Kin.getPdCurrent() # get the wheel speeds [pdl, pdr]
    
    print(f'Collected Chassis Speeds: {col_cha_sp} | Collected Wheel Speeds: {col_wl_sp}')# print all four to the terminal
    
    Log.tmpFile(col_cha_sp[0], "xdot.txt") # Temp file for linear speed of chassis
    Log.tmpFile(col_cha_sp[1], "thetadot.txt") # Temp file for rotational speed for chassis
    Log.tmpFile(col_wl_sp[0], "pdl.txt") # Temp file for left wheel speed (pdl)
    Log.tmpFile(col_wl_sp[1], "pdr.txt") # Temp file for right wheel speed (pdr)

    time.sleep(0.2) # Sleep