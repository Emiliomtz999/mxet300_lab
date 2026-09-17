import L2_compass_heading
import L1_log
import time

def get_compass_heading():
    return L2_compass_heading.get_heading()

def get_cardinal_direction(heading):
    directions = ["North", "North East", "East", "South East", "South", "South West", "West", "North West"]
    index = int(round((heading  % 360) / 45) % 8) # Normalize heading to 0-7 index
    return directions[index]

while True:
    heading = get_compass_heading()
    direction = get_cardinal_direction(heading)

    L1_log.tmpFile(heading, "heading.txt") # Log compass heading
    L1_log.stringTmpFile(direction, "carddirec.txt")
    time.sleep(0.2) # Wait for 1 second before next reading