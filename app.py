import math

import cv2
import numpy as np
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

from HandTrackingModule import HandDetector

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
MIN_LENGTH = 50    # fingers this close (in pixels) = volume 0%
MAX_LENGTH = 250   # fingers this far apart (in pixels) = volume 100%


# ---------------------------------------------------------------
# Get control of the computer's speaker volume (Windows only)
# ---------------------------------------------------------------
def get_volume_controller():
    """Returns the volume controller, or None if it cannot be reached."""
    try:
        speakers = AudioUtilities.GetSpeakers()
        if hasattr(speakers, "EndpointVolume"):
            # Newer pycaw versions
            return speakers.EndpointVolume
        # Older pycaw versions
        interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return interface.QueryInterface(IAudioEndpointVolume)
    except Exception as e:
        print(f"Could not reach the speakers ({e}).")
        print("Running in display-only mode: the screen will react, but the volume will not change.")
        return None


volume = get_volume_controller()

# ---------------------------------------------------------------
# Start the camera
# ---------------------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

if not cap.isOpened():
    print("Cannot open the webcam. Close Zoom / Meet / other camera apps, or try VideoCapture(1).")
    raise SystemExit

# One hand is enough for this project
detector = HandDetector(maxHands=1, detectionCon=0.7, trackCon=0.7)

volBar = 400   # height of the green bar on screen
volPer = 0     # volume in percent

try:
    while True:
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)                         # mirror view, like a selfie
        img = detector.findHands(img)                  # find the hand and draw it
        lmList = detector.findPosition(img, draw=False)  # the 21 points of the hand

        if len(lmList) > 8:
            x1, y1 = lmList[4][1], lmList[4][2]   # thumb tip (point 4)
            x2, y2 = lmList[8][1], lmList[8][2]   # index finger tip (point 8)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Draw the two fingertips and the line between them
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 15, (255, 0, 255), cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

            # How far apart are the fingers?
            length = math.hypot(x2 - x1, y2 - y1)

            # Turn the distance into a percentage and a bar height
            volBar = np.interp(length, [MIN_LENGTH, MAX_LENGTH], [400, 150])
            volPer = np.interp(length, [MIN_LENGTH, MAX_LENGTH], [0, 100])
            volPer = 5 * round(volPer / 5)  # steps of 5%, so the volume does not shake

            # Set the real computer volume (0.0 = silent, 1.0 = full)
            if volume is not None:
                volume.SetMasterVolumeLevelScalar(float(volPer) / 100, None)

            # Fingers almost touching: turn the middle dot green
            if length < 40:
                cv2.circle(img, (cx, cy), 15, (0, 255, 0), cv2.FILLED)

        # Volume bar on the left side (always shown)
        cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
        cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, f"{int(volPer)}%", (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

        cv2.imshow("Hand Tracking", img)

        if cv2.waitKey(5) & 0xFF == 27:  # press Esc to quit
            break
finally:
    cap.release()
    cv2.destroyAllWindows()