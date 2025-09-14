import cv2
import mediapipe as mp
import numpy as np
import math
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from comtypes import CLSCTX_ALL

# =======================
# AUDIO SETUP
# =======================
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = interface.QueryInterface(IAudioEndpointVolume)
vol_range = volume.GetVolumeRange()  # (-65.25, 0.0)
min_vol, max_vol = vol_range[0], vol_range[1]

# =======================
# HAND TRACKING SETUP
# =======================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# =======================
# VIDEO CAPTURE
# =======================
cap = cv2.VideoCapture(0)
prev_vol = 0

while True:
    success, img = cap.read()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Collect landmark positions
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = img.shape
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Thumb tip = 4, Index tip = 8
            x1, y1 = lm_list[4]
            x2, y2 = lm_list[8]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Draw line between fingers
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(img, (x1, y1), 8, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (x2, y2), 8, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (cx, cy), 8, (0, 0, 255), cv2.FILLED)

            # Calculate distance between fingers
            length = math.hypot(x2 - x1, y2 - y1)

            # Convert distance to volume range
            vol = np.interp(length, [30, 200], [min_vol, max_vol])
            smooth_vol = np.interp(length, [30, 200], [0, 100])  # For UI

            # Apply volume only if change is significant
            if abs(smooth_vol - prev_vol) > 1:
                volume.SetMasterVolumeLevel(vol, None)
                prev_vol = smooth_vol

            # Volume bar
            vol_bar = np.interp(length, [30, 200], [400, 150])
            cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 2)
            cv2.rectangle(img, (50, int(vol_bar)), (85, 400), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, f'{int(smooth_vol)} %', (40, 430),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

            # Mute gesture (fist)
            if length < 30:
                volume.SetMasterVolumeLevel(min_vol, None)
                cv2.putText(img, "MUTED", (200, 50),
                            cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Gesture Volume Control", img)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
