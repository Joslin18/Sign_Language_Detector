# collect_data.py
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

label = input("Enter gesture label: ")  # e.g., 'A', 'B', 'Hello'
data = []

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = [label]
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])
            data.append(landmarks)

    cv2.imshow("Collecting Gesture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save to CSV
df = pd.DataFrame(data)
df.to_csv("gesture_data.csv", mode='a', header=False, index=False)