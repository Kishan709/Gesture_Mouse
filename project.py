import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TF logs

import cv2
import mediapipe as mp
import pyautogui
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Finger tip indices: Thumb, Index, Middle, Ring, Pinky
tip_ids = [4, 8, 12, 16, 20]

# Screen size
screen_width, screen_height = pyautogui.size()

# Smoothing parameters
prev_x, prev_y = 0, 0
smoothening = 3

# Camera size
cam_width, cam_height = 640, 480

cap = cv2.VideoCapture(0)
cap.set(3, cam_width)
cap.set(4, cam_height)

def fingers_up(hand_landmarks):
    fingers = []
    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    # Other fingers 
    for id in range(1,5):
        if hand_landmarks.landmark[tip_ids[id]].y < hand_landmarks.landmark[tip_ids[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

print("Press 'q' or raise only the little finger to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    action_text = "No Action"

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        finger_status = fingers_up(hand_landmarks)
        total_fingers = sum(finger_status)

        # Get index finger tip coordinates
        x_norm = hand_landmarks.landmark[8].x
        y_norm = hand_landmarks.landmark[8].y
        x_screen = screen_width * x_norm
        y_screen = screen_height * y_norm

        # 0. Quit: Only little finger up
        if finger_status[4] == 1 and total_fingers == 1:
            print("Only little finger raised. Exiting program...")
            break

        # 1. Move cursor: Full palm (all 5 fingers up)
        elif total_fingers == 5:
            cx = int(sum([hand_landmarks.landmark[i].x for i in range(21)]) / 21 * screen_width)
            cy = int(sum([hand_landmarks.landmark[i].y for i in range(21)]) / 21 * screen_height)
            curr_x = prev_x + (cx - prev_x) / smoothening
            curr_y = prev_y + (cy - prev_y) / smoothening
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y
            action_text = "Moving Cursor"

        # 2. Left click: Only index finger up
        elif finger_status[1] == 1 and total_fingers == 1:
            pyautogui.click()
            action_text = "Left Click"
            cv2.circle(frame, (int(x_screen * cam_width / screen_width), int(y_screen * cam_height / screen_height)), 20, (0,0,255), -1)
            time.sleep(0.2)

        # 3. Right click: Index + Middle finger up
        elif finger_status[1] == 1 and finger_status[2] == 1 and total_fingers == 2:
            pyautogui.click(button='right')
            action_text = "Right Click"
            cv2.circle(frame, (int(x_screen * cam_width / screen_width), int(y_screen * cam_height / screen_height)), 20, (255,0,0), -1)
            time.sleep(0.2)

        # 4. Scroll: Fist (all fingers down)
        elif total_fingers == 0:
            curr_y = hand_landmarks.landmark[0].y * screen_height
            if prev_y != 0:
                diff = prev_y - curr_y
                if diff > 5:
                    pyautogui.scroll(50)
                    action_text = "Scroll Up"
                elif diff < -5:
                    pyautogui.scroll(-50)
                    action_text = "Scroll Down"
            prev_y = curr_y

        # 5. Double left click: Thumb up
        elif finger_status[0] == 1 and total_fingers == 1:
            pyautogui.click(clicks=2, interval=0.2)
            action_text = "Double Left Click"
            cv2.circle(frame, (int(x_screen * cam_width / screen_width), int(y_screen * cam_height / screen_height)), 20, (0,255,255), -1)
            time.sleep(0.5)

    # Display action text
    cv2.putText(frame, f'Action: {action_text}', (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Mouse Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting program...")
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
