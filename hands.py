import cv2
import mediapipe as mp

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')
    exit()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode = False,
    max_num_hands = 8,
    min_detection_confidence = 0.3,
    min_tracking_confidence = 0.3
)

mp_draw = mp.solutions.drawing_utils

while True:
    ret, frame = cap.read()
    if not ret:
        print('Кадр жок')
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for i in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, i, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Frame with hands: ', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()