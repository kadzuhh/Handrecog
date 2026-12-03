import os
import cv2
import datetime, time
from ultralytics import YOLO


model = YOLO("yolo11n.pt")

save_dir = 'image'
os.makedirs(save_dir, exist_ok=True)

counter = 0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Камера жок')
    exit()

clasess = ['person', 'cell phone']

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print(frame_width)
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(frame_height)
frame_fps = float(cap.get(cv2.CAP_PROP_FPS))
print(frame_fps)

if frame_fps == 0:
    frame_fps = 30.0



fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('test_video.mp4', fourcc, frame_fps, (frame_width, frame_height))

filter_option = "Оригинал"

print("Камера включена")
print("Нажми:")
print("1 - Оригинал")
print("2 - Ч/Б")
print("3 - Размытие")
print("4 - Контур")
print("s - Снимок экрана")
print("q - Выход")

while True:
    start_fps = time.time()

    ret, frame = cap.read()


    if not ret:
        print('кадр жок')
        break

    results = model(frame, stream=True, conf=0.5)


    for i in results:
        for k in i.boxes:
            x, y, w, h = map(int, k.xyxy[0])

            conf = float(k.conf[0])
            cls = int(k.cls[0])
            label = model.names[cls]

            if label not in clasess:
                continue
            cv2.rectangle(frame, (x, y), (w, h), (255, 0, 255), 2)

            cv2.putText(frame, f"{label}, {round(conf * 100, 2)}", (x, y - 15),
                        cv2.FONT_ITALIC, 1.3, (255, 0, 255), 1)


    date = datetime.datetime.now().strftime('%d.%m.%Y %H:%M:%S')
    cv2.putText(frame, f'Time:{date}', (11, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 155, 4), 1)
    cv2.putText(frame, 'II 19', (290, 35),
                cv2.FONT_ITALIC, 1, (140, 98, 45), 1, cv2.LINE_AA)
    cv2.putText(frame, 'Islam', (500, 445),
                cv2.FONT_ITALIC, 1.5, (0, 0, 0), 1, cv2.LINE_AA)
    end_fps = time.time()
    fps = 1.0 / (end_fps - start_fps)
    cv2.putText(frame, f'FPS:{round(fps, 1)}', (15, 70), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 255), 1)


    if filter_option == "Ч/Б":
        filter_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        filter_frame = cv2.cvtColor(filter_frame, cv2.COLOR_GRAY2BGR)

    elif filter_option == "Размытие":
        filter_frame = cv2.GaussianBlur(frame, (55, 55), 0)

    elif filter_option == "Контур":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 100)
        filter_frame = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


    else:
        filter_frame = frame

    cv2.imshow('Video', filter_frame)
    out.write(frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('1'):
        filter_option = 'Оригинал'
    elif key == ord('2'):
        filter_option = 'Ч/Б'

    elif key == ord('3'):
        filter_option = "Размытие"


    elif key == ord('4'):
        filter_option = "Контур"

    elif key == ord('s'):
        image_name = f'{save_dir}/photo_{counter}.jpg'
        cv2.imwrite(image_name, frame,)
        counter += 1
        print(f'Картинка номер {counter}')

        cv2.putText(frame, 'Saved', (150, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.imshow('S for take photo', frame)
        cv2.waitKey(30)


cap.release()
out.release()
cv2.destroyAllWindows()


