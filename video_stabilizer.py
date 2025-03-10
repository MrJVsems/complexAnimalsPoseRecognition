import cv2
import numpy as np
import imutils

# Захват видео
cap = cv2.VideoCapture("D:/dataset_animals_action/alone_animal_video_filtered/LCNXSUDX.mp4")
ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

# Создаём объект для вычисления оптического потока
optical_flow = cv2.cuda.calcOpticalFlowPyrLK()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Преобразуем текущий кадр в серый для вычисления потока
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flow = optical_flow.calc(prev_gray, gray, None)

    # Вычисляем смещение камеры (среднее движение всех пикселей)
    mean_flow = np.mean(flow, axis=(0, 1))

    # Корректируем положение кадра (сдвигаем изображение обратно)
    h, w = frame.shape[:2]
    M = np.array([[1, 0, -mean_flow[0]], [0, 1, -mean_flow[1]]], dtype=np.float32)
    stabilized_frame = cv2.warpAffine(frame, M, (w, h))

    cv2.imshow("Stabilized Video", stabilized_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    prev_gray = gray.copy()

cap.release()
cv2.destroyAllWindows()