import threading
import torch
from torchvision import transforms
import time
from utilss.datasets import letterbox
from utilss.general import non_max_suppression_kpt
from utilss.plots import output_to_keypoint, plot_skeleton_kpts
import argparse
import cv2
import numpy as np
import csv
from data_lists import train_data, test_data, dog_pose_train_data
from ultralytics import YOLO
from openpyxl import load_workbook
import keyboard
from queue import Queue
from scipy.interpolate import interp1d

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)


def load_model():
    # Load a model
    model = YOLO("dogs_pose_100_epoch.pt")  # load a pretrained model (recommended for training)

    # Put in inference mode
    model.float().eval()

    return model


def listen_keys():
    while True:
        keyboard.wait("r")  # Ждёт нажатия "q"
        if not queue.empty():
            param = queue.get()  # Берём актуальное значение из очереди
            print(param + " Удалить")

def listen_keys_s():
    while True:
        keyboard.wait("s")  # Ждёт нажатия "q"
        if not queue.empty():
            param = queue.get()  # Берём актуальное значение из очереди
            print(param + " хорошо")


def run_inference(image):
    # Resize and pad image
    image = letterbox(image, 960, stride=64, auto=True)[0]  # shape: (567, 960, 3)
    # Apply transforms
    image = transforms.ToTensor()(image)  # torch.Size([3, 567, 960])
    if torch.cuda.is_available():
        image = image.half().to(device)
    # Turn image into batch
    image = image.unsqueeze(0)  # torch.Size([1, 3, 567, 960])

    with torch.no_grad():
        output = model(image, device="cuda", conf=0.25, iou=0.65, verbose=False)[0].keypoints.xy[0]

    return output, image


def draw_keypoints(output, image, data_line):
    ret_kps = []

    nimg = image[0].permute(1, 2, 0) * 255
    nimg = nimg.cpu().numpy().astype(np.uint8)
    nimg = cv2.cvtColor(nimg, cv2.COLOR_RGB2BGR)
    #print("#################")

    # Нормализую по центру тела, для того чтобы движения камеры не сильно мешали

    for x, y in output:
        x_coord = np.round(x.item(), 3)
        y_coord = np.round(y.item(), 3)

        cv2.circle(nimg, (int(x_coord), int(y_coord)), 3, (0, 0, 255), -1)  # Красные точки
        data_line.append(x_coord)
        data_line.append(y_coord)

    return nimg


def interpolate_and_pad_keypoints(keypoints):

    keypoints = keypoints.reshape(len(keypoints), 24, 2)
    n_frames, n_points, _ = keypoints.shape  # Размерность (кадры, точки, (x, y))

    for i in range(n_points):  # Проходим по каждой из 24 точек
        valid_mask = ~np.isnan(keypoints[:, i, 0]) & ~np.isnan(keypoints[:, i, 1])  # Только когда известны оба (x, y)
        valid_indices = np.where(valid_mask)[0]  # Индексы известных значений
        valid_values = keypoints[valid_mask, i, :]  # Координаты (x, y)

        if valid_values.shape[0] > 1:  # Должно быть хотя бы 2 точки
            interp_func = interp1d(
                valid_indices,
                valid_values,
                kind='cubic' if valid_values.shape[0] > 3 else 'linear',  # Выбираем метод интерполяции
                axis=0,  # Интерполируем сразу по (x, y)
                fill_value="extrapolate"
            )
            missing_indices = np.where(~valid_mask)[0]  # Только пропущенные значения
            keypoints[missing_indices, i, :] = interp_func(missing_indices)  # Заполняем только NaN

    keypoints[keypoints < 0] = 0  # Обнуляем отрицательные значения
    keypoints = keypoints.reshape(n_frames, 48)  # Возвращаем обратно в (N, 48)

    return keypoints


model = load_model()

# Запускаем поток для прослушивания клавиш
thread = threading.Thread(target=listen_keys, daemon=True)
thread.start()

thread1 = threading.Thread(target=listen_keys_s, daemon=True)
thread1.start()

queue = Queue()

def pose_estimation_video(data_path, markup):

    wb = load_workbook("test_data.xlsx")
    ws = wb.active

    csvname = 'X_dog_test.txt'  # str(vid_counter) + 'vid_data_test.csv'
    csvnameY = 'Y_dog_test.txt'

    for row in ws.iter_rows(values_only=True):
        video_name = row[0]
        if not queue.empty():
            param = queue.get()
        queue.put(video_name)
        vid_path = data_path + video_name + ".mp4"
        #print(vid_path)

        cap = cv2.VideoCapture(vid_path)

        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        vid_fps = cap.get(cv2.CAP_PROP_FPS)

        fps_debt = ((frame_count - 1) // vid_fps + 1) * vid_fps - frame_count
        fps_step = 0
        if fps_debt != 0:
            fps_step = frame_count // fps_debt
        fps_time = 0
        frame_n = 0

        video_data_line = []

        # Cycle for each frame of video
        while cap.isOpened():
            (ret, frame) = cap.read()

            # if queue.empty():
            #     break

            if ret:
                frame_number = frame_n / vid_fps
                frame_n += 1
                data_line = []

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                output, frame = run_inference(frame)
                frame = draw_keypoints(output, frame, data_line)

                # Getting dog coordinates
                # out.write(frame)
                cv2.putText(frame, f"FPS: {(1.0 / (time.time() - fps_time))} name: {video_name}",
                            (10, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 0), 2)
                frame = cv2.resize(frame, (int(cap.get(3)), int(cap.get(4))))

                cv2.imshow('Pose estimation', frame)
                fps_time = time.time()

                # Магическое число 30, что это?
                # data_line[2] = "none"

                if frame_n < frame_count + 1:
                    if len(data_line) == 48:
                        video_data_line.append(np.array(data_line))
                    else:
                        video_data_line.append(np.array([0] * 48))

                if fps_debt > 0 and (frame_n) % fps_step == 0:
                    fps_debt -= 1
                    video_data_line.append(np.array([0] * 48))

            else:
                break

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

        # while True:
        #     if queue.empty():
        #         break
        #
        # if queue.empty():
        #     continue

        blocks = int(len(video_data_line) / 24)
        video_data_line = np.array(video_data_line)
        X_ = np.split(video_data_line, blocks)

        indexes_to_del = []
        for i in range(len(X_)):
            count = sum(1 for sub_arr in X_[i] if len(sub_arr))
            if count < 11:
                indexes_to_del.append(i)
        if len(indexes_to_del):
            X_ = np.delete(X_, indexes_to_del, axis=0)

        for blocks in X_:

            # interpolated_blocks = interpolate_and_pad_keypoints(blocks)
            for elem in blocks:
                with open(csvname, 'a', newline='') as csvfile:
                     spamwriter = csv.writer(csvfile, delimiter=',')
                     spamwriter.writerow(elem)

                with open(csvnameY, 'a', newline='') as csvfileY:
                     spamwriter = csv.writer(csvfileY, delimiter=',')
                     spamwriter.writerow([row[1] if len(elem) else 4])

        cap.release()
        cv2.destroyAllWindows()


data_path_ = "D:/dataset_animals_action/alone_animal_video_filtered/"
pose_estimation_video(data_path_, dog_pose_train_data)
