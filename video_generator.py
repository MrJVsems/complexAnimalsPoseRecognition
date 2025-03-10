import cv2
from openpyxl import load_workbook
import pandas as pd
from sklearn.model_selection import train_test_split


def transform_video(data_path):
    wb = load_workbook("Final_Alone_Action_Video.xlsx")
    ws = wb.active

    number = 0
    for row in ws.iter_rows(values_only=True):

        number += 1
        if number == 1:
            continue

        video_name = row[0]
        vid_path = data_path + video_name + ".mp4"
        output_video = video_name + ".mp4"

        cap = cv2.VideoCapture(vid_path)
        vid_fps = cap.get(cv2.CAP_PROP_FPS)
        print(vid_fps)
        continue

        # Устанавливаем новые параметры
        new_width = 640
        new_height = 360
        new_fps = 24

        # Создаем объект для записи видео с новыми параметрами
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Кодек для .mp4
        out = cv2.VideoWriter(output_video, fourcc, new_fps, (new_width, new_height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Изменяем разрешение кадра
            frame_resized = cv2.resize(frame, (new_width, new_height))

            # Записываем измененный кадр в выходной файл
            out.write(frame_resized)

        # Освобождаем ресурсы
        cap.release()
        out.release()
        cv2.destroyAllWindows()

def flip_video(data_path, flip_horizontal=True, flip_vertical=False):

    wb = load_workbook("bad_videos.xlsx")
    ws = wb.active

    for row in ws.iter_rows(values_only=True):

        video_name = row[0]
        vid_path = data_path + video_name + ".mp4"
        output_video = data_path + video_name + "_flipped" + ".mp4"

        cap = cv2.VideoCapture(vid_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Применение отражения
            if flip_horizontal and flip_vertical:
                frame = cv2.flip(frame, -1)  # Отражение по обоим осям
            elif flip_horizontal:
                frame = cv2.flip(frame, 1)  # Горизонтальное отражение
            elif flip_vertical:
                frame = cv2.flip(frame, 0)  # Вертикальное отражение

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()


def split_data():
    file_path = "Final_Alone_Action_Video.xlsx"  # Укажи путь к файлу
    df = pd.read_excel(file_path)

    y = df.iloc[:, 1]
    # Разбиваем на train (80%) и test (20%)
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=y, random_state=42)

    # Сохраняем в два отдельных файла
    train_df.to_excel("train_data.xlsx", index=False)
    test_df.to_excel("test_data.xlsx", index=False)

    print("Файлы train_data.xlsx и test_data.xlsx созданы!")


data_path_ = "D:/dataset_animals_action/alone_animal_video_filtered/"
#flip_video(data_path_)
transform_video(data_path_)
#split_data()