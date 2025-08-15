import base64
import datetime

import cv2
import ntpath
import numpy as np
import requests
from torchvision import transforms
from ultralytics import YOLO
from utilss.datasets import letterbox
from src.utils import draw_keypoints
from src.lstm import ActionClassificationLSTM
import time
from openpyxl import load_workbook
import torch
import torch.nn.functional as F
import datetime
import threading


# analyse the video
def analyse_video(body, stop_event, photo_event):

    success = False
    error_text = ""

    LABELS = {
        0: "STANDING",
        1: "WALKING",
        2: "SITTING",
        3: "LYING",
        4: "NONE"}

    # how many frames to skip while inferencing
    # configuring a higher value will result in better FPS (frames per rate), but accuracy might get impacted
    SKIP_FRAME_COUNT = 0

    model_animal = load_model_animal()
    model_human = load_model_human()

    # Load pretrained LSTM model from checkpoint file
    lstm_classifier = ActionClassificationLSTM.load_from_checkpoint(
        "C:/Users/semen/PycharmProjects/ComplexAnimalsPoseRecognition/src/lightning_logs/version_51/checkpoints/epoch=80-step=324.ckpt")
    lstm_classifier.eval()

    # Параметры анализа видео из запрос 1С
    end_time = datetime.datetime.now() + datetime.timedelta(minutes=body["durationMonitorngMinutes"])

    # open the video
    cap = cv2.VideoCapture(body["cameraPath"])
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # total number of frames in the video
    tot_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    counter = 0
    fps_time = 0

    # buffer to keep the output of detectron2 pose estimation
    buffer_window = []
    # start time
    start = time.time()
    label = None
    response_list = []
    human_founded = False

    current_time = datetime.datetime.now()
    # iterate through the video

    try:
        while cap.isOpened() and datetime.datetime.now() < end_time and not stop_event.is_set():
            # read the frame
            (ret, frame) = cap.read()
            # return if end of the video
            if ret == False:
                break

            # make a copy of the frame
            img = frame.copy()

            if (counter % (SKIP_FRAME_COUNT+1) == 0):
                # predict pose estimation on the frame
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                outputs_animal, frame = run_inference(model_animal, frame)
                outputs_human = []
                if not human_founded and body["humanControl"]:
                    outputs_human, frame = run_inference(model_human, frame, False)

                # filter the outputs with a good confidence score
                if len(outputs_animal) >= 1:
                    # pick only pose estimation results of the first person.
                    # actually, we expect only one person to be present in the video.
                    # draw the body joints on the person body
                    dataline = []

                    frame = frame[0].permute(1, 2, 0) * 255
                    frame = frame.cpu().numpy().astype(np.uint8)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    frame = draw_keypoints(outputs_animal, frame, dataline)

                    # нарисуем человека
                    if any(box.cls == 0 for box in outputs_human) and not human_founded:
                        human_founded = True

                    # input feature array for lstm
                    features = []
                    # add pose estimate results to the feature array
                    for i, row in enumerate(dataline):
                        features.append(row[0])
                        features.append(row[1])

                    # append the feature array into the buffer
                    # not that max buffer size is 32 and buffer_window operates in a sliding window fashion
                    if len(buffer_window) < 24:
                        buffer_window.append(features)
                    else:
                        # convert input to tensor
                        model_input = torch.Tensor(np.array(buffer_window, dtype=np.float32))
                        # add extra dimension
                        model_input = torch.unsqueeze(model_input, dim=0)
                        # predict the action class using lstm
                        y_pred = lstm_classifier(model_input)
                        prob = F.softmax(y_pred, dim=1)
                        # get the index of the max probability
                        pred_index = prob.data.max(dim=1)[1]
                        # pop the first value from buffer_window and add the new entry in FIFO fashion, to have a sliding window of size 32.
                        buffer_window.pop(0)
                        buffer_window.append(features)
                        label = LABELS[pred_index.numpy()[0]]
                        # print("Label detected ", label)
                else:
                    frame = frame[0].permute(1, 2, 0) * 255
                    frame = frame.cpu().numpy().astype(np.uint8)
                    label = None

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

            # add predicted label into the frame
            if label is not None:
                # cv2.putText(frame, 'Action: {}'.format(label),
                #            (int(width-400), height-50), cv2.FONT_HERSHEY_COMPLEX, 0.9, (102, 255, 255), 2)
                cv2.putText(frame,
                            'Action: {}'.format(label),
                            (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 2)

                cv2.putText(frame, "FPS: {}".format((1.0 / (time.time() - fps_time))),
                            (10, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 2)

            # increment counter
            counter += 1
            print((time.time() - fps_time) * 1000)
            print(1.0 / (time.time() - fps_time))

            response_list.append(label)

            if photo_event.is_set():
                photo_event.clear()
                # Запускаем фоновое задание
                thread = threading.Thread(target=send_photo,
                                          args=(response_list.copy(), body["dogID"], frame),
                                          daemon=False)
                thread.start()

                response_list.clear()

            if datetime.datetime.now() > current_time + datetime.timedelta(seconds=body["frequencyMonitoringSeconds"]):

                current_time = datetime.datetime.now()

                # Запускаем фоновое задание
                thread = threading.Thread(target=send_post_request,
                                          args=(response_list.copy(), human_founded, body["dogID"]),
                                          daemon=False)
                thread.start()

                response_list.clear()
                human_founded = False

            # write the frame into the result video
            # vid_writer.write(img)

            frame = cv2.resize(frame, (640, 360))
            cv2.imshow('Pose estimation', frame)
            fps_time = time.time()
            # compute the completion percentage
            percentage = int(counter*100/tot_frames)
            # return the completion percentage
            # yield "data:" + str(percentage) + "\n\n"
        cap.release()

        if datetime.datetime.now() >= end_time:
            success = True
    except Exception as e:
        error_text = e

    send_result_message(success, error_text, body["dogID"])


def send_post_request(action_list, human_founded, dogID):

    moda = max(set(action_list), key=action_list.count)
    response_dict = {"animal_action": moda,
                     "human_founded": human_founded,
                     "dogID": dogID}

    response = requests.post('http://AdminHTTP:1@localhost/PedigreeDogKennel/hs/animal_action_recognition/v1/', json=response_dict)
    print(response)


def send_result_message(success, error_text, dogID):

    response_dict = {"dogID": dogID,
                     "success": success,
                     "error_text": error_text}

    response = requests.post('http://AdminHTTP:1@localhost/PedigreeDogKennel/hs/animal_action_recognition/results/',
                             json=response_dict)
    print(response)

def send_photo(action_list, dogID, frame):

    moda = max(set(action_list), key=action_list.count)

    _, buffer = cv2.imencode('.jpg', frame)

    # Преобразуем в base64
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    response_dict = {"animal_action": moda,
                     "dogID": dogID,
                     "photo": img_base64}

    response = requests.post('http://AdminHTTP:1@localhost/PedigreeDogKennel/hs/animal_action_recognition/photo/',
                             json=response_dict)
    print(response)

def stream_video(video_path):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    print("fps ", fps)
    print("width height", width, height)
    tot_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("tot_frames", tot_frames)
    while cap.isOpened():
        ret, frame = cap.read()
        if ret == False:
            break
        out_frame = cv2.imencode('.jpg', frame)[1].tobytes()
        result = (b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' +
                  out_frame + b'\r\n')
        yield result
    print("finished video streaming")


def load_model_animal():

    model = YOLO("C:/Users/semen/PycharmProjects/ComplexAnimalsPoseRecognition/dogs_pose_100_epoch.pt")

    # Put in inference mode
    model.float().eval()
    return model


def load_model_human():

    model = YOLO(r"C:\Users\semen\PycharmProjects\ComplexAnimalsPoseRecognition\yolo11n.pt")

    # Put in inference mode
    model.float().eval()
    return model


def run_inference(model, image, make_resize=True):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if make_resize:
        # Resize and pad image
        image = letterbox(image, 960, stride=64, auto=True)[0]  # shape: (576, 960, 3)
        # Apply transforms
        image = transforms.ToTensor()(image)  # torch.Size([3, 567, 960])
        if torch.cuda.is_available():
            image = image.half().to(device)
        # Turn image into batch
        image = image.unsqueeze(0)  # torch.Size([1, 3, 567, 960])

    with torch.no_grad():
        if make_resize:
            output = model(image, device="cuda", conf=0.15, iou=0.65, verbose=False)[0].keypoints.xy[0]
        else:
            output = model(image, device="cuda", conf=0.15, iou=0.65, verbose=False)[0].boxes

    return output, image

# wb = load_workbook(r"C:\Users\semen\PycharmProjects\ComplexAnimalsPoseRecognition\test_data.xlsx")
# ws = wb.active
#
# data_path = "D:/dataset_animals_action/alone_animal_video_filtered/"
# # for row in ws.iter_rows(values_only=True):
# #     video_name = row[0]
# #     vid_path = data_path + video_name + ".mp4"
#
# analyse_video(model_animal, model_human, lstm_classifier, r"C:\Users\semen\Downloads\7754094873269.mp4")
