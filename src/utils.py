import cv2
import numpy as np
WHITE_COLOR = (255, 255, 255)
GREEN_COLOR = (0, 255, 0)


def draw_line(image, p1, p2, color):
    cv2.line(image, p1, p2, color, thickness=2, lineType=cv2.LINE_AA)


def find_person_indicies(scores):
    return [i for i, s in enumerate(scores) if s > 0.9]


def filter_persons(outputs):
    persons = {}
    p_indicies = find_person_indicies(outputs["instances"].scores)
    for x in p_indicies:
        desired_kp = outputs["instances"].pred_keypoints[x][:].to("cpu")
        persons[x] = desired_kp
    return (persons, p_indicies)


def draw_keypoints(output, image, data_line, color=255):

    for x, y in output:
        x = np.round(x.item(), 3)
        y = np.round(y.item(), 3)
        data_line.append((x, y))

        cv2.circle(image, (int(x), int(y)), 3, (0, 0, color), -1)

    return image
