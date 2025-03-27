import threading
from urllib.parse import urlparse, parse_qs
import src.video_analyzer as va
import datetime
import sys
import time
from flask import Flask, request
from flask_restful import Api, Resource
import base64
import cv2
import os
import tempfile
import json
from sys import platform
import numpy as np

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False
app.config['RESTFUL_JSON'] = {'ensure_ascii': False}
api = Api(app)


class ThreadManager:
    def __init__(self):
        self.threads = {}
        self.stop_events = {}

    def start_thread(self, key, body):
        stop_event = threading.Event()
        thread = threading.Thread(target=va.analyse_video, args=(body, stop_event))
        thread.start()

        self.threads[key] = thread
        self.stop_events[key] = stop_event
        print(f"Запущен поток {key}")

    def stop_thread(self, key):
        if key in self.stop_events:
            self.stop_events[key].set()  # Устанавливаем событие для остановки потока
            self.threads[key].join()  # Ждем завершения потока
            del self.threads[key]  # Удаляем поток из словаря
            del self.stop_events[key]  # Удаляем событие из словаря
            print(f"Поток {key} остановлен.")


manager = ThreadManager()

class Quote(Resource):
    def post(self, id=0):
        return f"must use POST method", 200

    # {
    #     "dogID": "uuid",
    #     "durationMonitorngMinutes": 5,
    #     "frequencyMonitoringSeconds": 5,
    #     "cameraPath": "sdfasd",
    #     "humanControl": true
    # }
    def get(self, id=0):
        body = request.get_json()
        try:
            cap = cv2.VideoCapture(body["cameraPath"])
            if not cap.isOpened():
                return str(sys.exc_info()[1]), 403
        except:
            return str(sys.exc_info()[1]), 400

        # Запускаем фоновое задание
        manager.start_thread(body["dogID"], body)

        return f"Успешно", 200

    def put(self, id=0):
        return f"must use POST method", 201

    def delete(self, id=0):
        return f"must use POST method", 200


class QuoteStop(Resource):
    def post(self, id=0):
        return f"must use POST method", 200

    # {
    #     "dogID": "uuid"
    # }
    def get(self, id=0):
        dogID = request.args["dogID"]
        manager.stop_thread(dogID)

        return f"Успешно", 200

    def put(self, id=0):
        return f"must use POST method", 201

    def delete(self, id=0):
        return f"must use POST method", 200


@app.route('/')
def hello():
    return platform


api.add_resource(Quote, "/start_monitoring")
api.add_resource(QuoteStop, "/stop_monitoring")


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
    # app.run(debug=True)