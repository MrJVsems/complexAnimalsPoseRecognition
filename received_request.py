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
from src.AIAssistant import ai_assistant
import src.document_recognizer as document_recognizer


app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False
app.config['RESTFUL_JSON'] = {'ensure_ascii': False}
api = Api(app)


class ThreadManager:
    def __init__(self):
        self.threads = {}
        self.stop_events = {}
        self.photo_events = {}

    def start_thread(self, key, body):
        stop_event = threading.Event()
        photo_event = threading.Event()
        thread = threading.Thread(target=va.analyse_video, args=(body, stop_event, photo_event))
        thread.start()

        self.threads[key] = thread
        self.stop_events[key] = stop_event
        self.photo_events[key] = photo_event
        print(f"Запущен поток {key}")

    def stop_thread(self, key):
        if key in self.stop_events:
            self.stop_events[key].set()  # Устанавливаем событие для остановки потока
            self.threads[key].join()  # Ждем завершения потока
            del self.threads[key]  # Удаляем поток из словаря
            del self.stop_events[key]  # Удаляем событие из словаря
            print(f"Поток {key} остановлен.")

    def take_photo(self, key):
        if key in self.photo_events:
            self.photo_events[key].set()  # Устанавливаем событие для остановки потока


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


class QuotePhoto(Resource):
    def post(self, id=0):
        return f"must use POST method", 200

    # {
    #     "dogID": "uuid"
    # }
    def get(self, id=0):
        body = request.get_json()
        manager.take_photo(body["dogID"])

        return f"Успешно", 200

    def put(self, id=0):
        return f"must use POST method", 201

    def delete(self, id=0):
        return f"must use POST method", 200


class QuoteAIAssistant(Resource):
    def post(self, id=0):
        return f"must use POST method", 200

    # {
    #     "dogID": "uuid"
    # }
    def get(self, id=0):
        body = request.get_json()
        question_text = body["question_text"]
        is_employee = body["is_employee"]
        response = ai_assistant(question_text, is_employee)
        answer_text = response.choices[0].message.content
        total_tokens = response.usage.total_tokens

        result = {"answer_text": answer_text, "total_tokens": total_tokens}
        return result, 200

    def put(self, id=0):
        return f"must use POST method", 201

    def delete(self, id=0):
        return f"must use POST method", 200


class QuoteRecognize(Resource):
    def get(self, id=0):
        return f"must use POST method", 200

    def post(self, id=0):

        try:
            file = request.get_json()
            if type(file) != dict:
                return f"POST data must be JSON: object with fields 'file','extension','coordinates'", 201
        except:
            return f"POST data must be JSON: object with fields 'file','extension', 'coordinates'", 201
        result = []

        try:
            data = base64.b64decode(file["file"])
        except:
            result.append({'id_file': file["id_file"], 'error': r"file must be in base64"})

        fhandle, fname = tempfile.mkstemp(suffix='.' + str(file["extension"]), dir=tempfile.gettempdir())

        try:
            with open(fname, 'wb') as f:
                f.write(data)
            os.close(fhandle)
        except:
            os.close(fhandle)
            os.remove(fname)
            result.append({'error': r"error save file"})

        operation_complete = False
        try:
            FileResult = []
            print('list ' + str(1) + ' ' + fname + ' ' + str(datetime.datetime.now()))
            image = cv2.imread(fname)
            coordinates = np.array(file["coordinates"])
            result = document_recognizer.main(image, coordinates)
            operation_complete = True
        except:
            result.append({'error': str(sys.exc_info()[1])})
        os.remove(fname)

        if operation_complete:
            return result, 202
        else:
            return result, 404

    def put(self, id=0):
        return f"must use POST method", 201

    def delete(self, id=0):
        return f"must use POST method", 200


@app.route('/')
def hello():
    return platform


api.add_resource(Quote, "/start_monitoring")
api.add_resource(QuoteStop, "/stop_monitoring")
api.add_resource(QuotePhoto, "/take_photo")
api.add_resource(QuoteAIAssistant, "/ai_help")
api.add_resource(QuoteRecognize, "/recognize", "/recognize/", "/recognize/<int:id>")


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
    # app.run(debug=True)