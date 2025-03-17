import threading

import src.video_analyzer as va
import datetime
import sys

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


class Quote(Resource):
    def get(self, id=0):
        return f"must use POST method", 200

    # {
    #     "dogID": "uuid",
    #     "durationMonitorngMinutes": 5,
    #     "frequencyMonitoringSeconds": 5,
    #     "cameraPath": "sdfasd",
    #     "humanControl": true
    # }
    def post(self, id=0):
        body = request.get_json()
        try:
            cap = cv2.VideoCapture(body["cameraPath"])
            if not cap.isOpened():
                return str(sys.exc_info()[1]), 403
        except:
            return str(sys.exc_info()[1]), 400

            # Запускаем фоновое задание
        thread = threading.Thread(target=va.analyse_video,
                                  args=[body],
                                  daemon=False)
        thread.start()


    def put(self, id=0):
        return f"must use POST method", 201

    def delete(self, id=0):
        return f"must use POST method", 200


@app.route('/')
def hello():
    return platform


api.add_resource(Quote, "/start_monitoring")
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
    # app.run(debug=True)