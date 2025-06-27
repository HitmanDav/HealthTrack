import cv2
import numpy as np
import mediapipe as mp
import asyncio
from .utils import *
from .config import Config


class VideoProcessor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh()
        self.mp_pose = mp.solutions.pose.Pose()
        self.metrics = {
            "Heart Rate": "Calculating...",
            "Posture": "Unknown",
            "Eye Status": "Normal"
        }

    async def process_stream(self, camera_index=0):
        cap = cv2.VideoCapture(camera_index)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Обработка кадра (пульс, осанка, глаза)
            self._measure_pulse(frame)
            self._check_posture(frame)
            self._detect_eye_fatigue(frame)

            # Кодирование в JPEG для WebSocket
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield frame_bytes, self.metrics
            await asyncio.sleep(1 / Config.FPS)

        cap.release()

    async def process_stream(self):
        cap = cv2.VideoCapture(0)
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Обработка кадра
                self._measure_pulse(frame)
                self._check_posture(frame)
                self._detect_eye_fatigue(frame)

                yield frame, self.metrics.copy()
                await asyncio.sleep(0.1)  # Контроль частоты кадров

        finally:
            cap.release()