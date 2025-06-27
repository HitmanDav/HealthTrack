import os
import cv2
from pathlib import Path


class Config:
    # Настройки камеры
    CAMERA_INDEX = 0
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 30

    # Параметры rPPG (анализ пульса)
    PPG_WINDOW_SIZE = 150  # 5 секунд при 30 FPS
    PPG_FILTER_LOW = 0.8  # 48 BPM
    PPG_FILTER_HIGH = 3.5  # 210 BPM

    # Параметры осанки
    POSTURE_SHOULDER_THRESHOLD = 0.1
    POSTURE_HEAD_TILT_THRESHOLD = 0.05
    POSTURE_CHEST_SLOPE_THRESHOLD = 0.2
    POSTURE_SMOOTHING_WINDOW = 10

    # Параметры глаз
    EYE_AR_THRESHOLD = 0.22
    EYE_AR_CONSEC_FRAMES = 3
    BLINK_ALERT_TIME = 6.0
    ADAPTIVE_EAR_THRESHOLD = True

    # Параметры дыхания
    RESPIRATION_RATE_WINDOW = 90  # 3 секунды при 30 FPS
    RESPIRATION_MIN = 6
    RESPIRATION_MAX = 40
    RESPIRATION_NORMAL_MIN = 12
    RESPIRATION_NORMAL_MAX = 20
    RESPIRATION_PEAK_HEIGHT = 0.5

    # Настройки анализа эмоций
    EMOTION_CONFIDENCE_THRESHOLD = 0.55
    EMOTION_UPDATE_INTERVAL = 1.5
    MOUTH_OPEN_THRESHOLD = 0.04
    BROW_RAISE_THRESHOLD = 0.3

    # Параметры калибровки
    CALIBRATION_DURATION = 15  # Длительность калибровки в секундах
    BASELINE_EAR_FACTOR = 0.8  # Коэффициент для базового порога EAR (80% от среднего)
    ADAPTIVE_EAR_SMOOTHING = 0.1  # Коэффициент сглаживания для адаптивного порога

    # Физиологические пределы
    MIN_HUMAN_HEART_RATE = 40
    MAX_HUMAN_HEART_RATE = 180
    MIN_RESPIRATION_RATE = 6
    MAX_RESPIRATION_RATE = 40
    MIN_BLINK_RATE = 5
    MAX_BLINK_RATE = 40
    MIN_COGNITIVE_LOAD = 0
    MAX_COGNITIVE_LOAD = 100

    # Минимальное время для анализа (секунд)
    MIN_ANALYSIS_TIME = 30

    # Пути к моделям
    HAARCASCADE_PATH = str(
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )

    # Цвета
    ALERT_COLOR = (0, 0, 255)
    NORMAL_COLOR = (0, 255, 0)

    # WebSocket
    WEBSOCKET_MAX_FPS = 5
    WEBSOCKET_JPEG_QUALITY = 70

    # Параметры качества кадра
    BLUR_THRESHOLD = 30
    MIN_BRIGHTNESS = 20
    MAX_BRIGHTNESS = 230

    @staticmethod
    def validate_metric(value, metric_name):
        """Проверка значений на физиологическую реалистичность"""
        if metric_name == "Heart Rate":
            return max(Config.MIN_HUMAN_HEART_RATE, min(value, Config.MAX_HUMAN_HEART_RATE))
        elif metric_name == "Respiration Rate":
            return max(Config.MIN_RESPIRATION_RATE, min(value, Config.MAX_RESPIRATION_RATE))
        elif metric_name == "Blink Rate":
            return max(Config.MIN_BLINK_RATE, min(value, Config.MAX_BLINK_RATE))
        elif metric_name == "Stress":
            return max(0, min(100, value))
        elif metric_name == "Cognitive Load":
            return max(Config.MIN_COGNITIVE_LOAD, min(value, Config.MAX_COGNITIVE_LOAD))
        elif metric_name == "Fatigue Index":
            return max(0, min(100, value))
        return value
