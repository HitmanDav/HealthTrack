import os
import json
import asyncio
import cv2
import numpy as np
import mediapipe as mp
from channels.generic.websocket import AsyncWebsocketConsumer
from .config import Config
import time
from .utils import *
import pickle
from sklearn.preprocessing import StandardScaler
from django.conf import settings
import logging

logger = logging.getLogger(__name__)


class VideoConsumer(AsyncWebsocketConsumer):
    def __init__(self):
        super().__init__()
        # Инициализация MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_pose = mp.solutions.pose.Pose(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        # Загрузка моделей эмоций
        self.emotion_model = None
        self.emotion_scaler = None
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        self.load_emotion_models()

        # История для сглаживания
        self.emotion_history = []
        self.emotion_window_size = 5
        self.last_emotion_update = time.time()

        # Инициализация всех необходимых переменных
        self.adaptive_ear_threshold = None
        self.posture_history = []
        self.eye_movement_count = 0
        self.last_eye_position = None
        self.ppg_history = []
        self.respiration_history = []
        self.cog_start_time = time.time()
        self.start_time = time.time()
        self.last_blink_time = time.time()
        self.blink_count = 0
        self.blink_start_time = time.time()
        self.last_ear = None
        self.eye_closed = False
        self.eye_close_counter = 0
        self.frame_count = 0
        self.prev_gray = None
        self.respiration_roi = None

        # Calibration variables
        self.user_baseline = {}
        self.calibration_complete = False
        self.calibration_start = None

        # Expected calculation durations in seconds for each metric
        self.metric_durations = {
            "Heart Rate": 10,
            "Posture": 5,
            "Eye Status": 3,
            "Respiration Rate": 10,
            "Stress": 30,
            "Fatigue Index": 30,
            "Blink Rate": 10,
            "Emotional Balance": 15,
            "Cognitive Load": 30,
            "Shoulder Balance": 5
        }

        # Счетчики и состояния
        self.metrics = {
            "Heart Rate": "Расчет...",
            "Posture": "Анализ...",
            "Eye Status": "Норма",
            "Respiration Rate": "Расчет...",
            "Stress": "Расчет...",
            "Fatigue Index": "Расчет...",
            "Blink Rate": "Расчет...",
            "Emotional Balance": "Анализ...",
            "Cognitive Load": "Анализ...",
            "Shoulder Balance": "Анализ..."
        }

    def calibrate_user(self, frame):
        """Perform user calibration to establish baseline metrics."""
        try:
            # Start calibration if not started
            if self.calibration_start is None:
                self.calibration_start = time.time()
                logger.info("Starting user calibration")

            elapsed = time.time() - self.calibration_start

            # Collect data for 10 seconds
            if elapsed < Config.CALIBRATION_DURATION:
                # Collect baseline EAR during calibration
                current_ear = self.calculate_baseline_ear(frame)
                if 'ear' not in self.user_baseline:
                    self.user_baseline['ear'] = []
                self.user_baseline['ear'].append(current_ear)
                self.metrics["Status"] = f"Calibrating... {int(Config.CALIBRATION_DURATION - elapsed)}s"
                logger.info(f"Calibration: {int(Config.CALIBRATION_DURATION - elapsed)}s left")
            else:
                # Finalize calibration
                self.adaptive_ear_threshold = np.median(self.user_baseline['ear']) * Config.BASELINE_EAR_FACTOR
                logger.info(f"User calibration complete. Adaptive EAR threshold: {self.adaptive_ear_threshold}")
                self.calibration_complete = True
                # Remove temporary status
                if "Status" in self.metrics:
                    del self.metrics["Status"]
        except Exception as e:
            logger.error(f"Calibration error: {e}")

    def calculate_baseline_ear(self, frame):
        """Calculate baseline eye aspect ratio (EAR) from the frame."""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_face_mesh.process(rgb_frame)
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                left_eye_indices = [33, 160, 158, 133, 153, 144]
                right_eye_indices = [362, 385, 387, 263, 373, 380]
                h, w = frame.shape[:2]
                left_eye_points = np.array([(
                    face_landmarks.landmark[idx].x * w,
                    face_landmarks.landmark[idx].y * h)
                    for idx in left_eye_indices
                ])
                right_eye_points = np.array([(
                    face_landmarks.landmark[idx].x * w,
                    face_landmarks.landmark[idx].y * h)
                    for idx in right_eye_indices
                ])
                left_ear = eye_aspect_ratio(left_eye_points)
                right_ear = eye_aspect_ratio(right_eye_points)
                return (left_ear + right_ear) / 2.0
            else:
                return Config.EYE_AR_THRESHOLD
        except Exception as e:
            logger.error(f"Baseline EAR calculation error: {e}")
            return Config.EYE_AR_THRESHOLD

    def load_emotion_models(self):
        """Загрузка моделей для анализа эмоций"""
        try:
            models_dir = os.path.join(settings.BASE_DIR, 'monitor', 'models')
            model_path = os.path.join(models_dir, 'emotion_model.pkl')
            scaler_path = os.path.join(models_dir, 'emotion_scaler.pkl')

            if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                raise FileNotFoundError("Model files not found")

            with open(model_path, 'rb') as f:
                self.emotion_model = pickle.load(f)
            with open(scaler_path, 'rb') as f:
                self.emotion_scaler = pickle.load(f)

            logger.info("Emotion models loaded successfully")
        except Exception as e:
            logger.error(f"Error loading emotion models: {str(e)}")

    async def connect(self):
        await self.accept()

    async def disconnect(self, close_code):
        self.mp_face_mesh.close()
        self.mp_pose.close()

    async def receive(self, text_data=None, bytes_data=None):
        try:
            if bytes_data:
                frame = self.bytes_to_frame(bytes_data)

                # Calibration on first run
                if not self.calibration_complete:
                    self.calibrate_user(frame)
                    await self.send(text_data=json.dumps(self.metrics))
                    return

                self.process_frame(frame)

                await self.send(text_data=json.dumps(self.metrics))
        except Exception as e:
            logger.error(f"Error in receive: {str(e)}")
            await self.send(text_data=json.dumps({"error": str(e)}))

    def bytes_to_frame(self, bytes_data):
        nparr = np.frombuffer(bytes_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return cv2.resize(frame, (Config.FRAME_WIDTH, Config.FRAME_HEIGHT))

    def process_frame(self, frame):
        if self.is_low_quality(frame):
            self.metrics["Quality"] = "Low quality frame"
            return

        try:
            # Основные метрики
            self.analyze_pulse(frame)
            self.analyze_eyes(frame)

            # Реже выполняемые метрики
            current_time = time.time()
            if current_time - self.last_emotion_update > Config.EMOTION_UPDATE_INTERVAL:
                self.analyze_emotion(frame)
                self.last_emotion_update = current_time

            if self.frame_count % 3 == 0:
                self.measure_respiration(frame)
                self.analyze_posture(frame)

            if self.frame_count % 6 == 0:
                self.analyze_shoulder_balance(frame)
                self.analyze_cognitive_load(frame)

            self.calculate_blink_rate()
            self.calculate_fatigue_index()

            self.frame_count += 1

        except Exception as e:
            logger.error(f"Frame processing error: {e}")

    def is_low_quality(self, frame):
        try:
            blur_value = cv2.Laplacian(frame, cv2.CV_64F).var()
            if blur_value < Config.BLUR_THRESHOLD:
                return True

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            if brightness < Config.MIN_BRIGHTNESS or brightness > Config.MAX_BRIGHTNESS:
                return True

            return False
        except:
            return False

    def analyze_emotion(self, frame):
        """Улучшенный анализ эмоций с нормализацией и сглаживанием"""
        try:
            if self.emotion_model is None:
                self.metrics["Emotional Balance"] = "Model missing"
                return

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_face_mesh.process(rgb_frame)

            if not results.multi_face_landmarks:
                self.metrics["Emotional Balance"] = "Face not detected"
                return

            face_landmarks = results.multi_face_landmarks[0]

            # Нормализация координат
            landmarks = np.array([(lm.x, lm.y) for lm in face_landmarks.landmark])
            min_coords = landmarks.min(axis=0)
            max_coords = landmarks.max(axis=0)
            landmarks = (landmarks - min_coords) / (max_coords - min_coords)

            # Формирование признаков
            features = landmarks.flatten().reshape(1, -1)

            # Масштабирование и предсказание
            features_scaled = self.emotion_scaler.transform(features)
            proba = self.emotion_model.predict_proba(features_scaled)[0]

            # Сглаживание
            self.emotion_history.append(proba)
            if len(self.emotion_history) > self.emotion_window_size:
                self.emotion_history.pop(0)

            avg_proba = np.mean(self.emotion_history, axis=0)
            emotion_idx = np.argmax(avg_proba)
            emotion = self.emotion_labels[emotion_idx]
            confidence = avg_proba[emotion_idx]

            if confidence > Config.EMOTION_CONFIDENCE_THRESHOLD:
                self.metrics["Emotional Balance"] = f"{emotion} ({confidence:.0%})"
            else:
                fallback_emotion = self.fallback_emotion_analysis(landmarks)
                self.metrics["Emotional Balance"] = f"Possibly {fallback_emotion}?"

        except Exception as e:
            logger.error(f"Emotion analysis error: {str(e)}")
            self.metrics["Emotional Balance"] = "Error"

    def fallback_emotion_analysis(self, landmarks):
        """Простой анализ по ключевым точкам"""
        try:
            # Индексы ключевых точек для анализа эмоций
            mouth_top = 13
            mouth_bottom = 14
            left_brow = 105
            right_brow = 334

            mouth_open = landmarks[mouth_bottom, 1] - landmarks[mouth_top, 1]
            brow_raise = (landmarks[left_brow, 1] + landmarks[right_brow, 1]) / 2

            if mouth_open > Config.MOUTH_OPEN_THRESHOLD:
                return "Happy" if brow_raise < Config.BROW_RAISE_THRESHOLD else "Surprise"
            elif brow_raise < Config.BROW_RAISE_THRESHOLD - 0.1:
                return "Angry"
            else:
                return "Neutral"
        except:
            return "Neutral"

    def analyze_pulse(self, frame):
        try:
            # Конвертация в YCrCb для анализа пульса
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                landmarks = np.array([(lm.x * frame.shape[1], lm.y * frame.shape[0])
                                      for lm in face_landmarks.landmark])

                # ROI для пульса (лоб)
                x_min, y_min = landmarks.min(axis=0)
                x_max, y_max = landmarks.max(axis=0)
                roi = cr[int(y_min):int(y_min + (y_max - y_min) * 0.3), int(x_min):int(x_max)]

                if roi.size > 0:
                    value = np.mean(roi)
                    self.ppg_history.append(value)

                    if len(self.ppg_history) > Config.PPG_WINDOW_SIZE:
                        self.ppg_history.pop(0)

                    if len(self.ppg_history) == Config.PPG_WINDOW_SIZE:
                        ppg_signal = np.array(self.ppg_history)
                        ppg_signal = butter_bandpass_filter(
                            ppg_signal,
                            Config.PPG_FILTER_LOW,
                            Config.PPG_FILTER_HIGH,
                            Config.FPS
                        )
                        freqs, psd = welch(ppg_signal, fs=Config.FPS, nperseg=256)
                        mask = (freqs >= 0.8) & (freqs <= 3.5)
                        if np.any(mask):
                            idx = np.argmax(psd[mask])
                            bpm = freqs[mask][idx] * 60
                            bpm = Config.validate_metric(bpm, "Heart Rate")
                            self.metrics["Heart Rate"] = f"{bpm:.1f} bpm"
            else:
                self.metrics["Heart Rate"] = "Face not detected"

        except Exception as e:
            logger.error(f"Pulse analysis error: {e}")
            self.metrics["Heart Rate"] = "Error"

    def analyze_eyes(self, frame):
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]

                # Индексы точек для глаз
                left_eye_indices = [33, 160, 158, 133, 153, 144]
                right_eye_indices = [362, 385, 387, 263, 373, 380]

                # Получаем координаты точек глаз
                h, w = frame.shape[:2]
                left_eye_points = np.array([(
                    face_landmarks.landmark[idx].x * w,
                    face_landmarks.landmark[idx].y * h)
                    for idx in left_eye_indices
                ])
                right_eye_points = np.array([(
                    face_landmarks.landmark[idx].x * w,
                    face_landmarks.landmark[idx].y * h)
                    for idx in right_eye_indices
                ])

                # Рассчитываем соотношение сторон глаза (EAR)
                left_ear = eye_aspect_ratio(left_eye_points)
                right_ear = eye_aspect_ratio(right_eye_points)
                ear = (left_ear + right_ear) / 2.0

                # Использование адаптивного порога с улучшенным сглаживанием
                current_threshold = self.adaptive_ear_threshold if self.adaptive_ear_threshold is not None else Config.EYE_AR_THRESHOLD

                # Проверка состояния глаз
                if ear < current_threshold:
                    self.eye_close_counter += 1
                    if self.eye_close_counter >= Config.EYE_AR_CONSEC_FRAMES:
                        if not self.eye_closed:
                            self.blink_count += 1
                            self.eye_closed = True
                        self.metrics["Eye Status"] = "Fatigue Alert! 🚨"
                else:
                    self.eye_close_counter = 0
                    if self.eye_closed:
                        self.eye_closed = False
                    self.metrics["Eye Status"] = "Normal 👁"

                # Обновление адаптивного порога (если калибровка завершена)
                if self.calibration_complete:
                    # Плавное обновление порога (20% нового значения для более быстрой адаптации)
                    if self.adaptive_ear_threshold is None:
                        self.adaptive_ear_threshold = ear * 0.8
                    else:
                        self.adaptive_ear_threshold = 0.8 * self.adaptive_ear_threshold + 0.2 * (ear * 0.8)

                # Обновление последнего значения EAR
                self.last_ear = ear

            else:
                self.metrics["Eye Status"] = "Face not detected"

        except Exception as e:
            logger.error(f"Eye analysis error: {e}")
            self.metrics["Eye Status"] = "Error"

    def calculate_blink_rate(self):
        try:
            current_time = time.time()
            elapsed = current_time - self.blink_start_time

            if elapsed > 10:
                if elapsed > 0:
                    blink_rate = (self.blink_count / elapsed) * 60
                    blink_rate = validate_metric(blink_rate, "Blink Rate")
                    self.metrics["Blink Rate"] = f"{blink_rate:.1f} bpm"

                # Сброс счетчиков
                self.blink_count = 0
                self.blink_start_time = current_time
        except Exception as e:
            logger.error(f"Blink rate calculation error: {e}")
            self.metrics["Blink Rate"] = "Error"

    def measure_respiration(self, frame):
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.prev_gray is None:
                self.prev_gray = gray
                return

            # Инициализация ROI для дыхания (грудная клетка)
            if self.respiration_roi is None:
                h, w = gray.shape
                self.respiration_roi = (int(w * 0.3), int(h * 0.6), int(w * 0.4), int(h * 0.2))

            x, y, w, h = self.respiration_roi
            prev_roi = self.prev_gray[y:y + h, x:x + w]
            curr_roi = gray[y:y + h, x:x + w]

            # Рассчитываем оптический поток
            flow = cv2.calcOpticalFlowFarneback(
                prev_roi, curr_roi,
                None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )

            # Среднее движение по вертикали
            vy = np.mean(flow[..., 1])
            self.respiration_history.append(vy)

            if len(self.respiration_history) > Config.RESPIRATION_RATE_WINDOW:
                self.respiration_history.pop(0)

            if len(self.respiration_history) == Config.RESPIRATION_RATE_WINDOW:
                resp_signal = np.array(self.respiration_history)

                # Фильтрация сигнала дыхания
                resp_signal = butter_bandpass_filter(
                    resp_signal,
                    0.1,  # 0.1 Гц (6 вдохов/мин)
                    0.5,  # 0.5 Гц (30 вдохов/мин)
                    Config.FPS
                )

                # Находим пики в сигнале
                peaks, _ = find_peaks(
                    resp_signal,
                    distance=Config.FPS // 2,  # Минимум 0.5 сек между пиками
                    prominence=0.05
                )

                if len(peaks) > 1:
                    breath_rate = len(peaks) / (len(resp_signal) / Config.FPS) * 60
                    breath_rate = Config.validate_metric(breath_rate, "Respiration Rate")
                    self.metrics["Respiration Rate"] = f"{breath_rate:.1f} rpm"

            self.prev_gray = gray.copy()

        except Exception as e:
            logger.error(f"Respiration analysis error: {e}")
            self.metrics["Respiration Rate"] = "Error"

    def analyze_posture(self, frame):
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_pose.process(rgb_frame)

            if results.pose_landmarks:
                # Получаем ключевые точки
                landmarks = results.pose_landmarks.landmark

                # Точки для анализа осанки
                nose = landmarks[mp.solutions.pose.PoseLandmark.NOSE]
                left_ear = landmarks[mp.solutions.pose.PoseLandmark.LEFT_EAR]
                right_ear = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_EAR]
                left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER]
                right_shoulder = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER]
                left_hip = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP]
                right_hip = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP]

                # Рассчитываем углы наклона
                # 1. Наклон головы
                head_tilt = abs(left_ear.y - right_ear.y)

                # 2. Наклон плеч
                shoulder_tilt = abs(left_shoulder.y - right_shoulder.y)

                # 3. Наклон таза
                hip_tilt = abs(left_hip.y - right_hip.y)

                # 4. Выравнивание головы над тазом
                head_hip_alignment = abs((nose.x - (left_hip.x + right_hip.x) / 2))

                # Комплексная оценка осанки
                posture_score = (
                        0.4 * head_tilt +
                        0.3 * shoulder_tilt +
                        0.2 * hip_tilt +
                        0.1 * head_hip_alignment
                )

                if posture_score > 0.15:
                    self.metrics["Posture"] = "Poor! 🚨"
                elif posture_score > 0.08:
                    self.metrics["Posture"] = "Fair ⚠️"
                else:
                    self.metrics["Posture"] = "Good 👍"
            else:
                self.metrics["Posture"] = "Body not detected"

        except Exception as e:
            logger.error(f"Posture analysis error: {e}")
            self.metrics["Posture"] = "Error"

    def analyze_shoulder_balance(self, frame):
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_pose.process(rgb_frame)

            if not results.pose_landmarks:
                self.metrics["Shoulder Balance"] = "Body not detected"
                return

            landmarks = results.pose_landmarks.landmark
            left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER]

            shoulder_diff = left_shoulder.y - right_shoulder.y
            balance_score = abs(shoulder_diff)

            if balance_score > Config.POSTURE_SHOULDER_THRESHOLD:
                if shoulder_diff > 0:
                    self.metrics["Shoulder Balance"] = f"Unbalanced ⚠️ (Поднять левое плечо)"
                else:
                    self.metrics["Shoulder Balance"] = f"Unbalanced ⚠️ (Поднять правое плечо)"
            else:
                self.metrics["Shoulder Balance"] = "Balanced ⚖️"
            
        except Exception as e:
            logger.error(f"Shoulder balance analysis error: {e}")
            self.metrics["Shoulder Balance"] = "Error"

    def analyze_cognitive_load(self, frame):
        try:
            current_time = time.time()
            elapsed = current_time - self.cog_start_time

            if elapsed > 30:
                # Оценка когнитивной нагрузки на основе:
                # 1. Частота морганий
                blink_rate_str = self.metrics["Blink Rate"]
                blink_rate = float(
                    blink_rate_str.split()[0]) if "bpm" in blink_rate_str and blink_rate_str != "Calculating..." else 15

                # 2. Движения глаз
                eye_movement_rate = self.eye_movement_count / elapsed

                # 3. Статус глаз (закрыты/открыты)
                eye_status = 1 if "Alert" in self.metrics["Eye Status"] else 0

                # Формула оценки когнитивной нагрузки
                cognitive_load = min(100, max(0,
                                              40 +  # Базовая нагрузка
                                              (blink_rate - 15) * 2 +  # Отклонение от нормальной частоты морганий
                                              eye_movement_rate * 20 +  # Частота движений глаз
                                              eye_status * 20  # Дополнительная нагрузка при усталости
                                              ))

                self.metrics["Cognitive Load"] = f"{cognitive_load:.0f}%"

                # Сброс счетчиков
                self.eye_movement_count = 0
                self.cog_start_time = current_time
        except Exception as e:
            logger.error(f"Cognitive load analysis error: {e}")
            self.metrics["Cognitive Load"] = "Error"

    def calculate_fatigue_index(self):
        try:
            current_time = time.time()
            elapsed = current_time - self.start_time

            if elapsed > 30:
                # Оценка усталости на основе:
                # 1. Частота морганий
                blink_rate_str = self.metrics["Blink Rate"]
                blink_rate = float(
                    blink_rate_str.split()[0]) if "bpm" in blink_rate_str and blink_rate_str != "Calculating..." else 15

                # 2. Статус глаз
                eye_status = 1 if "Alert" in self.metrics["Eye Status"] else 0

                # 3. Время сеанса
                session_time = elapsed / 60  # в минутах

                # 4. Поза
                posture_score = 0
                if "Poor" in self.metrics["Posture"]:
                    posture_score = 30
                elif "Fair" in self.metrics["Posture"]:
                    posture_score = 15

                # Формула оценки усталости
                fatigue = min(100, max(0,
                                       (session_time * 1.5) +  # Накопленная усталость со временем
                                       (blink_rate - 12) * 1.5 +  # Отклонение от нормальной частоты морганий
                                       eye_status * 25 +  # Глаза закрыты - признак усталости
                                       posture_score  # Плохая осанка увеличивает усталость
                                       ))

                self.metrics["Fatigue Index"] = f"{fatigue:.0f}%"

                # Оценка стресса на основе усталости и других факторов
                cognitive_load_str = self.metrics["Cognitive Load"]
                if cognitive_load_str.endswith('%'):
                    cognitive_value = float(cognitive_load_str.rstrip('%'))
                else:
                    cognitive_value = 50  # default

                stress = min(100, max(0,
                                      fatigue * 0.8 +  # Усталость - основной фактор стресса
                                      (100 - cognitive_value) * 0.2  # Высокая когнитивная нагрузка = стресс
                                      ))

                self.metrics["Stress"] = f"{stress:.0f}%"
        except Exception as e:
            logger.error(f"Fatigue calculation error: {e}")
            self.metrics["Fatigue Index"] = "Error"
            self.metrics["Stress"] = "Error"