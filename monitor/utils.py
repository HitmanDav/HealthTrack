import cv2
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.fft import rfft, rfftfreq
import warnings
from .config import Config

warnings.filterwarnings('ignore', category=UserWarning)


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)


def calculate_heart_rate(ppg_signal, fs):
    try:
        # Улучшенное детрендирование с использованием линейной регрессии
        x = np.arange(len(ppg_signal))
        coeffs = np.polyfit(x, ppg_signal, 1)
        trend = coeffs[0] * x + coeffs[1]
        detrended = ppg_signal - trend

        # Фильтрация с увеличенным порядком фильтра для лучшей селективности
        filtered = butter_bandpass_filter(
            detrended,
            Config.PPG_FILTER_LOW,
            Config.PPG_FILTER_HIGH,
            fs,
            order=6
        )

        # FFT для анализа частоты с увеличенным размером окна для лучшего разрешения
        freqs, psd = welch(filtered, fs=fs, nperseg=512)

        # Ищем пик в диапазоне пульса
        mask = (freqs >= 0.8) & (freqs <= 3.5)
        if np.any(mask):
            idx = np.argmax(psd[mask])
            bpm = freqs[mask][idx] * 60
            return Config.validate_metric(bpm, "Heart Rate")
        return None
    except Exception as e:
        print(f"Heart rate calculation error: {e}")
        return None


def eye_aspect_ratio(eye_points):
    try:
        # Расстояния между вертикальными точками
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])

        # Расстояние между горизонтальными точками
        C = np.linalg.norm(eye_points[0] - eye_points[3])

        # EAR = (|p1-p5| + |p2-p4|) / (2 * |p0-p3|)
        return (A + B) / (2.0 * C)
    except:
        return 0.3  # Значение по умолчанию


def draw_metrics(frame, metrics):
    y_offset = 30
    for key, value in metrics.items():
        is_alert = "Alert" in str(value) or "Poor" in str(value)
        color = Config.ALERT_COLOR if is_alert else Config.NORMAL_COLOR
        cv2.putText(frame, f"{key}: {value}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_offset += 30
    return frame


def validate_metric(value, metric_name):
    """Проверка значений на физиологическую реалистичность"""
    return Config.validate_metric(value, metric_name)