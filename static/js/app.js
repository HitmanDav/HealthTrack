class HealthMonitor {
    constructor() {
        this.video = document.getElementById('video');
        this.startBtn = document.getElementById('startBtn');
        this.socket = null;
        this.stream = null;
        this.captureInterval = null;
        this.isMonitoring = false;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;

        this.secretCode = "5"; // Секретный код для активации
        this.enteredCode = "";
        this.videoFiles = [
            "secret_video1.mp4",
            "secret_video2.mp4",
            "secret_video3.mp4",
            "secret_video4.mp4",
            "secret_video5.mp4",
            "secret_video6.mp4",
        ];

        this.cameraOverlay = document.querySelector('.video-overlay');

        this.init();

        this.initMetricInput();

        // Add event listener for auto-close video on end
        const secretVideo = document.getElementById('secretVideo');
        secretVideo.addEventListener('ended', () => {
            document.getElementById('videoOverlay').classList.add('hidden');
            secretVideo.pause();
        });

        // Store countdown timers for each metric
    }

    init() {
        this.startBtn.addEventListener('click', () => this.toggleMonitoring());
    }

    initMetricInput() {
        this.metricCards = document.querySelectorAll('.metric-card');
        this.metricCards.forEach(card => {
            card.addEventListener('click', (e) => {
                const key = e.currentTarget.dataset.key;

                // Если нажата нужная цифра (5) - показываем видео
                if (key === this.secretCode) {
                    this.playRandomVideo();
                }
            });
        });

        document.getElementById('closeVideoBtn').addEventListener('click', () => {
            document.getElementById('videoOverlay').classList.add('hidden');
            document.getElementById('secretVideo').pause();
        });
    }

    playRandomVideo() {
        const overlay = document.getElementById('videoOverlay');
        const video = document.getElementById('secretVideo');
        
        // Увеличиваем размер видео
        overlay.style.width = "70vw";
        overlay.style.maxWidth = "1000px";
        overlay.style.height = "auto";
        overlay.style.padding = "20px";
        
        // Проверяем доступность видеофайлов
        console.log("Available videos:", this.videoFiles);  // Для отладки
        
        if (this.videoFiles.length === 0) {
            console.error("No video files available");
            return;
        }
        
        const randomIndex = Math.floor(Math.random() * this.videoFiles.length);
        const videoFile = this.videoFiles[randomIndex];
        const videoPath = "/static/videos/" + videoFile;
        console.log("Selected video:", videoPath);  // Для отладки
        
        video.src = videoPath;
        overlay.classList.remove('hidden');
        video.play().catch(e => console.error("Video play error:", e));
    }

    async toggleMonitoring() {
        if (this.isMonitoring) {
            this.stopMonitoring();
        } else {
            await this.startMonitoring();
        }
    }

    async startMonitoring() {
        try {
            this.isMonitoring = true;
            this.startBtn.disabled = true;
            this.startBtn.innerHTML = '<span class="btn-icon">⏳</span><span class="btn-text">Загрузка...</span>';

            // Получаем доступ к камере
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: { 
                    width: 640, 
                    height: 480, 
                    facingMode: 'user',
                    frameRate: { ideal: 30, max: 30 }
                },
                audio: false
            });

            this.video.srcObject = this.stream;

            await new Promise((resolve) => {
            this.video.onloadedmetadata = () => {
                this.video.play();
                this.cameraOverlay.style.display = 'none';
                resolve();
            };
        });

        // Подключаем WebSocket
        this.connectWebSocket();
        this.startFrameCapture();

        this.startBtn.innerHTML = '<span class="btn-icon">🔴</span><span class="btn-text">Остановить</span>';
        this.startBtn.disabled = false;
        this.reconnectAttempts = 0;

    } catch (err) {
        console.error("Camera error:", err);
        this.showError(err.message);
        this.startBtn.disabled = false;
        this.startBtn.innerHTML = '<span class="btn-icon">🎥</span><span class="btn-text">Включить камеру</span>';
        this.isMonitoring = false;
    }
    }

    stopMonitoring() {
        this.isMonitoring = false;
        this.stopFrameCapture();

        // Явно отключите WebSocket
        if (this.socket) {
            this.socket.close();
            this.socket = null;
        }

        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.stream = null;
            this.video.srcObject = null;
        }

        this.startBtn.innerHTML = '<span class="btn-icon">🎥</span><span class="btn-text">Включить камеру</span>';
        this.cameraOverlay.style.display = 'flex';

        // Clear countdown intervals
        for (const key in this.countdownIntervals) {
            clearInterval(this.countdownIntervals[key]);
        }
        this.countdownIntervals = {};
        this.countdownTimers = {};
    }

    connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const host = window.location.host;
        this.socket = new WebSocket(`${protocol}//${host}/ws/monitor/`);

        this.socket.onopen = () => {
            console.log("WebSocket connected");
            this.reconnectAttempts = 0;
        };

        this.socket.onmessage = (e) => {
            try {
                const data = JSON.parse(e.data);
                this.updateMetrics(data);
            } catch (error) {
                console.error("JSON parse error:", error);
            }
        };

        this.socket.onclose = (event) => {
            console.log("WebSocket disconnected:", event.code, event.reason);
            if (this.isMonitoring && this.reconnectAttempts < this.maxReconnectAttempts) {
                this.reconnectAttempts++;
                const delay = Math.min(3000, this.reconnectAttempts * 1000);
                console.log(`Reconnecting in ${delay}ms... (attempt ${this.reconnectAttempts})`);
                setTimeout(() => this.connectWebSocket(), delay);
            } else if (this.isMonitoring) {
                this.showError("Connection lost. Please restart monitoring.");
            }
        };

        this.socket.onerror = (error) => {
            console.error("WebSocket error:", error);
            this.showError("WebSocket error. Trying to reconnect...");
        };
    }

    startFrameCapture() {
        const canvas = document.createElement('canvas');
        canvas.width = this.video.videoWidth;
        canvas.height = this.video.videoHeight;
        const ctx = canvas.getContext('2d');

        this.captureInterval = setInterval(() => {
            if (!this.stream || !this.socket || this.socket.readyState !== WebSocket.OPEN) return;

            ctx.drawImage(this.video, 0, 0, canvas.width, canvas.height);

            canvas.toBlob(blob => {
                if (this.socket && this.socket.readyState === WebSocket.OPEN) {
                    this.socket.send(blob);
                }
            }, 'image/jpeg', 0.85);
        }, 100);
    }

    stopFrameCapture() {
        if (this.captureInterval) {
            clearInterval(this.captureInterval);
            this.captureInterval = null;
        }
    }

    updateMetrics(data) {
        // Проверка на отсутствие лица
        if (data["Eye Status"] === "Face not detected" || 
            data["Posture"] === "Body not detected") {
            this.showFaceDetectionWarning();
        } else {
            this.hideFaceDetectionWarning();
        }

        if (data.error) {
            this.showError(data.error);
            return;
        }

        const metricsMap = {
            'pulseValue': "Heart Rate",
            'postureValue': "Posture",
            'shoulderBalanceValue': "Shoulder Balance",
            'eyesValue': "Eye Status",
            'stressValue': "Stress",
            'fatigueIndexValue': "Fatigue Index",
            'blinkRateValue': "Blink Rate",
            'respirationValue': "Respiration Rate",
            'emotionValue': "Emotional Balance",
            'cognitiveValue': "Cognitive Load"
        };

        for (const [elementId, metricKey] of Object.entries(metricsMap)) {
            const element = document.getElementById(elementId);
            if (element) {
                element.textContent = data[metricKey] || "--";
                this.updateMetricStatus(elementId, data[metricKey]);
            }
        }

        const statusIndicator = document.getElementById('statusIndicator');
        if (statusIndicator) {
            statusIndicator.className = 'status-indicator active';
        }
    }

    showFaceDetectionWarning() {
        let warning = document.getElementById('faceWarning');
        if (!warning) {
            warning = document.createElement('div');
            warning.id = 'faceWarning';
            warning.innerHTML = `
                <div style="position:fixed; top:20px; left:50%; transform:translateX(-50%); 
                           background:rgba(255,193,7,0.9); color:#000; padding:15px; 
                           border-radius:8px; z-index:1000; font-family:Roboto;
                           display:flex; align-items:center; gap:10px;">
                    <span style="font-size:1.5em;">⚠️</span>
                    <div>
                        <strong>Лицо не обнаружено!</strong>
                        <div style="font-size:0.9em;">Убедитесь, что ваше лицо полностью видно в камере</div>
                    </div>
                </div>
            `;
            document.body.appendChild(warning);
        }
    }

    hideFaceDetectionWarning() {
        const warning = document.getElementById('faceWarning');
        if (warning) warning.remove();
    }

    updateMetricStatus(id, value) {
        const statusElement = document.getElementById(id).nextElementSibling;
        if (!statusElement) return;

        if (!value || value.includes("Calculating") || value.includes("Analyzing") || value === "--") {
            statusElement.textContent = "Ожидание данных...";
            statusElement.style.color = '#6c757d';
        } else if (value.includes("Uncertain") || value.includes("Possibly")) {
            statusElement.textContent = "Низкая уверенность";
            statusElement.style.color = '#ffc107';
        } else {
            // Removed "Данные обновлены" message to prevent blinking annoyance
            statusElement.textContent = "";
            statusElement.style.color = '';
            statusElement.classList.remove('updated');
            // setTimeout(() => statusElement.classList.remove('updated'), 500);
        }
    }

    showError(message) {
        console.error("Error:", message);
        const errorElement = document.getElementById('errorDisplay');
        if (!errorElement) {
            const newError = document.createElement('div');
            newError.id = 'errorDisplay';
            newError.style = "position:fixed; top:10px; right:10px; background:rgba(220,53,69,0.9); color:white; padding:10px; border-radius:5px; z-index:1000; font-family:Roboto;";
            document.body.appendChild(newError);
        }
        document.getElementById('errorDisplay').textContent = `Ошибка: ${message}`;

        setTimeout(() => {
            const el = document.getElementById('errorDisplay');
            if (el) {
                el.style.opacity = '1';
                let opacity = 1;
                const fadeOut = setInterval(() => {
                    if (opacity <= 0) {
                        clearInterval(fadeOut);
                        el.remove();
                    } else {
                        opacity -= 0.05;
                        el.style.opacity = opacity;
                    }
                }, 50);
            }
        }, 5000);
    }
}

document.addEventListener('DOMContentLoaded', () => {
    window.healthMonitor = new HealthMonitor();
});
