import cv2
import time
from PyQt6.QtWidgets import (QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                             QSlider, QGroupBox, QPushButton, QCheckBox, QGridLayout, QApplication,
                             QSizePolicy)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap, QIcon
import numpy as np

# IMPORTACIONES MODULARES
from core.camera import VideoThread
from core.face_analyzer import FaceAnalyzer
from core.image_processing import ImageProcessor

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema de Captura ID - SmartID")
        self.setWindowIcon(QIcon("assets/logo.png"))
        self.resize(1280, 720)

        self.analyzer = FaceAnalyzer()
        self.image_processor = ImageProcessor()
        self.thread = VideoThread(camera_index=0)

        self.current_processed_frame = None
        self.brightness_value = 0
        self.contrast_value = 0
        self.check_labels = {}
        self.last_valid_pts = None

        self.frame_counter = 0  # Necesario para el conteo de frames
        self.last_results = None  # Necesario para guardar la caché del análisis

        # VARIABLES PARA AUTO-CAPTURA
        self.auto_capture_timer = QTimer()
        self.auto_capture_timer.setInterval(1000)  # 1 segundo (1000 ms)
        self.auto_capture_timer.timeout.connect(self.tick_countdown)

        self.countdown_value = 3  # Segundos para esperar
        self.is_auto_capturing = False  # Bandera para saber si estamos contando
        self.showing_preview = False  # Bandera para evitar bucle infinito
        self.preview_raw_img = None # Variable para la imagen estática en edición
        self.preview_mask = None

        # Bandera de modo debug
        self.debug_mode = False

        self.init_ui()

        self.thread.change_pixmap_signal.connect(self.update_image)
        # self.thread.start() <--- Descomentar para iniciar la camara al ejecutar
        self.camera_active = False

    def init_ui(self):
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        # 1. VISOR DE VIDEO (IZQUIERDA)
        self.image_label = QLabel("Iniciando Cámara...")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("background-color: #222; border: 2px solid #555;")
        self.image_label.setFixedSize(800, 600)
        self.main_layout.addWidget(self.image_label)

        # 2. PANEL DERECHO (CONTROLES)
        self.controls_layout = QVBoxLayout()
        self.controls_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.main_layout.addLayout(self.controls_layout)

        # BOTÓN DE CÁMARA
        self.btn_camera_toggle = QPushButton("INICIAR CÁMARA")
        self.btn_camera_toggle.setMinimumHeight(45)
        self.btn_camera_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_camera_toggle.setStyleSheet("""
                    QPushButton {
                        background-color: #28a745; 
                        color: white; 
                        font-weight: bold; 
                        font-size: 14px; 
                        border-radius: 5px;
                    }
                    QPushButton:hover { background-color: #218838; }
                """)
        self.btn_camera_toggle.clicked.connect(self.toggle_camera)
        self.controls_layout.addWidget(self.btn_camera_toggle)

        # --- SECCIONES DEL PANEL ---
        self.setup_image_controls()
        self.setup_checklist_controls()

        # Checkbox de Aceleración ---
        self.setup_advanced_controls()
        self.setup_debug_panel()  # <--- Nuevo panel de debug

    def setup_image_controls(self):
        group = QGroupBox("1. Ajustes de Imagen")
        layout = QGridLayout()

        # --- BRILLO ---
        self.lbl_brightness_txt = QLabel("Brillo:")
        self.lbl_brightness_val = QLabel("0")  # Indicador numérico
        self.lbl_brightness_val.setStyleSheet("color: #00aaff; font-weight: bold;")

        self.slider_brightness = QSlider(Qt.Orientation.Horizontal)
        self.slider_brightness.setRange(-100, 100)
        self.slider_brightness.setValue(0)
        # Conectamos a una función dedicada, no a una lambda, para poder actualizar el texto
        self.slider_brightness.valueChanged.connect(self.update_brightness)

        layout.addWidget(self.lbl_brightness_txt, 0, 0)
        layout.addWidget(self.lbl_brightness_val, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(self.slider_brightness, 1, 0, 1, 2)  # Ocupa 2 columnas

        # --- CONTRASTE ---
        self.lbl_contrast_txt = QLabel("Contraste:")
        self.lbl_contrast_val = QLabel("0")  # Indicador numérico
        self.lbl_contrast_val.setStyleSheet("color: #00aaff; font-weight: bold;")

        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setRange(-100, 100)
        self.slider_contrast.setValue(0)
        self.slider_contrast.valueChanged.connect(self.update_contrast)

        layout.addWidget(self.lbl_contrast_txt, 2, 0)
        layout.addWidget(self.lbl_contrast_val, 2, 1, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addWidget(self.slider_contrast, 3, 0, 1, 2)

        # --- BOTÓN DE REINICIO ---
        self.btn_reset_img = QPushButton("↺ Reiniciar Valores")
        self.btn_reset_img.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_img.setStyleSheet("background-color: #555; color: white; font-size: 11px; padding: 4px;")
        self.btn_reset_img.setFixedWidth(120)
        self.btn_reset_img.clicked.connect(self.reset_image_controls)
        layout.addWidget(self.btn_reset_img, 4, 0, 1, 2, Qt.AlignmentFlag.AlignCenter)

        # --- DEBUG (Lo mantenemos al final) ---
        self.chk_debug = QCheckBox("Modo Depuración / Calibración")
        self.chk_debug.setStyleSheet("color: orange; font-weight: bold; margin-top: 10px;")
        self.chk_debug.toggled.connect(self.toggle_debug_view)
        layout.addWidget(self.chk_debug, 5, 0, 1, 2)

        group.setLayout(layout)
        self.controls_layout.addWidget(group)

    def update_brightness(self, value):
        self.brightness_value = value
        texto = f"+{value}" if value > 0 else f"{value}"
        self.lbl_brightness_val.setText(texto)
        if self.showing_preview: self.update_preview_display()

    def update_contrast(self, value):
        self.contrast_value = value
        texto = f"+{value}" if value > 0 else f"{value}"
        self.lbl_contrast_val.setText(texto)
        if self.showing_preview: self.update_preview_display()

    def reset_image_controls(self):
        self.slider_brightness.setValue(0)
        self.slider_contrast.setValue(0)

    def setup_checklist_controls(self):
        group = QGroupBox("2. Validación Automática")
        layout = QVBoxLayout()
        style_base = "font-size: 13px; padding: 4px; border-bottom: 1px solid #ddd;"

        self.checks_config = {
            "face_detected": "Rostro Detectado",
            "centered": "Rostro Centrado",
            "distance": "Distancia Correcta",
            "pose": "Postura Correcta",
            "gaze": "Mirada al Frente",
            "eyes": "Ojos Abiertos",
            "lighting": "Iluminación Correcta",
            "sharpness": "Enfoque / Nitidez",
            "background_ok": "Fondo Adecuado"
        }

        for key, text in self.checks_config.items():
            lbl = QLabel(f"❌ {text}")
            lbl.setStyleSheet(f"color: #ff5555; {style_base}")
            layout.addWidget(lbl)
            self.check_labels[key] = lbl

        self.buttons_layout = QHBoxLayout()
        self.buttons_layout.setSpacing(10)  # Espacio entre botones

        # Estilo base común para mantener coherencia
        base_style = """
                    QPushButton { font-weight: bold; font-size: 14px; border-radius: 5px; padding: 10px; }
                    QPushButton:disabled { background-color: #444; color: gray; }
                """

        # BOTÓN 1: Capturar / Descartar
        self.btn_capture = QPushButton("CAPTURAR ID")
        self.btn_capture.setMinimumHeight(50)
        self.btn_capture.setCursor(Qt.CursorShape.PointingHandCursor)
        # Hacemos que se expanda horizontalmente
        self.btn_capture.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_capture.setStyleSheet(base_style + "QPushButton { background-color: #444; color: gray; }")
        self.btn_capture.setEnabled(False)
        self.btn_capture.clicked.connect(self.handle_capture_click)
        self.buttons_layout.addWidget(self.btn_capture)

        # BOTÓN 2: Guardar Foto
        self.btn_save_final = QPushButton("💾 GUARDAR FOTO")
        self.btn_save_final.setMinimumHeight(50)
        self.btn_save_final.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_final.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_save_final.setStyleSheet(base_style + "QPushButton { background-color: #28a745; color: white; }")
        self.btn_save_final.clicked.connect(self.final_save_action)
        self.btn_save_final.setVisible(False)
        self.buttons_layout.addWidget(self.btn_save_final)

        layout.addLayout(self.buttons_layout)

        group.setLayout(layout)
        self.controls_layout.addWidget(group)

    def setup_debug_panel(self):
        self.debug_group = QGroupBox("Datos en Tiempo Real (Debug)")
        self.debug_group.setStyleSheet("background-color: #333; color: #00ff00; font-family: Consolas;")
        layout = QGridLayout()

        # Etiquetas para valores numéricos
        self.lbl_yaw = QLabel("Yaw: 0")
        self.lbl_pitch = QLabel("Pitch: 0")
        self.lbl_roll = QLabel("Roll: 0")
        self.lbl_blur = QLabel("Blur: 0")
        self.lbl_light = QLabel("Luz: 0")
        self.lbl_gaze = QLabel("Gaze Offset: 0")

        layout.addWidget(self.lbl_yaw, 0, 0)
        layout.addWidget(self.lbl_pitch, 0, 1)
        layout.addWidget(self.lbl_roll, 1, 0)
        layout.addWidget(self.lbl_blur, 1, 1)
        layout.addWidget(self.lbl_light, 2, 0)
        layout.addWidget(self.lbl_gaze, 2, 1)

        self.debug_group.setLayout(layout)
        self.controls_layout.addWidget(self.debug_group)

        # Ocultar por defecto
        self.debug_group.setVisible(False)

    def toggle_camera(self):
        if not self.thread.isRunning():
            self.thread._run_flag = True
            self.thread.start()

            self.btn_camera_toggle.setText("DETENER CÁMARA")
            self.btn_camera_toggle.setStyleSheet("""
                QPushButton {
                    background-color: #dc3545; 
                    color: white; 
                    font-weight: bold; 
                    font-size: 14px; 
                    border-radius: 5px;
                }
                QPushButton:hover { background-color: #c82333; }
            """)
        else:
            self.thread.stop()
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("CÁMARA PAUSADA")

            self.btn_camera_toggle.setText("INICIAR CÁMARA")
            self.btn_camera_toggle.setStyleSheet("""
                QPushButton {
                    background-color: #28a745; 
                    color: white; 
                    font-weight: bold; 
                    font-size: 14px; 
                    border-radius: 5px;
                }
                QPushButton:hover { background-color: #218838; }
            """)

    def toggle_debug_view(self, checked):
        self.debug_mode = checked
        self.debug_group.setVisible(checked)

    def update_image(self, cv_img):
        if self.showing_preview: # SI ESTAMOS EN PREVIEW, NO HACEMOS NADA
            return

        try:
            if cv_img is None: return
            # PRE-PROCESAMIENTO (Brillo/Contraste)
            use_gpu = self.chk_gpu.isChecked()
            alpha_calc = 1.0 + (self.contrast_value / 100.0)

            if use_gpu:
                umat_img = cv2.UMat(cv_img)
                processed_umat = cv2.convertScaleAbs(umat_img, alpha=alpha_calc, beta=self.brightness_value)
                processed_img = processed_umat.get()
            else:
                processed_img = cv2.convertScaleAbs(cv_img, alpha=alpha_calc, beta=self.brightness_value)

            # --- 2. LÓGICA DE ANÁLISIS INTELIGENTE ---
            self.frame_counter += 1

            # Definir si toca analizar en este cuadro
            # Si es Modo GPU -> Analiza SIEMPRE (True)
            # Si es Modo CPU -> Analiza solo 1 de cada 3 cuadros
            should_analyze = True if use_gpu else (self.frame_counter % 3 == 0)

            if should_analyze:
                # CÁLCULO PESADO (Validaciones)
                analyzed_img, status, metrics, is_ready, pts = self.analyzer.process(processed_img)
                self.last_results = (status, metrics, is_ready, pts)

                # Actualizamos DEBUG solo cuando hay datos nuevos
                if self.debug_mode and metrics:
                    try:
                        self.lbl_yaw.setText(f"Yaw: {metrics.get('yaw', 0)}°")
                        self.lbl_pitch.setText(f"Pitch: {metrics.get('pitch', 0)}°")
                        self.lbl_roll.setText(f"Roll: {metrics.get('roll', 0)}°")
                        self.lbl_blur.setText(f"Blur: {metrics.get('blur', 0)}")
                        self.lbl_light.setText(f"Luz: {metrics.get('brightness', 0)}")
                        self.lbl_gaze.setText(f"BG Std: {metrics.get('bg_std', 0)}")
                    except:
                        pass
            else:
                # RECUPERAR DE CACHÉ OPTIMIZADO
                if self.last_results:
                    status, metrics, is_ready, pts = self.last_results

                    analyzed_img = processed_img.copy()
                    h, w, _ = analyzed_img.shape
                    cv2.ellipse(analyzed_img, (w // 2, int(h * 0.35)),
                                (int(w * 0.14), int(h * 0.20)), 0, 0, 360, (255, 255, 0), 1)

                    if pts is not None and len(pts) > 0:
                        import numpy as np
                        x1, y1 = np.min(pts, axis=0)
                        x2, y2 = np.max(pts, axis=0)

                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)

                        color = (0, 255, 0) if is_ready else (0, 0, 255)
                        cv2.rectangle(analyzed_img, (x1, y1), (x2, y2), color, 2)

                else:
                    analyzed_img = processed_img
                    status, metrics, is_ready, pts = {}, {}, False, None

            self.update_checklist_ui(status)

            # --- 3. LÓGICA DE AUTO-CAPTURA Y BOTÓN ---
            # Usamos 'is_ready' que viene del cálculo actual O del caché
            if is_ready:
                self.current_processed_frame = processed_img
                self.last_valid_pts = pts
                self.btn_capture.setEnabled(True)
                self.start_auto_capture()
                self.btn_capture.setStyleSheet(
                    "background-color: #28a745; color: white; font-weight: bold; font-size: 14px; margin-top: 10px;")
            else:
                self.current_processed_frame = None
                self.btn_capture.setEnabled(False)
                self.cancel_auto_capture()
                self.btn_capture.setStyleSheet(
                    "background-color: #444; color: gray; font-weight: bold; font-size: 14px; margin-top: 10px;")

            # --- 4. RENDERIZADO FINAL EN PANTALLA ---
            if analyzed_img is not None:
                rgb_image = cv2.cvtColor(analyzed_img, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                qt_img = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)

                # Escalado eficiente
                self.image_label.setPixmap(
                    QPixmap.fromImage(qt_img.scaled(800, 600, Qt.AspectRatioMode.KeepAspectRatio)))

        except Exception as e:
            print(f"Error en el hilo de UI: {e}")

    def update_checklist_ui(self, status):
        for key, label in self.check_labels.items():
            text = self.checks_config[key]
            if status.get(key, False):
                label.setText(f"✅ {text}")
                label.setStyleSheet(
                    "color: #4caf50; font-weight: bold; font-size: 13px; padding: 4px; border-bottom: 1px solid #ddd;")
            else:
                label.setText(f"❌ {text}")
                label.setStyleSheet("color: #f44336; font-size: 13px; padding: 4px; border-bottom: 1px solid #ddd;")

    def save_photo(self):
        if self.current_processed_frame is None: return

        try:
            # 1. Detener cámara y temporizadores
            self.auto_capture_timer.stop()
            self.is_auto_capturing = False
            self.showing_preview = True  # Bloqueamos update_image

            if self.thread.isRunning():
                self.thread.stop()

            self.btn_capture.setText("PROCESANDO...")
            self.btn_capture.repaint()  # Forzar actualización visual
            QApplication.processEvents()

            # 2. Obtener CAPAS usando el procesador YA CARGADO
            # Usamos self.image_processor en vez de crear uno nuevo
            self.preview_raw_img, self.preview_mask = self.image_processor.get_preview_data(
                self.current_processed_frame, self.last_valid_pts
            )

            if self.preview_raw_img is not None:
                # 3. Mostrar controles de edición
                self.btn_capture.setText("❌ DESCARTAR")
                self.btn_capture.setStyleSheet("background-color: #dc3545; color: white; font-weight: bold;")
                self.btn_capture.setEnabled(True)
                self.btn_save_final.setVisible(True)

                # Renderizar primera vez
                self.update_preview_display()
            else:
                print("Error: get_preview_data devolvió None")
                self.reset_session()

        except Exception as e:
            print(f"CRASH EN SAVE_PHOTO: {e}")
            import traceback
            traceback.print_exc()  # Esto te dirá la línea exacta del error
            self.reset_session()

    def reset_capture_button(self):
        self.btn_capture.setText("CAPTURAR ID")
        # El estado Enabled se actualizará solo en el siguiente update_image

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

    def toggle_performance_mode(self, checked):
        # True = Modelo Pesado (GPU), False = Modelo Ligero (CPU)
        print(f"Cambiando modo. GPU Activa: {checked}")
        self.analyzer = FaceAnalyzer(use_gpu_mode=checked)

    def setup_advanced_controls(self):
        group = QGroupBox("3. Avanzado")
        layout = QVBoxLayout()

        # --- Checkbox de Aceleración ---
        # Lo movimos aquí desde init_ui
        self.chk_gpu = QCheckBox("Modo Alto Rendimiento (Sim. GPU)")
        self.chk_gpu.setStyleSheet("color: cyan; font-weight: bold;")
        self.chk_gpu.setToolTip("Activa detección de iris y validación en todos los cuadros (Más lento en CPU antigua)")
        self.chk_gpu.toggled.connect(self.toggle_performance_mode)
        layout.addWidget(self.chk_gpu)

        group.setLayout(layout)
        self.controls_layout.addWidget(group)

    def start_auto_capture(self):
        """Inicia la cuenta regresiva si no está ya corriendo"""
        if not self.is_auto_capturing:
            self.is_auto_capturing = True
            self.countdown_value = 3  # Reiniciamos a 3 segundos
            self.auto_capture_timer.start()

            # Cambio visual inmediato
            self.btn_capture.setText(f"✋ QUIETO... {self.countdown_value}")
            self.btn_capture.setStyleSheet("""
                background-color: #ff9800; 
                color: white; 
                font-weight: bold; 
                font-size: 16px; 
                border: 2px solid white;
            """)

    def cancel_auto_capture(self):
        """Detiene la cuenta si el usuario se mueve"""
        if self.is_auto_capturing:
            self.is_auto_capturing = False
            self.auto_capture_timer.stop()
            self.countdown_value = 3

            # Restauramos el botón a su estado normal (deshabilitado o habilitado lo manejará update_image)
            self.btn_capture.setText("CAPTURAR ID")
            # El estilo lo actualizará update_image en el siguiente ciclo

    def tick_countdown(self):
        """Se ejecuta cada segundo"""
        self.countdown_value -= 1

        if self.countdown_value <= 0:
            # ¡TIEMPO CUMPLIDO!
            self.auto_capture_timer.stop()
            self.is_auto_capturing = False
            self.btn_capture.setText("¡CAPTURANDO!")
            self.btn_capture.setStyleSheet("background-color: #28a745; color: white;")
            self.save_photo()  # Tomamos la foto
        else:
            # Actualizamos el número en el botón
            self.btn_capture.setText(f"✋ QUIETO... {self.countdown_value}")

    def handle_capture_click(self):
        if self.showing_preview:
            self.reset_session()
        else:
            self.save_photo()

    def update_preview_display(self):
        if self.preview_raw_img is None or not self.showing_preview: return

        alpha = 1.0 + (self.contrast_value / 100.0)
        beta = self.brightness_value
        adjusted_face = cv2.convertScaleAbs(self.preview_raw_img, alpha=alpha, beta=beta)

        bg_white = np.ones_like(adjusted_face) * 255
        mask_condition = self.preview_mask > 0
        final_view = np.where(mask_condition, adjusted_face, bg_white)

        rgb_preview = cv2.cvtColor(final_view, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_preview.shape
        qt_img = QImage(rgb_preview.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_img).scaled(800, 600, Qt.AspectRatioMode.KeepAspectRatio))

    def final_save_action(self):
        """Guarda la composición final en disco"""
        if self.preview_raw_img is None: return

        try:
            # 1. Replicar la mezcla final
            alpha = 1.0 + (self.contrast_value / 100.0)
            beta = self.brightness_value
            adjusted_face = cv2.convertScaleAbs(self.preview_raw_img, alpha=alpha, beta=beta)

            bg_white = np.ones_like(adjusted_face) * 255
            mask_condition = self.preview_mask > 0
            final_img = np.where(mask_condition, adjusted_face, bg_white)

            # 2. Guardar
            filename = f"ID_FINAL_{int(time.time())}.jpg"
            cv2.imwrite(filename, final_img)
            print(f"Foto guardada: {filename}")

            # 3. Reiniciar
            self.reset_session()

        except Exception as e:
            print(f"Error al guardar: {e}")

    def reset_session(self):
        self.showing_preview = False
        self.is_auto_capturing = False
        self.countdown_value = 3
        self.preview_raw_img = None  # Limpiamos memoria

        # Restaurar UI
        self.btn_save_final.setVisible(False)  # Ocultar botón Guardar
        self.btn_capture.setText("CAPTURAR ID")
        self.btn_capture.setEnabled(False)
        self.btn_capture.setStyleSheet(
            "background-color: #444; color: gray; font-weight: bold; font-size: 14px; margin-top: 10px;")

        if not self.thread.isRunning():
            self.thread._run_flag = True
            self.thread.start()

        # Opcional: Resetear sliders al volver a empezar
        self.reset_image_controls()