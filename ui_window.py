import cv2
import time
from PyQt6.QtWidgets import (QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                             QSlider, QGroupBox, QPushButton, QCheckBox, QGridLayout, QApplication)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap

# IMPORTACIONES MODULARES
from core.camera import VideoThread
from core.face_analyzer import FaceAnalyzer
from core.image_processing import ImageProcessor


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema de Captura ID - Proyecto Final PDI")
        self.resize(1250, 750)

        self.analyzer = FaceAnalyzer()
        self.thread = VideoThread(camera_index=0)

        self.current_processed_frame = None
        self.brightness_value = 0
        self.contrast_value = 0
        self.check_labels = {}
        self.last_valid_pts = None

        # Bandera de modo debug
        self.debug_mode = False

        self.init_ui()

        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.start()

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

        # --- SECCIONES DEL PANEL ---
        self.setup_image_controls()
        self.setup_checklist_controls()
        self.setup_debug_panel()  # <--- Nuevo panel de debug

    def setup_image_controls(self):
        group = QGroupBox("1. Ajustes de Imagen")
        layout = QVBoxLayout()

        layout.addWidget(QLabel("Brillo:"))
        self.slider_brightness = QSlider(Qt.Orientation.Horizontal)
        self.slider_brightness.setRange(-100, 100)
        self.slider_brightness.valueChanged.connect(lambda v: setattr(self, 'brightness_value', v))
        layout.addWidget(self.slider_brightness)

        layout.addWidget(QLabel("Contraste:"))
        self.slider_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slider_contrast.setRange(-100, 100)
        self.slider_contrast.valueChanged.connect(lambda v: setattr(self, 'contrast_value', v))
        layout.addWidget(self.slider_contrast)

        # Toggle para Debug
        self.chk_debug = QCheckBox("Activar Modo Depuración / Calibración")
        self.chk_debug.setStyleSheet("color: orange; font-weight: bold; margin-top: 10px;")
        self.chk_debug.toggled.connect(self.toggle_debug_view)
        layout.addWidget(self.chk_debug)

        group.setLayout(layout)
        self.controls_layout.addWidget(group)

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

        self.btn_capture = QPushButton("CAPTURAR ID")
        self.btn_capture.setMinimumHeight(50)
        self.btn_capture.setStyleSheet(
            "background-color: #444; color: gray; font-weight: bold; font-size: 14px; margin-top: 10px;")
        self.btn_capture.setEnabled(False)
        self.btn_capture.clicked.connect(self.save_photo)
        layout.addWidget(self.btn_capture)

        group.setLayout(layout)
        self.controls_layout.addWidget(group)

    def setup_debug_panel(self):
        """Crea el panel oculto con los datos crudos"""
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

    def toggle_debug_view(self, checked):
        self.debug_mode = checked
        self.debug_group.setVisible(checked)

    def update_image(self, cv_img):
        try:
            if cv_img is None: return

            # 1. PDI Manual
            alpha = 1.0 + (self.contrast_value / 50.0)
            beta = self.brightness_value
            processed_img = cv2.convertScaleAbs(cv_img, alpha=alpha, beta=beta)

            # 2. Análisis
            analyzed_img, status, metrics, is_ready, pts = self.analyzer.process(processed_img)

            # 3. Actualizar UI General
            self.update_checklist_ui(status)

            # 4. MODO DEBUG (Protegido contra crashes)
            if self.debug_mode and metrics:
                # Usamos try/except individual para cada label por si acaso
                try:
                    self.lbl_yaw.setText(f"Yaw: {metrics.get('yaw', 0)}°")
                    self.lbl_pitch.setText(f"Pitch: {metrics.get('pitch', 0)}°")
                    self.lbl_roll.setText(f"Roll: {metrics.get('roll', 0)}°")
                    self.lbl_blur.setText(f"Blur: {metrics.get('blur', 0)}")
                    self.lbl_light.setText(f"Luz: {metrics.get('brightness', 0)}")
                    # Mostramos la nueva métrica de fondo para calibrar
                    self.lbl_gaze.setText(f"BG Std: {metrics.get('bg_std', 0)}")
                except Exception as e:
                    print(f"Error actualizando labels de debug: {e}")

            # 5. Lógica del Botón
            if is_ready:
                self.current_processed_frame = processed_img
                self.last_valid_pts = pts
                self.btn_capture.setEnabled(True)
                self.btn_capture.setStyleSheet(
                    "background-color: #28a745; color: white; font-weight: bold; font-size: 14px; margin-top: 10px;")
            else:
                self.current_processed_frame = None
                self.btn_capture.setEnabled(False)
                self.btn_capture.setStyleSheet(
                    "background-color: #444; color: gray; font-weight: bold; font-size: 14px; margin-top: 10px;")

            # 6. Renderizado final con validación de dimensiones
            if analyzed_img is not None:
                rgb_image = cv2.cvtColor(analyzed_img, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                qt_img = QImage(rgb_image.data, w, h, ch * w, QImage.Format.Format_RGB888)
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
        if self.current_processed_frame is None:
            return

        try:
            # Deshabilitamos el botón temporalmente para evitar doble click
            self.btn_capture.setEnabled(False)
            self.btn_capture.setText("PROCESANDO...")
            QApplication.processEvents()  # Forzar a la UI a mostrar el cambio

            from core.image_processing import ImageProcessor
            processor = ImageProcessor()

            # Copiamos el frame para que el hilo de la cámara no lo pise
            frame_to_save = self.current_processed_frame.copy()
            face_pts = self.last_valid_pts.copy()

            final_photo = processor.process_id_photo(frame_to_save, face_pts)

            if final_photo is not None:
                filename = f"ID_{int(time.time())}.jpg"
                cv2.imwrite(filename, final_photo)
                self.btn_capture.setText("¡EXITO! GUARDADO")
            else:
                self.btn_capture.setText("ERROR EN PROCESADO")

            # Restaurar después de un momento
            QTimer.singleShot(2000, self.reset_capture_button)

        except Exception as e:
            print(f"Error al guardar: {e}")
            self.btn_capture.setText("CRASH AL GUARDAR")
            QTimer.singleShot(2000, self.reset_capture_button)

    def reset_capture_button(self):
        self.btn_capture.setText("CAPTURAR ID")
        # El estado Enabled se actualizará solo en el siguiente update_image

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()