import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist


class FaceAnalyzer:
    def __init__(self, use_gpu_mode=False):
        self.mp_face_mesh = mp.solutions.face_mesh
        # SI ES CPU: Apagamos refine_landmarks para ganar velocidad (modelo ligero)
        # SI ES GPU: Lo encendemos para máxima precisión (modelo pesado)
        self.refine_iris = use_gpu_mode
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=self.refine_iris,  # Esto activa los puntos del iris
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # --- UMBRALES CALIBRADOS ---
        self.TH_BLUR = 30.0
        self.TH_EAR = 0.20
        self.TH_GAZE = 0.08
        self.TH_BG_VARIANCE = 50.0

        self.YAW_LIMIT = 15
        self.PITCH_LIMIT = 15
        self.ROLL_LIMIT = 15

        # Índices
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

        # Modelo 3D para Postura
        self.POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]
        self.model_points = np.array([
            (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
        ])

    def process(self, image):
        if image is None: return None, {}, {}, False, None
        h, w, _ = image.shape
        img_out = image.copy()

        status = {
            "face_detected": False, "centered": False, "distance": False,
            "pose": False, "gaze": False, "eyes": False, "lighting": False, "sharpness": False,
            "background_ok": False
        }
        metrics = {"blur": 0, "yaw": 0, "pitch": 0, "roll": 0, "brightness": 0, "gaze": 0}

        # NOTA: He borrado la elipse amarilla que estaba aquí al principio.

        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            res = self.face_mesh.process(rgb)
            lms_list = getattr(res, 'multi_face_landmarks', None)

            if not lms_list:
                # Si no hay cara, al menos dibujamos la guía fija sutil
                cv2.ellipse(img_out, (w // 2, int(h * 0.35)), (int(w * 0.14), int(h * 0.20)),
                            0, 0, 360, (100, 100, 100), 1, cv2.LINE_AA)
                return img_out, status, metrics, False, None

            lms = lms_list[0].landmark
            if len(lms) < 468: return img_out, status, metrics, False, None

            status["face_detected"] = True
            pts = np.array([np.multiply([p.x, p.y], [w, h]).astype(int) for p in lms])

            # Coordenadas Bbox
            x1, y1 = np.clip(np.min(pts, axis=0), 0, [w, h])
            x2, y2 = np.clip(np.max(pts, axis=0), 0, [w, h])

            # 1. Centrado
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if abs(cx - w // 2) < w * 0.06 and abs(cy - h * 0.35) < h * 0.08:
                status["centered"] = True

            # 2. Distancia
            area = ((x2 - x1) * (y2 - y1)) / (w * h)
            if 0.12 < area < 0.22:
                status["distance"] = True

            # 3. Postura y Ojos
            p, y, r = self.get_head_pose(lms, w, h)
            metrics.update({"yaw": int(y), "pitch": int(p), "roll": int(r)})
            if abs(y) < 15 and abs(p) < 15 and abs(r) < 12: status["pose"] = True

            l_ear, r_ear = self.ear(pts[self.LEFT_EYE]), self.ear(pts[self.RIGHT_EYE])
            if (l_ear + r_ear) / 2 > self.TH_EAR:
                status["eyes"] = True
                if self.refine_iris and len(lms) > 470: # Protección extra
                    g_ok, g_off = self.check_gaze(lms)
                    status["gaze"] = g_ok
                    metrics["gaze"] = g_off
                else:
                    status["gaze"] = True
                    metrics["gaze"] = 0

            # 4. Calidad ROI y Fondo
            roi = image[y1:y2, x1:x2]
            if roi.size > 0:
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                metrics["brightness"] = int(np.mean(gray_roi))
                if 80 < metrics["brightness"] < 210: status["lighting"] = True

                blur = cv2.Laplacian(gray_roi, cv2.CV_64F).var()
                metrics["blur"] = int(blur)
                if blur > self.TH_BLUR: status["sharpness"] = True

                # Validación de fondo simple
                bg_sample_l = image[10:50, 10:50]
                bg_sample_r = image[10:50, w - 50:w - 10]
                std_l = np.std(bg_sample_l)
                std_r = np.std(bg_sample_r)
                avg_std = (std_l + std_r) / 2
                metrics["bg_std"] = int(avg_std)
                if avg_std < 40: status["background_ok"] = True

            is_ready = all(status.values())

            # --- DIBUJADO PROFESIONAL (NUEVO ESTILO) ---

            # A. GUÍA FIJA (Óvalo Sutil Gris/Blanco)
            # Dibuja la zona ideal con una línea suave (Anti-Aliased)
            cv2.ellipse(img_out, (w // 2, int(h * 0.35)), (int(w * 0.14), int(h * 0.20)),
                        0, 0, 360, (200, 200, 200), 1, cv2.LINE_AA)

            # B. INDICADOR DE ROSTRO (Solo Esquinas / Brackets)
            color = (0, 255, 0) if is_ready else (0, 0, 255) # Verde o Rojo
            thickness = 2
            line_len = 30 # Largo de la "L" de la esquina

            # Esquina Superior Izquierda
            cv2.line(img_out, (x1, y1), (x1 + line_len, y1), color, thickness)
            cv2.line(img_out, (x1, y1), (x1, y1 + line_len), color, thickness)

            # Esquina Superior Derecha
            cv2.line(img_out, (x2, y1), (x2 - line_len, y1), color, thickness)
            cv2.line(img_out, (x2, y1), (x2, y1 + line_len), color, thickness)

            # Esquina Inferior Izquierda
            cv2.line(img_out, (x1, y2), (x1 + line_len, y2), color, thickness)
            cv2.line(img_out, (x1, y2), (x1, y2 - line_len), color, thickness)

            # Esquina Inferior Derecha
            cv2.line(img_out, (x2, y2), (x2 - line_len, y2), color, thickness)
            cv2.line(img_out, (x2, y2), (x2, y2 - line_len), color, thickness)

            return img_out, status, metrics, is_ready, pts

        except Exception as e:
            print(f"Crash prevenido: {e}")
            return img_out, status, metrics, False, None

    def get_head_pose(self, landmarks, w, h):
        img_pts = []
        for idx in self.POSE_LANDMARKS:
            lm = landmarks[idx]
            img_pts.append((lm.x * w, lm.y * h))
        img_pts = np.array(img_pts, dtype=np.float64)

        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")
        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, img_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        # Convertir vector de rotación a matriz de rotación
        rmat, _ = cv2.Rodrigues(rotation_vector)

        # Calcular ángulos de Euler (Pitch, Yaw, Roll) desde la matriz
        # Proyección de la matriz de rotación a ángulos
        # Sy calcula si hay 'Gimbal Lock' (singularidad)
        sy = np.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0])
        singular = sy < 1e-6

        if not singular:
            x = np.arctan2(rmat[2, 1], rmat[2, 2])
            y = np.arctan2(-rmat[2, 0], sy)
            z = np.arctan2(rmat[1, 0], rmat[0, 0])
        else:
            x = np.arctan2(-rmat[1, 2], rmat[1, 1])
            y = np.arctan2(-rmat[2, 0], sy)
            z = 0

        # Convertir radianes a grados
        pitch = x * 180.0 / np.pi
        yaw = y * 180.0 / np.pi
        roll = z * 180.0 / np.pi

        # AJUSTE DE COORDENADAS PARA QUE 0 SEA MIRAR AL FRENTE
        # Dependiendo del modelo 3D, a veces sale desplazado (ej: 180 grados).
        # Lo normalizamos al rango -180 a 180.

        # Pitch: Mirar arriba/abajo. A veces sale invertido.
        # Ajuste empírico básico:
        if pitch > 0:
            pitch = 180 - pitch
        else:
            pitch = -180 - pitch

        # Yaw: Mirar izquierda/derecha.
        # Roll: Inclinar cabeza.

        # Nota: Estos "mapeos" dependen de cómo OpenCV resuelve tu PnP.
        # Si ves valores constantes de 170, réstale 180 aquí mismo.

        return pitch, yaw, roll

    def ear(self, pts):
        return (dist.euclidean(pts[1], pts[5]) + dist.euclidean(pts[2], pts[4])) / (
                    2.0 * dist.euclidean(pts[0], pts[3]))

    def check_gaze(self, lms):
        def get_off(iris, l, r):
            c = (lms[l].x + lms[r].x)/2
            w = abs(lms[r].x - lms[l].x)
            return (lms[iris].x - c)/(w + 1e-6)
        off = (get_off(468, 33, 133) + get_off(473, 362, 263))/2
        return abs(off) < self.TH_GAZE, abs(off)