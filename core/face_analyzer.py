import cv2
import mediapipe as mp
import numpy as np
import time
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

        # DETECTOR DE MANOS
        self.mp_hands = mp.solutions.hands
        self.hands_detector = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2, # Detectamos 2 manos
            min_detection_confidence=0.2,
            min_tracking_confidence=0.2,
            model_complexity=0
        )

        # Variables para optimización
        self.frame_count = 0
        self.last_hands_detected = False
        self.cached_hands_landmarks = None

        # UMBRALES CALIBRADOS
        self.TH_BLUR = 3.0
        self.TH_EAR = 0.20
        self.TH_GAZE = 0.08
        self.TH_MOUTH = 0.30
        self.TH_SMILE = 0.40
        self.TH_FROWN = 0.70
        self.TH_EYEBROW = 0.12
        self.TH_BG_STD = 60.0
        self.TH_OCCLUSION = 50.0
        self.TH_LIGHT_UNIFORM = 40.0
        self.TH_AREA_MIN = 0.12
        self.TH_AREA_MAX = 0.22

        self.YAW_LIMIT = 15
        self.PITCH_LIMIT = 15
        self.ROLL_LIMIT = 12

        # --- CARGA Y CACHÉ DE ASSET DE GUÍA ---
        self.guide_img = None
        # Cache para versiones pre-renderizadas (evita cálculos por frame)
        self._guide_cache = {
            "last_w": 0, "last_h": 0, 
            "mask": None,      # Máscara binaria (uint8)
            "inv_mask": None,  # Máscara invertida (uint8)
            "tinted_green": None, # Versión pre-coloreada verde
            "tinted_red": None,   # Versión pre-coloreada roja
            "tinted_white": None  # Versión original blanca
        }
        
        try:
            # Buscamos en assets/guide.png
            import os
            base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            asset_path = os.path.join(base_path, "assets", "guide.png")
            if os.path.exists(asset_path):
                self.guide_img = cv2.imread(asset_path, cv2.IMREAD_UNCHANGED)
        except Exception as e:
            print(f"Error cargando guía: {e}")

        # Índices
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]
        self.MOUTH = [61, 291, 13, 14] # Esquinas y labios internos (arriba, abajo)

        # Modelo 3D para Postura
        self.POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]
        self.model_points = np.array([
            (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
        ])

    def set_thresholds(self, thresholds: dict):
        if "blur" in thresholds: self.TH_BLUR = thresholds["blur"]
        if "ear" in thresholds: self.TH_EAR = thresholds["ear"]
        if "gaze" in thresholds: self.TH_GAZE = thresholds["gaze"]
        if "mouth" in thresholds: self.TH_MOUTH = thresholds["mouth"]
        if "smile" in thresholds: self.TH_SMILE = thresholds["smile"]
        if "frown" in thresholds: self.TH_FROWN = thresholds["frown"]
        if "eyebrow" in thresholds: self.TH_EYEBROW = thresholds["eyebrow"]
        if "bg" in thresholds: self.TH_BG_STD = thresholds["bg"]
        if "occlusion" in thresholds: self.TH_OCCLUSION = thresholds["occlusion"]
        if "dist_min" in thresholds: self.TH_AREA_MIN = thresholds["dist_min"]
        if "dist_max" in thresholds: self.TH_AREA_MAX = thresholds["dist_max"]
        if "yaw" in thresholds: self.YAW_LIMIT = thresholds["yaw"]
        if "pitch" in thresholds: self.PITCH_LIMIT = thresholds["pitch"]
        if "roll" in thresholds: self.ROLL_LIMIT = thresholds["roll"]

    def process(self, image):
        if image is None: return None, {}, {}, False, None
        h, w, _ = image.shape
        img_out = image.copy()

        self.frame_count += 1

        status = {
            "face_detected": False, "centered": False, "distance": False,
            "pose": False, "gaze": False, "eyes": False, "mouth": False,
            "no_hands": True, "no_occlusion": False, "neutral_exp": False,
            "lighting": False, "lighting_uniform": False, "sharpness": False, "background_ok": False
        }
        metrics = {"blur": 0, "yaw": 0, "pitch": 0, "roll": 0, "brightness": 0, "lighting_dev": 0, "gaze": 0, "mouth": 0}

        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if self.frame_count % 5 == 0:
                hands_res = self.hands_detector.process(rgb) # Procesar manos
                self.last_hands_detected = False
                self.cached_hands_landmarks = hands_res.multi_hand_landmarks

            res = self.face_mesh.process(rgb)
            lms_list = getattr(res, 'multi_face_landmarks', None)

            if not lms_list:
                # Si no hay cara, al menos dibujamos la guía fija sutil
                self.draw_face_guide(img_out, w, h, (100, 100, 100), 1)
                return img_out, status, metrics, False, None

            lms = lms_list[0].landmark
            if len(lms) < 468: return img_out, status, metrics, False, None

            status["face_detected"] = True
            pts = np.array([np.multiply([p.x, p.y], [w, h]).astype(int) for p in lms])

            # Coordenadas Bbox
            x1, y1 = np.clip(np.min(pts, axis=0), 0, [w, h])
            x2, y2 = np.clip(np.max(pts, axis=0), 0, [w, h])

            # Validar manos
            hands_on_face = False
            if hasattr(self, 'cached_hands_landmarks') and self.cached_hands_landmarks:
                for hand_lms in self.cached_hands_landmarks:
                    for h_lm in hand_lms.landmark:
                        hx, hy = int(h_lm.x * w), int(h_lm.y * h)
                        pad = 30
                        if (x1 - pad) < hx < (x2 + pad) and (y1 - pad) < hy < (y2 + pad):
                            hands_on_face = True
                            break
                    if hands_on_face: break

            if hands_on_face:
                status["no_hands"] = False
            else:
                status["no_hands"] = True

            # Verificar oclusión
            try:
                ref_indices = [10, 234, 454]
                ref_chroma = []  # Almacenaremos solo (Cr, Cb)

                for idx in ref_indices:
                    px, py = pts[idx]
                    region = image[py - 2:py + 3, px - 2:px + 3]  # Muestreo 5x5
                    if region.size > 0:
                        ycrcb = cv2.cvtColor(region, cv2.COLOR_BGR2YCrCb)
                        mean_color = np.mean(ycrcb, axis=(0, 1))
                        ref_chroma.append(mean_color[1:])

                # Promedio de la piel base (Solo Color, sin Brillo)
                if ref_chroma:
                    skin_base = np.mean(ref_chroma, axis=0)
                else:
                    skin_base = np.array([0, 0])

                # Zonas de Riesgo: Nariz, Boca, Barbilla
                risk_indices = [1, 13, 152]
                max_diff = 0

                for idx in risk_indices:
                    px, py = pts[idx]
                    region = image[py - 2:py + 3, px - 2:px + 3]
                    if region.size > 0:
                        ycrcb_risk = cv2.cvtColor(region, cv2.COLOR_BGR2YCrCb)
                        risk_chroma = np.mean(ycrcb_risk, axis=(0, 1))[1:]  # Solo Cr, Cb

                        # Distancia Euclidiana solo en el plano de color
                        diff = np.linalg.norm(skin_base - risk_chroma)
                        if diff > max_diff:
                            max_diff = diff

                metrics["occlusion_diff"] = int(max_diff)
                if max_diff < (self.TH_OCCLUSION * 0.4):  # Ajuste automático de escala
                    status["no_occlusion"] = True
                else:
                    status["no_occlusion"] = False

            except Exception as e:
                print(f"Error Oclusión: {e}")
                status["no_occlusion"] = True

            # 1. Centrado
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if abs(cx - w // 2) < w * 0.06 and abs(cy - h * 0.35) < h * 0.08:
                status["centered"] = True

            # 2. Distancia
            area = ((x2 - x1) * (y2 - y1)) / (w * h)
            metrics["area"] = round(area, 3)
            if self.TH_AREA_MIN < area < self.TH_AREA_MAX:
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

            # 3.5 Boca Cerrada
            m_ratio = self.mouth_ratio(pts[self.MOUTH])
            metrics["mouth"] = round(m_ratio, 3)
            if m_ratio < self.TH_MOUTH: status["mouth"] = True

            # 3.6 Expresión Neutra (Análisis Morfológico)
            # A. SONRISA (Expansión horizontal)
            d_mouth_w = dist.euclidean(pts[61], pts[291])
            d_face_w = dist.euclidean(pts[234], pts[454])
            smile_ratio = d_mouth_w / (d_face_w + 1e-6)

            # B. CEÑO FRUNCIDO (Contracción de cejas internas)
            # 107 y 336 son los extremos internos de las cejas. 133 y 362 los lagrimales (referencia)
            d_inner_brows = dist.euclidean(pts[107], pts[336])
            d_eyes_inner = dist.euclidean(pts[133], pts[362])
            frown_ratio = d_inner_brows / (d_eyes_inner + 1e-6)

            # C. CEJAS LEVANTADAS (Expansión vertical superior)
            # 105 y 334 (centro ceja), 159 y 386 (centro superior ojo). 10 y 152 (alto de cara)
            d_brow_eye_l = dist.euclidean(pts[105], pts[159])
            d_brow_eye_r = dist.euclidean(pts[334], pts[386])
            avg_brow_h = (d_brow_eye_l + d_brow_eye_r) / 2.0
            d_face_h = dist.euclidean(pts[10], pts[152])
            eyebrow_ratio = avg_brow_h / (d_face_h + 1e-6)

            # Guardamos para modo debug
            metrics["smile"] = round(smile_ratio, 3)
            metrics["frown"] = round(frown_ratio, 3)
            metrics["eyebrow"] = round(eyebrow_ratio, 3)

            # VERIFICACIÓN UNIFICADA:
            # 1. No sonreír (< TH_SMILE)
            # 2. No fruncir (> TH_FROWN, porque al fruncir se acercan y el ratio baja)
            # 3. No asombrarse (< TH_EYEBROW, porque al asombrarse se alejan y el ratio sube)
            if (smile_ratio < self.TH_SMILE) and (frown_ratio > self.TH_FROWN) and (eyebrow_ratio < self.TH_EYEBROW):
                status["neutral_exp"] = True
            else:
                status["neutral_exp"] = False

            # 4. Calidad ROI y Fondo
            roi = image[y1:y2, x1:x2]
            if roi.size > 0:
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

                hist = cv2.calcHist([gray_roi], [0], None, [256], [0, 256])
                total_pixels = gray_roi.size

                dark_pixels = np.sum(hist[:10])
                bright_pixels = np.sum(hist[250:])

                dark_ratio = dark_pixels / total_pixels
                bright_ratio = bright_pixels / total_pixels

                metrics["brightness"] = int(np.mean(gray_roi))
                if dark_ratio < 0.15 and bright_ratio < 0.15 and 60 < metrics["brightness"] < 220:
                    status["lighting"] = True
                else:
                    status["lighting"] = False

                h_roi, w_roi = gray_roi.shape
                left_half = gray_roi[:, :w_roi // 2]
                right_half = gray_roi[:, w_roi // 2:]

                l_mean = np.mean(left_half)
                r_mean = np.mean(right_half)
                diff_light = abs(l_mean - r_mean)

                metrics["lighting_dev"] = int(diff_light)

                if diff_light < self.TH_LIGHT_UNIFORM:
                    status["lighting_uniform"] = True
                else:
                    status["lighting_uniform"] = False

                blurred_roi = cv2.GaussianBlur(gray_roi, (3, 3), 0)
                laplacian_var = cv2.Laplacian(blurred_roi, cv2.CV_64F).var()

                metrics["blur"] = int(laplacian_var)

                if metrics["blur"] > self.TH_BLUR:
                    status["sharpness"] = True

                # Validación de fondo simple
                bg_sample_l = image[10:50, 10:50]
                bg_sample_r = image[10:50, w - 50:w - 10]
                std_l = np.std(bg_sample_l)
                std_r = np.std(bg_sample_r)
                avg_std = (std_l + std_r) / 2
                metrics["bg_std"] = int(avg_std)
                if avg_std < self.TH_BG_STD: status["background_ok"] = True

            is_ready = all(status.values())

            # --- DIBUJADO PROFESIONAL (NUEVO ESTILO) ---

            # A. GUÍA DINÁMICA (UNA ÚNICA LLAMADA)
            overlay_color = (76, 175, 80) if is_ready else (200, 200, 200)
            overlay_thick = 3 if is_ready else 1
            
            self.draw_face_guide(img_out, w, h, overlay_color, overlay_thick)

            # B. INDICADOR DE ROSTRO (Brackets Animados)
            color = (76, 175, 80) if is_ready else (0, 0, 255) # Verde o Rojo
            thickness = 2
            line_len = 30 # Largo de la "L" de la esquina
            
            # Añadimos un pequeño offset si no está listo para "buscar" el rostro
            off = 0 if is_ready else int(np.sin(time.time() * 10) * 3)
            x1, y1, x2, y2 = x1-off, y1-off, x2+off, y2+off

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

    def mouth_ratio(self, pts):
        # Distancia entre labios internos vs ancho de boca
        d_v = dist.euclidean(pts[2], pts[3])
        d_h = dist.euclidean(pts[0], pts[1])
        return d_v / (d_h + 1e-6)

    def draw_face_guide(self, img, w, h, color, thickness):
        """Dibuja una guía estilo HUD o asset pre-renderizado (Ultra Optimizado)."""
        cx, cy = w // 2, int(h * 0.35)
        base = min(w, h)
        rx, ry = int(base * 0.18), int(base * 0.18 * 1.4)
        
        guide = self.guide_img
        if guide is not None:
            try:
                # 1. CÁLCULO DE DIMENSIONES (Solo para verificar si cache es válido)
                gh_raw, gw_raw = guide.shape[:2]
                asset_aspect = gw_raw / gh_raw
                render_h = int(h * 0.85)
                render_w = int(render_h * asset_aspect)
                if render_w > w * 0.9:
                    render_w = int(w * 0.9)
                    render_h = int(render_w / asset_aspect)

                # 2. RE-VALIDAR CACHÉ (Solo si cambia el tamaño del viewport)
                cache = self._guide_cache
                if cache["last_w"] != render_w or cache["last_h"] != render_h:
                    resized = cv2.resize(guide, (render_w, render_h), interpolation=cv2.INTER_AREA)
                    if resized.shape[2] == 4:
                        # Extraer alpha y crear máscara binaria
                        _, _, _, a = cv2.split(resized)
                        _, mask_bin = cv2.threshold(a, 10, 255, cv2.THRESH_BINARY)
                        
                        # Pre-renderizar versiones de colores
                        # Esto se hace solo UNA vez cuando cambia el tamaño de la ventana
                        bg_black = np.zeros((render_h, render_w, 3), dtype=np.uint8)
                        
                        # Generamos las versiones coloreadas
                        cache["tinted_green"] = cv2.bitwise_and(np.full_like(bg_black, (76, 175, 80)), np.full_like(bg_black, (255,255,255)), mask=mask_bin)
                        cache["tinted_red"] = cv2.bitwise_and(np.full_like(bg_black, (50, 50, 200)), np.full_like(bg_black, (255,255,255)), mask=mask_bin)
                        cache["tinted_white"] = cv2.bitwise_and(resized[:,:,:3], resized[:,:,:3], mask=mask_bin)
                        
                        cache["mask"] = mask_bin
                        cache["inv_mask"] = cv2.bitwise_not(mask_bin)
                    else:
                        cache["tinted_white"] = resized
                        cache["mask"] = None
                    
                    cache["last_w"], cache["last_h"] = render_w, render_h

                # 3. DETERMINAR COLOR (Selección de buffer pre-renderizado)
                # color es (B, G, R). Buscamos coincidencias con verde/rojo comunes
                if color[1] > color[2]: # Predomina Verde
                    asset_to_draw = cache["tinted_green"]
                elif color[2] > color[1]: # Predomina Rojo
                    asset_to_draw = cache["tinted_red"]
                else:
                    asset_to_draw = cache["tinted_white"]

                # 4. POSICIONAMIENTO Y DIBUJADO (Bitwise - Muy Rápido)
                head_ratio = 0.35
                y1, x1 = cy - int(render_h * head_ratio), cx - render_w // 2
                y1_s, y2_s = max(0, y1), min(h, y1 + render_h)
                x1_s, x2_s = max(0, x1), min(w, x1 + render_w)
                
                if y2_s > y1_s and x2_s > x1_s:
                    ay1, ax1 = y1_s - y1, x1_s - x1
                    ay2, ax2 = ay1 + (y2_s - y1_s), ax1 + (x2_s - x1_s)
                    
                    roi = img[y1_s:y2_s, x1_s:x2_s]
                    if cache["mask"] is not None:
                        m_inv = cache["inv_mask"][ay1:ay2, ax1:ax2]
                        a_roi = asset_to_draw[ay1:ay2, ax1:ax2]
                        
                        # Operación Bitwise: Limpia fondo y suma asset
                        # background = (roi & ~mask) + asset
                        roi_bg = cv2.bitwise_and(roi, roi, mask=m_inv)
                        img[y1_s:y2_s, x1_s:x2_s] = cv2.add(roi_bg, a_roi)
                    else:
                        cv2.addWeighted(roi, 0.5, asset_to_draw[ay1:ay2, ax1:ax2], 0.5, 0, dst=roi)
                    return
            except Exception as e:
                print(f"Error renderizando guía: {e}")

        # 5. FALLBACK: BRACKETS HUD
        # Reemplazamos las elipses por esquinas estilizadas "HUD"
        sc_len = int(base * 0.04) # Longitud de los brackets
        
        # --- ESQUINAS SUPERIORES (Frente) ---
        # Izquierda
        cv2.line(img, (cx - rx, cy - ry), (cx - rx + sc_len, cy - ry), color, thickness + 1)
        cv2.line(img, (cx - rx, cy - ry), (cx - rx, cy - ry + sc_len), color, thickness + 1)
        # Derecha
        cv2.line(img, (cx + rx, cy - ry), (cx + rx - sc_len, cy - ry), color, thickness + 1)
        cv2.line(img, (cx + rx, cy - ry), (cx + rx, cy - ry + sc_len), color, thickness + 1)

        # --- ESQUINAS INFERIORES (Mandíbula) ---
        # Izquierda
        cv2.line(img, (cx - rx, cy + ry), (cx - rx + sc_len, cy + ry), color, thickness + 1)
        cv2.line(img, (cx - rx, cy + ry), (cx - rx, cy + ry - sc_len), color, thickness + 1)
        # Derecha
        cv2.line(img, (cx + rx, cy + ry), (cx + rx - sc_len, cy + ry), color, thickness + 1)
        cv2.line(img, (cx + rx, cy + ry), (cx + rx, cy + ry - sc_len), color, thickness + 1)

        # 2. GUIA DE HOMBROS (Líneas horizontales sutiles)
        sh_y = int(cy + ry * 1.5)
        sh_x_ext = int(rx * 1.8)
        cv2.line(img, (cx - sh_x_ext, sh_y), (cx - rx, sh_y), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx + rx, sh_y), (cx + sh_x_ext, sh_y), color, 1, cv2.LINE_AA)

        # 3. MARCAS LATERALES (Estilo HUD técnico)
        dash_len = 5
        cv2.line(img, (cx - rx - 10, cy), (cx - rx, cy), color, 1)
        cv2.line(img, (cx + rx, cy), (cx + rx + 10, cy), color, 1)

    def draw_countdown_ring(self, img, w, h, progress):
        """Anillo de progreso circular."""
        cx, cy = w // 2, int(h * 0.35)
        base = min(w, h)
        r = int(base * 0.22) # Un poco más grande que el rostro
        
        # Fondo del anillo (gris sutil)
        cv2.circle(img, (cx, cy), r, (50, 50, 50), 4, cv2.LINE_AA)
        
        # Círculo de progreso (verde brillante)
        angle = int(360 * progress)
        cv2.ellipse(img, (cx, cy), (r, r), -90, 0, angle, (76, 175, 80), 6, cv2.LINE_AA)

    def check_gaze(self, lms):
        def get_off(iris, l, r):
            c = (lms[l].x + lms[r].x)/2
            w = abs(lms[r].x - lms[l].x)
            return (lms[iris].x - c)/(w + 1e-6)
        off = (get_off(468, 33, 133) + get_off(473, 362, 263))/2
        return abs(off) < self.TH_GAZE, abs(off)