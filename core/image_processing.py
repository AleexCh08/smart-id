import cv2
import mediapipe as mp
import numpy as np


class ImageProcessor:
    def __init__(self):
        # Una sola instancia de segmentación (pesa poco)
        self.mp_selfie = mp.solutions.selfie_segmentation
        self.segmenter = self.mp_selfie.SelfieSegmentation(model_selection=0)

    def process_id_photo(self, image, face_pts):
        if image is None or face_pts is None: return None
        h, w, _ = image.shape

        # 1. Fondo Blanco (Segmentación + PDI)
        try:
            results = self.segmenter.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            mask = results.segmentation_mask

            # Refinamiento de máscara (PDI: Blur + Threshold)
            mask = cv2.GaussianBlur(mask, (9, 9), 0)
            _, mask_thresh = cv2.threshold(mask, 0.5, 1, cv2.THRESH_BINARY)

            # PDI: Aplicar erosión/dilatación para limpiar bordes del cabello
            kernel = np.ones((5, 5), np.uint8)
            mask_thresh = cv2.morphologyEx(mask_thresh, cv2.MORPH_OPEN, kernel)

            condition = np.stack((mask_thresh,) * 3, axis=-1) > 0.5
            bg = np.ones(image.shape, dtype=np.uint8) * 255
            no_bg_img = np.where(condition, image, bg)
        except:
            no_bg_img = image  # Fallback si falla la segmentación

        # 2. PDI: Mejora de Imagen (Auto-contraste / CLAHE)
        # Esto hace que la foto se vea profesional (evita sombras duras en la cara)
        #lab = cv2.cvtColor(no_bg_img, cv2.COLOR_BGR2LAB)
        #l, a, b = cv2.split(lab)
        #clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        #cl = clahe.apply(l)
        #enhanced_img = cv2.merge((cl, a, b))
        #enhanced_img = cv2.cvtColor(enhanced_img, cv2.COLOR_LAB2BGR)

        # Recorte 3:4
        return self.crop_centered_id(no_bg_img, face_pts)

    def crop_centered_id(self, image, pts):
        h, w, _ = image.shape

        # Obtener Bounding Box de la cara
        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)
        face_w = x_max - x_min
        face_h = y_max - y_min

        # Centro de la cara (PDI: Usamos el promedio de los puntos para estabilidad)
        face_cx = (x_min + x_max) // 2
        face_cy = (y_min + y_max) // 2

        # --- CÁLCULO DE DIMENSIONES ID (3:4) ---
        # Queremos que la cara ocupe aproximadamente el 45% del ancho para ver hombros
        crop_w = int(face_w / 0.45)
        crop_h = int(crop_w * (4 / 3))

        # Definir coordenadas iniciales (pueden ser negativas si estamos cerca del borde)
        x1 = face_cx - (crop_w // 2)
        x2 = x1 + crop_w
        # En fotos ID, los ojos están arriba. Ponemos el centro de la cara al 45% del alto total.
        y1 = face_cy - int(crop_h * 0.45)
        y2 = y1 + crop_h

        # --- PDI: MANEJO DE BORDES (PADDING) ---
        # Si el recorte se sale de la imagen (ej: x1 < 0), creamos un lienzo blanco
        # extendido para que el hombro no se vea cortado.

        # Calculamos cuánto relleno necesitamos en cada lado
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        # Aplicamos el relleno blanco a la imagen original (PDI: copyMakeBorder)
        padded_img = cv2.copyMakeBorder(
            image, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=[255, 255, 255]
        )

        # Ajustamos las coordenadas para la imagen con padding
        new_x1 = x1 + pad_left
        new_y1 = y1 + pad_top
        new_x2 = new_x1 + crop_w
        new_y2 = new_y1 + crop_h

        # Recorte final (garantizado 3:4 y centrado en la cara)
        final_crop = padded_img[new_y1:new_y2, new_x1:new_x2]

        return cv2.resize(final_crop, (600, 800), interpolation=cv2.INTER_LANCZOS4)