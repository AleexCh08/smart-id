import cv2
import mediapipe as mp
import numpy as np


class ImageProcessor:
    def __init__(self):
        self.mp_selfie = mp.solutions.selfie_segmentation
        self.segmenter = self.mp_selfie.SelfieSegmentation(model_selection=0)

    def get_preview_data(self, image, face_pts):
        if image is None or face_pts is None: return None, None

        try:
            # 1. Generar Máscara
            results = self.segmenter.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            mask = results.segmentation_mask

            # Refinar máscara
            mask = cv2.GaussianBlur(mask, (9, 9), 0)
            _, mask_thresh = cv2.threshold(mask, 0.5, 1, cv2.THRESH_BINARY)
            kernel = np.ones((5, 5), np.uint8)
            mask_thresh = cv2.morphologyEx(mask_thresh, cv2.MORPH_OPEN, kernel)
            mask_3ch = np.stack((mask_thresh,) * 3, axis=-1) * 255
            mask_3ch = mask_3ch.astype(np.uint8)

            # 2. Recortar (Ahora dentro del try para evitar crashes)
            raw_crop = self.crop_centered_id(image, face_pts, pad_value=[0, 0, 0])
            mask_crop = self.crop_centered_id(mask_3ch, face_pts, pad_value=[0, 0, 0])

            return raw_crop, mask_crop

        except Exception as e:
            print(f"Error en ImageProcessing: {e}")
            return None, None

    def crop_centered_id(self, image, pts, pad_value=[255, 255, 255]):
        h, w, _ = image.shape

        # Bounding Box
        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)
        face_w = x_max - x_min
        face_cx = (x_min + x_max) // 2
        face_cy = (y_min + y_max) // 2

        # Dimensiones 3:4
        crop_w = int(face_w / 0.45)
        crop_h = int(crop_w * (4 / 3))

        x1 = face_cx - (crop_w // 2)
        x2 = x1 + crop_w
        y1 = face_cy - int(crop_h * 0.45)
        y2 = y1 + crop_h

        # Padding
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        padded_img = cv2.copyMakeBorder(
            image, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=pad_value
        )

        new_x1 = x1 + pad_left
        new_y1 = y1 + pad_top
        new_x2 = new_x1 + crop_w
        new_y2 = new_y1 + crop_h

        final_crop = padded_img[new_y1:new_y2, new_x1:new_x2]

        # Interpolación de alta calidad
        return cv2.resize(final_crop, (600, 800), interpolation=cv2.INTER_LANCZOS4)