"""Simulation de conditions d'éclairage / prise de vue (augmentation et test de robustesse)."""
import cv2
import numpy as np

CONDITIONS = ('original', 'faible_lumiere', 'surexposee', 'lumiere_chaude', 'lumiere_froide',
              'ombre_laterale', 'flou', 'rotation', 'zoom')


def apply_condition(rgb, kind):
    img = np.asarray(rgb, dtype=np.uint8)
    f = img.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    if kind == 'original':
        return img.copy()
    if kind == 'faible_lumiere':
        f = np.power(f, 1.6) * 0.65
    elif kind == 'surexposee':
        f = np.clip(np.power(f, 0.65) * 1.15 + 0.08, 0, 1)
    elif kind == 'lumiere_chaude':
        f = f * np.array([1.15, 1.0, 0.82], np.float32)
    elif kind == 'lumiere_froide':
        f = f * np.array([0.85, 1.0, 1.16], np.float32)
    elif kind == 'ombre_laterale':
        ramp = np.linspace(1.0, 0.45, w, dtype=np.float32)[None, :, None]
        f = f * ramp
    elif kind == 'flou':
        return cv2.GaussianBlur(img, (0, 0), max(h, w) / 120.0 + 1.5)
    elif kind == 'rotation':
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif kind == 'zoom':
        dx, dy = int(w * 0.1), int(h * 0.1)
        return cv2.resize(img[dy:h - dy, dx:w - dx], (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(f'Condition inconnue : {kind}')
    return np.uint8(np.clip(f, 0, 1) * 255)
