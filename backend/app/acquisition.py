"""Étape 1 — contrôle des conditions d'acquisition (éclairage, netteté, dominante couleur).

Ne modifie pas l'image : produit un diagnostic et des avertissements, car les règles
OpenCV et le CNN sont sensibles à l'éclairage.
"""
import cv2
import numpy as np


def assess_image_quality(rgb):
    h, w = rgb.shape[:2]
    scale = 512.0 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    over = float(np.mean(gray >= 247) * 100)
    under = float(np.mean(gray <= 12) * 100)
    means = small.reshape(-1, 3).mean(axis=0)
    cast = float((means.max() - means.min()) / max(means.mean(), 1e-6))
    warnings = []
    if brightness < 60 or under > 25:
        lighting = 'sous-exposée'; warnings.append('Image sombre : les zones foncées peuvent être confondues avec des défauts.')
    elif brightness > 200 or over > 20:
        lighting = 'sur-exposée'; warnings.append('Image très claire : des défauts peuvent être effacés par la surexposition.')
    else:
        lighting = 'correcte'
    if contrast < 25:
        warnings.append('Contraste faible : segmentation du fruit moins fiable.')
    if sharpness < 40:
        warnings.append('Image floue : texture et défauts mal mesurés.')
    if min(h, w) < 160:
        warnings.append('Résolution faible (< 160 px) : analyse dégradée.')
    return {'width': int(w), 'height': int(h), 'brightness': round(brightness, 1),
            'contrast': round(contrast, 1), 'sharpness': round(sharpness, 1),
            'overexposed_percent': round(over, 1), 'underexposed_percent': round(under, 1),
            'color_cast': round(cast, 3), 'lighting': lighting,
            'ok': not warnings, 'warnings': warnings}
