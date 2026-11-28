"""Segmentation de pomme et zones visuellement atypiques (heuristiques, non annotations).

Même implémentation utilisée dans le notebook corrigé. L'estimation des régions
ne constitue PAS une preuve de pourriture. Conçue pour 1 fruit / photo ; les scènes
complexes exigent une segmentation supervisée.
"""
import cv2
import numpy as np


def _ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _largest(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[index, cv2.CC_STAT_AREA] < 300:
        return None
    return np.uint8(labels == index) * 255


def _fruit_mask(rgb):
    """GrabCut initialisé par couleur + échantillons sûrs du bord de l'image.

    Évite de confondre un grand aplat sombre d'arrière-plan avec une zone de défaut.
    La silhouette est une approximation, pas un masque annoté.
    """
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    # Le fond est estimé sur une bordure de 6 % (fonds variés mieux que blanc pur).
    bw = max(5, min(h, w) // 16)
    border_pixels = np.concatenate((rgb[:bw].reshape(-1, 3),
                                    rgb[-bw:].reshape(-1, 3),
                                    rgb[:, :bw].reshape(-1, 3),
                                    rgb[:, -bw:].reshape(-1, 3))).astype(np.float32)
    bg = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg, axis=2)
    # Favoriser les objets colorés, sans inclure automatiquement toutes les ombres.
    seed = np.uint8(((sat > 48) & (dist > 38)) | (dist > 88)) * 255
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, _ellipse(3))
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, _ellipse(7))
    fg = _largest(seed)
    if fg is None:
        return None
    # Remplir seulement les trous internes de la composante principale.
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    # Le premier plan sûr est loin des bords (évite d'imposer l'ombre comme fruit).
    sure_fg = cv2.erode(filled, _ellipse(19))
    sure_bg = cv2.dilate(filled, _ellipse(25)) == 0
    gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc[filled > 0] = cv2.GC_PR_FGD
    gc[sure_bg] = cv2.GC_BGD
    gc[sure_fg > 0] = cv2.GC_FGD
    # Bord de l'image certain arrière-plan : hypothèse d'une pomme entière centrée.
    gc[:3, :] = cv2.GC_BGD; gc[-3:, :] = cv2.GC_BGD
    gc[:, :3] = cv2.GC_BGD; gc[:, -3:] = cv2.GC_BGD
    if not np.any(gc == cv2.GC_FGD):
        return filled
    try:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None,
                    np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    3, cv2.GC_INIT_WITH_MASK)
        refined = np.uint8((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)) * 255
        refined = _largest(refined)
        if refined is not None:
            return cv2.morphologyEx(refined, cv2.MORPH_CLOSE, _ellipse(5))
    except cv2.error:
        pass
    return filled


def segmentation_et_anomalies(image_rgb, size=(224, 224)):
    rgb = cv2.resize(np.asarray(image_rgb, dtype=np.uint8), size)
    mask = _fruit_mask(rgb)
    if mask is None:
        return None
    inside = cv2.erode(mask, _ellipse(13)) > 0
    area = int(np.count_nonzero(mask))
    if area < 500 or np.count_nonzero(inside) < 250:
        return None

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    L, a, b = (channel.astype(np.float32) for channel in cv2.split(lab))
    # Référence LOCALE de texture et couleur, pas médiane de tout le fruit :
    # évite de signaler toute la moitié naturellement foncée d'une pomme.
    local_L = cv2.medianBlur(lab[:, :, 0], 31).astype(np.float32)
    local_a = cv2.medianBlur(lab[:, :, 1], 31).astype(np.float32)
    local_b = cv2.medianBlur(lab[:, :, 2], 31).astype(np.float32)
    chroma = np.hypot(a - local_a, b - local_b)
    dark = local_L - L
    smoothed = cv2.GaussianBlur(gray, (7, 7), 0).astype(np.float32)
    texture = np.abs(gray.astype(np.float32) - smoothed)
    # Deux signaux locaux indépendants : tache sombre colorée OU lésion texturée.
    candidate = inside & (((dark > 17) & (chroma > 9)) |
                          ((dark > 22) & (texture > 10)) |
                          ((chroma > 20) & (texture > 13)))
    candidate = np.uint8(candidate) * 255
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, _ellipse(3))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, _ellipse(5))
    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= 35]
    clean = np.zeros_like(mask)
    if contours:
        cv2.drawContours(clean, contours, -1, 255, cv2.FILLED)
    clean = cv2.bitwise_and(clean, np.uint8(inside) * 255)
    ratio = float(np.count_nonzero(clean) / area * 100)
    # Refuser une « localisation » couvrant la majeure partie du fruit :
    # conserver les chiffres comme diagnostic non fiable, sans montrer un faux contour.
    unreliable = ratio > 35
    if unreliable:
        clean[:] = 0
        contours = []

    fruit_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(fruit_contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(cnt, True)
    circularity = float(4 * np.pi * cv2.contourArea(cnt) / max(perimeter**2, 1e-9))
    hsv_means = [float(np.mean(hsv[:, :, k][inside])) for k in range(3)]
    vis = rgb.copy()
    over = vis.copy()
    over[clean > 0] = [255, 50, 60]
    vis = cv2.addWeighted(vis, 0.68, over, 0.32, 0)
    if contours:
        cv2.drawContours(vis, contours, -1, (240, 35, 55), 2)
    return dict(rgb=rgb, mask=mask, suspect_mask=clean, overlay=vis,
                suspect_pct=ratio, h_mean=hsv_means[0], s_mean=hsv_means[1],
                v_mean=hsv_means[2], texture_mean=float(np.mean(texture[inside])),
                circularity=circularity, regions=len(contours),
                localization_reliable=False,
                warning=('Zone étendue : contour masqué car peu fiable' if unreliable
                         else 'Anomalies locales heuristiques ; non validées par masques annotés'))


def encode_png(array):
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode('.png', array)
    if not ok:
        raise ValueError('Encodage image impossible')
    return data.tobytes()
