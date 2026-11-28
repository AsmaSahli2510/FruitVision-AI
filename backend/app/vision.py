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


def seed_mask(rgb):
    """Premier plan probable : distance colorimétrique au fond estimé sur la bordure.

    Réutilisé par la détection multi-fruits (detection.py).
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    h, w = rgb.shape[:2]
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
    return cv2.morphologyEx(seed, cv2.MORPH_CLOSE, _ellipse(7))


def _fruit_mask(rgb):
    """GrabCut initialisé par couleur + échantillons sûrs du bord de l'image.

    Évite de confondre un grand aplat sombre d'arrière-plan avec une zone de défaut.
    La silhouette est une approximation, pas un masque annoté.
    """
    h, w = rgb.shape[:2]
    seed = seed_mask(rgb)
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


DEFECT_COLORS = {'tache': (255, 165, 0), 'meurtrissure': (170, 80, 220), 'zone pourrie': (240, 35, 55)}


def _hue_stats(h_vals, s_vals):
    """Moyenne et écart-type CIRCULAIRES de la teinte (OpenCV : 0..179).

    Une pomme rouge a des teintes proches de 0 et de 179 : la moyenne arithmétique
    serait fausse.
    """
    sel = s_vals > 25
    if int(sel.sum()) < 30:
        sel = np.ones_like(sel, dtype=bool)
    ang = h_vals[sel].astype(np.float32) * (2 * np.pi / 180.0)
    c, s = float(np.mean(np.cos(ang))), float(np.mean(np.sin(ang)))
    r = max(min(float(np.hypot(c, s)), 1.0), 1e-6)
    mean = (float(np.arctan2(s, c)) % (2 * np.pi)) * 180.0 / (2 * np.pi)
    std = float(np.degrees(np.sqrt(-2.0 * np.log(r))) / 2.0)  # unités OpenCV
    return mean, min(std, 90.0)


def _defect_type(area_pct, mean_L, mean_dark, mean_tex):
    """Typologie HEURISTIQUE d'une zone suspecte (non validée par annotations)."""
    if area_pct >= 4.0 and (mean_L < 85 or mean_dark > 38):
        return 'zone pourrie'
    if area_pct >= 2.5 and mean_tex < 11:
        return 'meurtrissure'
    return 'tache'


def _severity(area_pct):
    return 'faible' if area_pct < 1.5 else ('modérée' if area_pct < 5 else 'élevée')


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

    # --- Étape 4 : typologie des zones (tache / meurtrissure / zone pourrie) ---
    defects = []
    for cnt_d in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        reg = np.zeros_like(mask)
        cv2.drawContours(reg, [cnt_d], -1, 255, cv2.FILLED)
        reg = (cv2.bitwise_and(reg, clean) > 0)
        if not reg.any():
            continue
        px = int(np.count_nonzero(reg))
        area_pct = px / area * 100
        mean_L, mean_dark = float(L[reg].mean()), float(dark[reg].mean())
        mean_tex = float(texture[reg].mean())
        x, y, bw_, bh_ = cv2.boundingRect(cnt_d)
        kind = _defect_type(area_pct, mean_L, mean_dark, mean_tex)
        defects.append({'id': len(defects) + 1, 'type': kind, 'severity': _severity(area_pct),
                        'area_percent': round(area_pct, 2),
                        'bbox': {'x': int(x), 'y': int(y), 'w': int(bw_), 'h': int(bh_)},
                        'mean_lightness': round(mean_L, 1), 'mean_darkening': round(mean_dark, 1),
                        'mean_texture': round(mean_tex, 1), '_contour': cnt_d})

    fruit_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(fruit_contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(cnt, True)
    circularity = float(4 * np.pi * cv2.contourArea(cnt) / max(perimeter**2, 1e-9))
    hull_area = max(float(cv2.contourArea(cv2.convexHull(cnt))), 1e-9)
    solidity = float(cv2.contourArea(cnt) / hull_area)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    aspect_ratio = float(max(rw, rh) / max(min(rw, rh), 1e-9))

    # --- Étape 3 : couleur (HSV), homogénéité, texture, contours ---
    h_mean, h_std = _hue_stats(hsv[:, :, 0][inside], hsv[:, :, 1][inside])
    s_vals, v_vals = hsv[:, :, 1][inside].astype(np.float32), hsv[:, :, 2][inside].astype(np.float32)
    s_mean, v_mean = float(s_vals.mean()), float(v_vals.mean())
    s_std, v_std = float(s_vals.std()), float(v_vals.std())
    # Indice 0..100 : 100 = surface très uniforme (heuristique, non calibré)
    homogeneity = 100.0 * (1.0 - (0.4 * min(h_std / 20.0, 1.0) + 0.3 * min(s_std / 70.0, 1.0)
                                  + 0.3 * min(v_std / 70.0, 1.0)))
    edges = cv2.Canny(gray, 60, 140)
    edge_density = float(np.count_nonzero(edges[inside]) / max(np.count_nonzero(inside), 1) * 100)

    vis = rgb.copy()
    over = vis.copy()
    over[clean > 0] = [255, 50, 60]
    vis = cv2.addWeighted(vis, 0.68, over, 0.32, 0)
    for d in defects:
        col = DEFECT_COLORS[d['type']]
        cv2.drawContours(vis, [d['_contour']], -1, col, 2)
        bx, by = d['bbox']['x'], d['bbox']['y']
        tx, ty = max(bx, 2), max(by - 3, 10)
        cv2.putText(vis, str(d['id']), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, str(d['id']), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    for d in defects:
        d.pop('_contour', None)
    fx, fy, fw, fh = cv2.boundingRect(cnt)
    return dict(rgb=rgb, mask=mask, suspect_mask=clean, overlay=vis,
                suspect_pct=ratio, h_mean=h_mean, s_mean=s_mean, v_mean=v_mean,
                h_std=h_std, s_std=s_std, v_std=v_std, color_homogeneity=float(homogeneity),
                texture_mean=float(np.mean(texture[inside])), edge_density=edge_density,
                circularity=circularity, solidity=solidity, aspect_ratio=aspect_ratio,
                fruit_bbox={'x': int(fx), 'y': int(fy), 'w': int(fw), 'h': int(fh)},
                defects=defects, regions=len(defects),
                localization_reliable=not unreliable,
                warning=('Zone étendue : contour masqué car peu fiable' if unreliable
                         else 'Anomalies locales heuristiques ; non validées par masques annotés'))


def encode_png(array):
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode('.png', array)
    if not ok:
        raise ValueError('Encodage image impossible')
    return data.tobytes()
