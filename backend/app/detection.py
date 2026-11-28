"""Étape 2 — détection de PLUSIEURS fruits dans une image (OpenCV : seuillage couleur + watershed).

Pas de réseau de détection : l'énoncé autorise OpenCV. Les fruits qui se touchent sont séparés
par transformée de distance + watershed ; une fusion évite de couper en deux une pomme isolée.
"""
import cv2
import numpy as np

from .vision import seed_mask


def _solidity(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)
    hull = max(cv2.contourArea(cv2.convexHull(c)), 1e-9)
    return float(cv2.contourArea(c) / hull)


def detect_fruits(rgb, max_fruits=12, min_area_frac=0.015):
    """Renvoie une liste triée de gauche à droite : [{'index','bbox':{x,y,w,h},'area_fraction'}]."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    sh, sw = small.shape[:2]
    seed = seed_mask(small)
    if not np.any(seed):
        return []

    dist = cv2.distanceTransform(seed, cv2.DIST_L2, 5)
    n_cc, cc = cv2.connectedComponents(seed)
    markers = np.zeros(seed.shape, np.int32)
    next_id = 2                                   # 1 = arrière-plan
    for comp in range(1, n_cc):
        comp_mask = cc == comp
        d = dist * comp_mask
        mx = float(d.max())
        if mx < 5:
            continue
        core = np.uint8((d >= 0.62 * mx) & comp_mask) * 255
        n_core, core_lab = cv2.connectedComponents(core)
        for k in range(1, n_core):
            markers[core_lab == k] = next_id
            next_id += 1
    if next_id == 2:
        return []
    markers[seed == 0] = 1
    dist_u8 = np.uint8(255 * (1 - dist / max(float(dist.max()), 1e-6)))
    cv2.watershed(cv2.merge([dist_u8, dist_u8, dist_u8]), markers)

    regions = {}
    for label in range(2, next_id):
        m = np.uint8(markers == label) * 255
        if np.count_nonzero(m) > 0:
            regions[label] = m

    # Fusion des fragments dont l'union est quasi convexe (pomme isolée coupée en deux).
    merged = True
    while merged and len(regions) > 1:
        merged = False
        keys = list(regions)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = regions[keys[i]], regions[keys[j]]
                touch = cv2.dilate(a, np.ones((5, 5), np.uint8)) & b
                if not np.any(touch):
                    continue
                union = cv2.bitwise_or(a, b)
                if _solidity(union) >= 0.94:
                    regions[keys[i]] = union
                    del regions[keys[j]]
                    merged = True
                    break
            if merged:
                break

    total = sh * sw
    found = []
    for m in regions.values():
        area = int(np.count_nonzero(m))
        if area < max(400 * scale * scale, min_area_frac * total):
            continue
        x, y, bw, bh = cv2.boundingRect(m)
        if max(bw, bh) / max(min(bw, bh), 1) > 2.6 or _solidity(m) < 0.75:
            continue
        found.append((area, x, y, bw, bh))
    if not found:
        return []
    biggest = max(f[0] for f in found)
    found = [f for f in found if f[0] >= 0.15 * biggest]
    found = sorted(sorted(found, reverse=True)[:max_fruits], key=lambda f: f[1])
    out = []
    for i, (area, x, y, bw, bh) in enumerate(found, 1):
        out.append({'index': i, 'area_fraction': round(area / total, 4),
                    'bbox': {'x': int(x / scale), 'y': int(y / scale),
                             'w': int(bw / scale), 'h': int(bh / scale)}})
    return out


def crop_with_margin(rgb, bbox, margin=0.12):
    h, w = rgb.shape[:2]
    m = int(margin * max(bbox['w'], bbox['h']))
    x0, y0 = max(0, bbox['x'] - m), max(0, bbox['y'] - m)
    x1, y1 = min(w, bbox['x'] + bbox['w'] + m), min(h, bbox['y'] + bbox['h'] + m)
    return rgb[y0:y1, x0:x1], (x0, y0)
