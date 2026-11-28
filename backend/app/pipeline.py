"""Pipeline complet : acquisition → détection → segmentation → caractéristiques → défauts
→ classification (règles OpenCV et/ou CNN) → décision de tri → visualisation."""
import cv2
import numpy as np

from .acquisition import assess_image_quality
from .decisions import CLASS_NAMES, SORT_DECISIONS, UNKNOWN_QUALITY
from .detection import detect_fruits, crop_with_margin
from .inference import ModelMissingError
from .rules import classify_rules
from .vision import segmentation_et_anomalies

DECISION_COLORS = {'Accepté': (60, 170, 70), 'Déclassé': (240, 150, 30), 'Rejeté': (230, 50, 70),
                   'À vérifier': (120, 120, 210)}


def decision_color(decision):
    for key, col in DECISION_COLORS.items():
        if decision.startswith(key):
            return col
    return (120, 120, 210)


def fuse(method, cnn, rules, seg_ok):
    """Décision finale selon la méthode : 'rules', 'cnn' ou 'hybrid' (CNN + règles)."""
    source, reason, chosen, disagree = None, '', None, False
    if method == 'rules':
        chosen, source, reason = rules, 'rules', 'Décision par règles OpenCV explicables.'
    elif method == 'cnn':
        chosen, source, reason = cnn, 'cnn', 'Décision par MobileNetV2.'
    else:
        if cnn and rules:
            gap = abs(cnn['grade'] - rules['grade'])
            if gap == 0:
                chosen, source, reason = cnn, 'consensus', 'CNN et règles OpenCV concordent.'
            elif gap >= 2:
                chosen, source, disagree = cnn, 'désaccord', True
                reason = 'Désaccord important entre CNN et règles : contrôle humain.'
            elif not cnn['uncertain']:
                chosen, source = cnn, 'cnn'
                reason = 'Léger désaccord ; CNN suffisamment confiant, il est retenu.'
            else:
                chosen, source = rules, 'rules'
                reason = 'CNN peu confiant ; décision par les règles OpenCV.'
        elif cnn:
            chosen, source, reason = cnn, 'cnn', 'Segmentation indisponible : CNN seul.'
        elif rules:
            chosen, source, reason = rules, 'rules', 'Modèle indisponible : règles OpenCV seules.'

    out = {'method': method, 'source': source, 'reason': reason, 'review_threshold': (cnn or {}).get('review_threshold', 0.60),
           'scores': (cnn or {}).get('scores'), 'confidence': None, 'manual_review': False}
    if chosen is None:
        out.update(grade=None, quality=UNKNOWN_QUALITY, decision='À vérifier (segmentation incertaine)',
                   manual_review=True, reason=reason or 'Aucune méthode exploitable.')
        return out
    out['grade'], out['quality'] = chosen['grade'], chosen['quality']
    out['decision'] = SORT_DECISIONS[chosen['grade']]
    if source in ('cnn', 'consensus'):
        out['confidence'] = cnn['confidence']
    if disagree:
        out.update(decision='À vérifier (désaccord CNN / règles)', manual_review=True)
    elif source in ('cnn', 'consensus') and cnn['uncertain'] and method != 'hybrid':
        out.update(decision='À vérifier (incertitude)', manual_review=True)
    elif source in ('cnn', 'consensus') and cnn['uncertain'] and not rules:
        out.update(decision='À vérifier (incertitude)', manual_review=True)
    if not seg_ok and method != 'rules':
        out.update(decision='À vérifier (segmentation incertaine)', manual_review=True)
    return out


def analyze_fruit(rgb, method, inference, thresholds):
    """Analyse un fruit (une pomme) : renvoie (segmentation|None, cnn|None, rules|None, final, warnings)."""
    warnings = []
    seg = segmentation_et_anomalies(rgb)
    rules = classify_rules(seg, thresholds) if seg is not None else None
    cnn = None
    if method in ('cnn', 'hybrid'):
        try:
            cnn = inference.predict_rgb(rgb)
        except ModelMissingError as exc:
            if method == 'cnn':
                raise
            warnings.append(f'Modèle CNN indisponible ({exc}) : règles OpenCV utilisées.')
    final = fuse(method, cnn, rules, seg is not None)
    return seg, cnn, rules, final, warnings


def vision_payload(seg):
    if seg is None:
        return {'segmentation_ok': False, 'suspect_percent': None, 'regions': None, 'features': None,
                'defects': [], 'warning': 'Segmentation impossible : contrôle manuel nécessaire.',
                'localization_validated': False, 'localization_plausible': False}
    keys = ['h_mean', 's_mean', 'v_mean', 'h_std', 's_std', 'v_std', 'color_homogeneity',
            'texture_mean', 'edge_density', 'circularity', 'solidity', 'aspect_ratio']
    return {'segmentation_ok': True, 'suspect_percent': seg['suspect_pct'], 'regions': seg['regions'],
            'features': {k: round(float(seg[k]), 3) for k in keys}, 'defects': seg['defects'],
            'warning': seg['warning'], 'localization_validated': False,
            'localization_plausible': bool(seg['localization_reliable'])}


def locate_fruits(rgb):
    """Renvoie ('single'|'multi', liste de {'index','bbox'}). Une seule détection => analyse de l'image entière."""
    try:
        found = detect_fruits(rgb)
    except cv2.error:
        found = []
    if len(found) >= 2:
        return 'multi', found
    h, w = rgb.shape[:2]
    bbox = found[0]['bbox'] if found else {'x': 0, 'y': 0, 'w': w, 'h': h}
    return 'single', [{'index': 1, 'bbox': bbox, 'area_fraction': found[0]['area_fraction'] if found else 1.0}]


def split_inputs(rgb, mode, located):
    """Liste de (index, bbox, image à analyser)."""
    if mode == 'single':
        return [(1, located[0]['bbox'], rgb)]
    items = []
    for f in located:
        crop, _ = crop_with_margin(rgb, f['bbox'])
        items.append((f['index'], f['bbox'], crop))
    return items


def annotate_detection(rgb, fruits, max_side=900):
    """Image de tri : boîte colorée par décision + numéro de fruit."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    img = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb.copy()
    th = max(2, int(round(max(img.shape[:2]) / 300)))
    fs = max(0.5, max(img.shape[:2]) / 900)
    for f in fruits:
        b = f['bbox']
        x, y, bw, bh = (int(b['x'] * scale), int(b['y'] * scale), int(b['w'] * scale), int(b['h'] * scale))
        col = decision_color(f['prediction']['decision'])
        cv2.rectangle(img, (x, y), (x + bw, y + bh), col, th)
        label = f"#{f['index']} {f['prediction']['decision'].split(' (')[0]}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        y0 = max(y - tht - 8, 0)
        cv2.rectangle(img, (x, y0), (x + tw + 8, y0 + tht + 8), col, -1)
        cv2.putText(img, label, (x + 4, y0 + tht + 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return img
