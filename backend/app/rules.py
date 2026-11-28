"""Approche 1 — Computer Vision classique : règles de décision explicables (sans modèle entraîné).

Entrées : caractéristiques et zones extraites par vision.py. Chaque règle déclenchée est
renvoyée avec son explication, pour justifier la catégorie dans l'interface.
"""
import json
from pathlib import Path

from .decisions import CLASS_NAMES, SORT_DECISIONS, DEFAULT_RULE_THRESHOLDS


def load_thresholds(model_dir):
    """Seuils % de surface suspecte (déterminés sur validation dans le notebook)."""
    try:
        conf = json.loads((Path(model_dir) / 'quality_config.json').read_text(encoding='utf-8'))
        t = conf.get('opencv_rule_thresholds_validation') or {}
        return {'low_percent': float(t['low_percent']), 'high_percent': float(t['high_percent'])}
    except Exception:
        return dict(DEFAULT_RULE_THRESHOLDS)


def classify_rules(seg, thresholds):
    low, high = thresholds['low_percent'], thresholds['high_percent']
    pct = float(seg['suspect_pct'])
    homog = float(seg['color_homogeneity'])
    defects = seg.get('defects', [])
    triggered = []

    def add(rule_id, grade, text):
        triggered.append({'id': rule_id, 'grade': grade, 'text': text})

    if pct >= high:
        add('R1', 2, f'Surface suspecte {pct:.1f} % ≥ seuil « défectueux » ({high:.1f} %).')
    rotten = [d for d in defects if d['type'] == 'zone pourrie']
    if rotten:
        add('R2', 2, f"Zone assimilable à une pourriture ({max(d['area_percent'] for d in rotten):.1f} % du fruit).")
    if pct >= low and pct < high:
        add('R3', 1, f'Surface suspecte {pct:.1f} % ≥ seuil « moyenne » ({low:.1f} %).')
    bruises = [d for d in defects if d['type'] == 'meurtrissure']
    if bruises:
        add('R4', 1, f"Meurtrissure détectée ({max(d['area_percent'] for d in bruises):.1f} % du fruit).")
    if pct >= 5 and homog < 40:
        add('R5', 1, f'Couleur peu homogène (indice {homog:.0f}/100) avec anomalies ({pct:.1f} %).')

    grade = max((t['grade'] for t in triggered), default=0)
    if not triggered:
        add('R0', 0, f'Aucun critère de défaut atteint (surface suspecte {pct:.1f} % < {low:.1f} %).')
    return {'grade': grade, 'quality': CLASS_NAMES[grade], 'decision': SORT_DECISIONS[grade],
            'triggered': triggered, 'thresholds': {'low_percent': low, 'high_percent': high},
            'indicators': {'suspect_percent': round(pct, 2), 'color_homogeneity': round(homog, 1),
                           'defect_count': len(defects)}}
