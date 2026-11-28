"""Évaluation chiffrée : règles OpenCV vs CNN vs hybride, sur un jeu annoté, avec variations d'éclairage.

Organisation attendue du jeu de test (un sous-dossier par qualité) :

    dataset/
      bonne_qualite/    *.jpg   (aussi : bonne, good, grade0, 0)
      qualite_moyenne/  *.jpg   (aussi : moyenne, medium, grade1, 1)
      defectueux/       *.jpg   (aussi : defectueuse, bad, rotten, grade2, 2)

Utilisation (depuis backend/) :

    python -m scripts.benchmark --data dataset            # écrit reports/benchmark.json et .md
    python -m scripts.benchmark --data dataset --no-cnn   # règles OpenCV seules (sans TensorFlow)
    python -m scripts.benchmark --data dataset --conditions original faible_lumiere surexposee

Le rapport JSON est lu par l'API (/api/v1/comparison) et affiché dans la page « Comparaison ».
"""
import argparse
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.augment import CONDITIONS, apply_condition          # noqa: E402
from app.decisions import CLASS_NAMES                          # noqa: E402
from app.inference import QualityInference                     # noqa: E402
from app.pipeline import analyze_fruit                         # noqa: E402
from app.rules import load_thresholds                          # noqa: E402
from app.settings import MODEL_DIR                             # noqa: E402

IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp'}


def folder_to_grade(name):
    n = ''.join(c for c in unicodedata.normalize('NFD', name.lower()) if unicodedata.category(c) != 'Mn')
    n = n.replace(' ', '_').replace('-', '_')
    if any(k in n for k in ('defect', 'bad', 'rott', 'pourri', 'grade2')) or n in ('2', 'c'):
        return 2
    if any(k in n for k in ('moy', 'medium', 'mid', 'grade1')) or n in ('1', 'b'):
        return 1
    if any(k in n for k in ('bonn', 'good', 'fresh', 'grade0')) or n in ('0', 'a'):
        return 0
    return None


def load_dataset(root, limit):
    items = []
    for sub in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        grade = folder_to_grade(sub.name)
        if grade is None:
            print(f'[ignoré] dossier non reconnu : {sub.name}')
            continue
        files = sorted(f for f in sub.rglob('*') if f.suffix.lower() in IMAGE_EXT)
        items += [(f, grade) for f in (files[:limit] if limit else files)]
    return items


def metrics(y_true, y_pred):
    k = len(CLASS_NAMES)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class, f1s = [], []
    for i, name in enumerate(CLASS_NAMES):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class.append({'class': name, 'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4),
                          'support': int(cm[i, :].sum())})
        f1s.append(f1)
    n = len(y_true)
    return {'n': n, 'accuracy': round(float(np.trace(cm) / n), 4) if n else None,
            'macro_f1': round(float(np.mean(f1s)), 4), 'per_class': per_class, 'confusion_matrix': cm.tolist()}


def run(items, conditions, use_cnn, thresholds, inference):
    methods = ['rules'] + (['cnn', 'hybrid'] if use_cnn else [])
    truth = {c: [] for c in conditions}
    preds = {c: {m: [] for m in methods} for c in conditions}
    skipped = {c: {m: 0 for m in methods} for c in conditions}
    for n, (path, grade) in enumerate(items, 1):
        with Image.open(path) as im:
            base = np.asarray(ImageOps.exif_transpose(im).convert('RGB'), dtype=np.uint8)
        for cond in conditions:
            img = apply_condition(base, cond)
            truth[cond].append(grade)
            for m in methods:
                _, _, _, final, _ = analyze_fruit(img, m, inference, thresholds)
                if final['grade'] is None:                 # segmentation impossible : compté comme erreur
                    skipped[cond][m] += 1
                    preds[cond][m].append((grade + 1) % len(CLASS_NAMES))
                else:
                    preds[cond][m].append(final['grade'])
        if n % 25 == 0:
            print(f'  {n}/{len(items)} images')
    out = {}
    for cond in conditions:
        out[cond] = {}
        for m in methods:
            r = metrics(truth[cond], preds[cond][m])
            r['segmentation_failures'] = skipped[cond][m]
            out[cond][m] = r
    return out, methods


def write_markdown(report, path):
    lines = ['# Benchmark FruitVision AI', '',
             f"Généré le {report['generated_at']} — {report['images']} images annotées.", '',
             '## Exactitude et F1 macro (images originales)', '', '| Méthode | Accuracy | F1 macro |', '|---|---|---|']
    base = report['results'].get('original') or next(iter(report['results'].values()))
    for m, r in base.items():
        lines.append(f"| {m} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    lines += ['', '## Robustesse aux conditions d\'éclairage / prise de vue (accuracy)', '',
              '| Condition | ' + ' | '.join(base) + ' |', '|---|' + '---|' * len(base)]
    for cond, res in report['results'].items():
        lines.append(f'| {cond} | ' + ' | '.join(f"{res[m]['accuracy']:.3f}" for m in base) + ' |')
    for m, r in base.items():
        lines += ['', f'## Matrice de confusion — {m} (lignes = vérité, colonnes = prédiction)', '',
                  '| | ' + ' | '.join(CLASS_NAMES) + ' |', '|---|' + '---|' * len(CLASS_NAMES)]
        for name, row in zip(CLASS_NAMES, r['confusion_matrix']):
            lines.append(f'| {name} | ' + ' | '.join(map(str, row)) + ' |')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='dossier du jeu annoté')
    ap.add_argument('--out', default=str(ROOT / 'reports'))
    ap.add_argument('--no-cnn', action='store_true', help='ne pas charger TensorFlow')
    ap.add_argument('--limit', type=int, default=0, help='images max par classe (0 = toutes)')
    ap.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=CONDITIONS)
    args = ap.parse_args()

    items = load_dataset(args.data, args.limit)
    if not items:
        sys.exit('Aucune image trouvée : vérifiez la structure des dossiers (voir --help).')
    use_cnn = not args.no_cnn
    inference = QualityInference(MODEL_DIR)
    if use_cnn:
        inference.load()
    thresholds = load_thresholds(MODEL_DIR)
    print(f'{len(items)} images · conditions : {", ".join(args.conditions)} · CNN : {use_cnn}')
    results, methods = run(items, args.conditions, use_cnn, thresholds, inference)
    report = {'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'), 'images': len(items),
              'class_names': CLASS_NAMES, 'methods': methods, 'rule_thresholds': thresholds,
              'dataset_counts': {CLASS_NAMES[g]: sum(1 for _, x in items if x == g) for g in range(3)},
              'results': results}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'benchmark.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    write_markdown(report, out / 'benchmark.md')
    print(f'Rapport écrit dans {out / "benchmark.json"} et benchmark.md')


if __name__ == '__main__':
    main()
