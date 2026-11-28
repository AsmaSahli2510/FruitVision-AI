"""Étape 1 (acquisition) : génère des variantes d'éclairage / prise de vue d'un dossier d'images.

    python -m scripts.make_lighting_variants --src dataset --dst dataset_variants

Utile pour enrichir le jeu d'entraînement (augmentation) ou tester la robustesse.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.augment import CONDITIONS, apply_condition  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--conditions', nargs='+', default=[c for c in CONDITIONS if c != 'original'], choices=CONDITIONS)
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    n = 0
    for f in src.rglob('*'):
        if f.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            continue
        with Image.open(f) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'), dtype=np.uint8)
        for cond in args.conditions:
            out = dst / f.relative_to(src).parent / f'{f.stem}__{cond}.jpg'
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(apply_condition(rgb, cond)).save(out, quality=92)
            n += 1
    print(f'{n} variantes écrites dans {dst}')


if __name__ == '__main__':
    main()
