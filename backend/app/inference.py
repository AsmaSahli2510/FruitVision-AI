"""Inference MobileNetV2 : mêmes paramètres que le notebook fourni."""
import io
import json
from pathlib import Path
import threading
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_CLASSES = ['Bonne qualité', 'Qualité moyenne', 'Défectueux']
DEFAULT_DECISIONS = ['Accepté', 'À vérifier', 'Rejeté']

class ModelMissingError(RuntimeError):
    pass

class QualityInference:
    def __init__(self, model_dir):
        self.folder = Path(model_dir)
        self.lock = threading.Lock()
        self.config = None
        self.model = None
        self._error = None

    @property
    def model_path(self):
        return self.folder / 'fruitvision_quality_3grades.keras'

    @property
    def config_path(self):
        return self.folder / 'quality_config.json'

    def status(self):
        return {
            'ready': self.model is not None,
            'model_file_present': self.model_path.is_file(),
            'config_file_present': self.config_path.is_file(),
            'scope': 'Pommes uniquement',
            'error': self._error,
        }

    def load(self):
        if self.model is not None:
            return
        with self.lock:
            if self.model is not None:
                return
            if not self.model_path.is_file() or not self.config_path.is_file():
                raise ModelMissingError('Modèle ou configuration absent. Copier les exports du notebook dans models/.')
            try:
                import tensorflow as tf  # chargement différé : API health utilisable sans modèle
                conf = json.loads(self.config_path.read_text(encoding='utf-8'))
                assert conf.get('fruit_scope') == 'apple_only', 'Modèle non prévu pour cette variété'
                assert conf.get('class_names') == DEFAULT_CLASSES, 'Classes incompatibles avec le notebook'
                assert conf.get('class_to_decision') == DEFAULT_DECISIONS, 'Décisions incompatibles'
                assert conf.get('input_width') == 160 and conf.get('input_height') == 160, 'Dimensions incompatibles'
                assert conf.get('rescaling_inside_model'), 'Normalisation manquante dans le modèle'
                m = tf.keras.models.load_model(str(self.model_path), compile=False)
                assert m.output_shape[-1] == 3, 'Sortie du modèle incompatible'
                self.model = m
                self.config = conf
                self._error = None
            except Exception as exc:
                self._error = f'{type(exc).__name__}: {exc}'
                raise

    def predict_rgb(self, rgb):
        self.load()
        # tf.image.resize : EXACTEMENT le chargement du notebook (interpolation bilinéaire, RGB 0..255)
        import tensorflow as tf
        x = tf.image.resize(np.asarray(rgb, dtype=np.uint8), (160, 160)).numpy().astype('float32')
        with self.lock:  # sérialise les prédictions dans ce prototype local
            scores = np.asarray(self.model.predict(x[None, ...], verbose=0)[0], dtype=float)
        if scores.shape != (3,) or not np.isfinite(scores).all():
            raise RuntimeError('Sortie du modèle invalide')
        idx = int(scores.argmax())
        confidence = float(scores[idx])
        threshold = float(self.config.get('manual_review_softmax_threshold_demo', 0.60))
        decision = self.config['class_to_decision'][idx]
        needs_review = confidence < threshold
        if needs_review:
            decision = 'À vérifier (incertitude)'
        return {
            'grade': idx,
            'quality': self.config['class_names'][idx],
            'decision': decision,
            'confidence': confidence,
            'scores': {name: float(scores[i]) for i, name in enumerate(self.config['class_names'])},
            'manual_review': needs_review,
            'review_threshold': threshold,
        }


def decode_image(content: bytes):
    if not content:
        raise ValueError('Fichier vide')
    try:
        with Image.open(io.BytesIO(content)) as img:
            if img.format not in ('JPEG', 'PNG', 'WEBP'):
                raise ValueError('Format non pris en charge (JPEG, PNG ou WebP)')
            rgb = ImageOps.exif_transpose(img).convert('RGB')
            w, h = rgb.size
            if w < 16 or h < 16:
                raise ValueError('Image trop petite (16x16 minimum)')
            if w * h > 20_000_000:
                raise ValueError('Image trop grande (20 mégapixels maximum)')
            return np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Fichier image illisible') from exc
