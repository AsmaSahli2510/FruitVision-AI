import numpy as np
from app.acquisition import assess_image_quality
from app.augment import CONDITIONS, apply_condition
from app.decisions import DEFAULT_RULE_THRESHOLDS as T
from app.detection import detect_fruits
from app.pipeline import fuse
from app.rules import classify_rules
from app.vision import segmentation_et_anomalies
from synth import apple, several


def test_healthy_apple_features_and_rules():
    seg = segmentation_et_anomalies(apple())
    assert seg is not None and seg['suspect_pct'] < 10
    assert 0 <= seg['color_homogeneity'] <= 100 and seg['h_mean'] < 5 or seg['h_mean'] > 170
    assert {'edge_density', 'solidity', 'aspect_ratio', 'h_std'} <= set(seg)
    assert classify_rules(seg, T)['quality'] == 'Bonne qualité'


def test_defect_is_typed_and_rule_fires():
    seg = segmentation_et_anomalies(apple(spots=[(30, 20, 25, (70, 40, 30))]))
    assert seg['defects'] and seg['defects'][0]['type'] in {'tache', 'meurtrissure', 'zone pourrie'}
    assert classify_rules(seg, T)['grade'] >= 1


def test_detection_counts():
    assert len(detect_fruits(apple())) == 1
    assert len(detect_fruits(several(2))) == 2
    assert len(detect_fruits(several(3))) == 3


def test_acquisition_flags_dark_image():
    dark = apply_condition(apple(), 'faible_lumiere')
    assert assess_image_quality(apple())['ok'] in (True, False)
    assert assess_image_quality(np.full((200, 200, 3), 10, np.uint8))['lighting'] == 'sous-exposée'
    assert dark.shape == apple().shape


def test_all_lighting_conditions_run():
    img = apple()
    for c in CONDITIONS:
        assert apply_condition(img, c).shape == img.shape


def _cnn(g, conf=0.9):
    return {'grade': g, 'quality': ['a', 'b', 'c'][g], 'confidence': conf, 'uncertain': conf < 0.6,
            'scores': {}, 'review_threshold': 0.6}


def _rules(g):
    return {'grade': g, 'quality': ['a', 'b', 'c'][g]}


def test_fusion_policy():
    assert fuse('hybrid', _cnn(1), _rules(1), True)['source'] == 'consensus'
    assert fuse('hybrid', _cnn(0), _rules(2), True)['decision'].startswith('À vérifier')
    assert fuse('hybrid', _cnn(1, 0.4), _rules(2), True)['source'] == 'rules'
    assert fuse('hybrid', _cnn(1, 0.9), _rules(2), True)['source'] == 'cnn'
    assert fuse('rules', None, None, False)['decision'] == 'À vérifier (segmentation incertaine)'
    assert fuse('cnn', _cnn(1, 0.4), None, True)['decision'] == 'À vérifier (incertitude)'
    assert fuse('rules', None, _rules(1), True)['decision'] == 'Déclassé'
