import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient

import app.main as main
from app.store import AnalysisStore
from synth import apple, several

client = TestClient(main.app)


def png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format='PNG'); return b.getvalue()


def fake_cnn(grade=1, conf=0.82):
    def predict(rgb):
        names = ['Bonne qualité', 'Qualité moyenne', 'Défectueux']
        scores = {n: (conf if i == grade else (1 - conf) / 2) for i, n in enumerate(names)}
        return {'grade': grade, 'quality': names[grade], 'decision': ['Accepté', 'Déclassé', 'Rejeté'][grade],
                'confidence': conf, 'scores': scores, 'uncertain': conf < 0.6, 'manual_review': conf < 0.6,
                'review_threshold': 0.6}
    return predict


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'store', AnalysisStore(tmp_path))
    monkeypatch.setattr(main, 'model_available', lambda: True)
    monkeypatch.setattr(main, 'check_model', lambda: None)


def test_health_docs_status():
    assert client.get('/health').status_code == 200
    assert client.get('/docs').status_code == 200
    assert client.get('/model/status').json()['rules_available'] is True


def test_cnn_method_requires_model(monkeypatch):
    monkeypatch.setattr(main.inference, 'load', lambda: (_ for _ in ()).throw(main.ModelMissingError('missing')))
    r = client.post('/api/v1/analyze?method=cnn', files={'file': ('p.png', png(apple()), 'image/png')})
    assert r.status_code == 503


def test_rules_work_without_model(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'store', AnalysisStore(tmp_path))
    monkeypatch.setattr(main.inference, 'load', lambda: (_ for _ in ()).throw(main.ModelMissingError('missing')))
    r = client.post('/api/v1/analyze?method=rules', files={'file': ('p.png', png(apple()), 'image/png')})
    assert r.status_code == 200, r.text
    o = r.json()
    assert o['prediction']['source'] == 'rules' and o['cnn'] is None
    assert o['rules']['quality'] == 'Bonne qualité' and o['prediction']['decision'] == 'Accepté'
    # hybride sans modèle : repli explicite sur les règles
    r = client.post('/api/v1/analyze', files={'file': ('p.png', png(apple()), 'image/png')})
    assert r.status_code == 200 and r.json()['method'] == 'rules'
    assert any('CNN indisponible' in w for w in r.json()['warnings'])


def test_image_validation(fresh):
    assert client.post('/api/v1/analyze', files={'file': ('b.png', b'not an image', 'image/png')}).status_code == 422
    assert client.post('/api/v1/analyze', files={'file': ('b.txt', b'blah', 'text/plain')}).status_code == 415


def test_hybrid_single_flow(monkeypatch, fresh):
    monkeypatch.setattr(main.inference, 'predict_rgb', fake_cnn(0, 0.9))
    r = client.post('/api/v1/analyze', files={'file': ('pomme.png', png(apple()), 'image/png')})
    assert r.status_code == 200, r.text
    o = r.json()
    assert o['detection']['mode'] == 'single' and len(o['fruits']) == 1
    assert o['prediction']['source'] == 'consensus' and o['prediction']['decision'] == 'Accepté'
    assert o['vision']['features']['color_homogeneity'] > 50
    assert o['acquisition']['lighting'] in {'correcte', 'sous-exposée', 'sur-exposée'}
    for url in (o['visualizations']['overlay'], o['visualizations']['crop'], o['detection']['image']):
        assert client.get(url).status_code == 200
    assert client.get('/api/v1/stats').json()['total'] == 1
    d = client.get(f"/api/v1/analyses/{o['id']}").json()
    assert d['detail']['rules']['triggered']
    assert client.get('/api/v1/export.csv').status_code == 200


def test_multi_fruit_detection(monkeypatch, fresh):
    monkeypatch.setattr(main.inference, 'predict_rgb', fake_cnn(0, 0.9))
    r = client.post('/api/v1/analyze', files={'file': ('lot.png', png(several(3)), 'image/png')})
    o = r.json()
    assert o['detection']['mode'] == 'multi' and o['summary']['fruit_count'] == 3
    assert [f['index'] for f in o['fruits']] == [1, 2, 3]
    assert client.get('/api/v1/stats').json()['total'] == 3
    r1 = client.post('/api/v1/analyze?multi=false', files={'file': ('lot.png', png(several(3)), 'image/png')})
    assert r1.json()['summary']['fruit_count'] == 1


def test_disagreement_goes_to_review(monkeypatch, fresh):
    monkeypatch.setattr(main.inference, 'predict_rgb', fake_cnn(2, 0.95))   # CNN : défectueux, règles : bonne
    o = client.post('/api/v1/analyze', files={'file': ('p.png', png(apple()), 'image/png')}).json()
    assert o['prediction']['decision'].startswith('À vérifier') and o['prediction']['manual_review']


def test_comparison_endpoint(monkeypatch, fresh):
    monkeypatch.setattr(main.inference, 'predict_rgb', fake_cnn(0, 0.9))
    client.post('/api/v1/analyze', files={'file': ('p.png', png(apple()), 'image/png')})
    c = client.get('/api/v1/comparison').json()
    assert c['live']['compared'] == 1 and c['live']['agreement_rate'] == 1.0
    assert set(c['rule_thresholds']) == {'low_percent', 'high_percent'}


def test_prevent_path_traversal():
    assert client.get('/api/v1/visualizations/notanid/mask').status_code == 404
