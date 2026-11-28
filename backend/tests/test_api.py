import io
from PIL import Image
import numpy as np
from fastapi.testclient import TestClient
import app.main as main

client = TestClient(main.app)


def png_bytes():
    im = Image.new('RGB', (256, 256), (255, 255, 255))
    import PIL.ImageDraw
    d = PIL.ImageDraw.Draw(im)
    d.ellipse((45, 30, 210, 224), fill=(180, 45, 35))
    b = io.BytesIO(); im.save(b, format='PNG'); return b.getvalue()


def test_health_and_docs():
    assert client.get('/health').status_code == 200
    assert client.get('/docs').status_code == 200
    assert client.get('/model/status').status_code == 200


def test_requires_model_if_not_present(monkeypatch):
    monkeypatch.setattr(main.inference, 'load', lambda: (_ for _ in ()).throw(main.ModelMissingError('missing')))
    r = client.post('/api/v1/analyze', files={'file': ('pomme.png', png_bytes(), 'image/png')})
    assert r.status_code == 503


def test_image_validation(monkeypatch):
    monkeypatch.setattr(main, 'check_model', lambda: None)
    r = client.post('/api/v1/analyze', files={'file': ('bad.png', b'not an image', 'image/png')})
    assert r.status_code == 422
    r = client.post('/api/v1/analyze', files={'file': ('bad.txt', b'blah', 'text/plain')})
    assert r.status_code == 415


def test_analysis_flow(monkeypatch, tmp_path):
    from app.store import AnalysisStore
    monkeypatch.setattr(main, 'check_model', lambda: None)
    monkeypatch.setattr(main, 'store', AnalysisStore(tmp_path))
    monkeypatch.setattr(main.inference, 'predict_rgb', lambda rgb: {
        'grade': 1, 'quality': 'Qualité moyenne', 'decision': 'À vérifier',
        'confidence': 0.82, 'scores': {'Bonne qualité': .08, 'Qualité moyenne': .82, 'Défectueux': .10},
        'manual_review': False, 'review_threshold': .60,
    })
    r = client.post('/api/v1/analyze', files={'file': ('pomme.png', png_bytes(), 'image/png')})
    assert r.status_code == 200, r.text
    obj = r.json()
    assert obj['prediction']['grade'] == 1
    assert obj['vision']['segmentation_ok']
    assert client.get(obj['visualizations']['overlay']).status_code == 200
    assert client.get('/api/v1/stats').json()['total'] == 1
    assert len(client.get('/api/v1/analyses').json()['items']) == 1
    assert client.get(f"/api/v1/analyses/{obj['id']}").status_code == 200
    assert client.get('/api/v1/export.csv').status_code == 200


def test_prevent_path_traversal():
    assert client.get('/api/v1/visualizations/notanid/mask').status_code == 404
