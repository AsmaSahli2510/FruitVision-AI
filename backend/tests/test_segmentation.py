import numpy as np
import cv2
from app.segmentation import DefectSegmentation, letterbox, restore_mask, crop_roi
import app.main as main
from app.store import AnalysisStore
from test_api import client, png
from synth import apple, several


class FakeModel:
    def predict(self, x, verbose=0):
        assert x.shape == (1,256,256,3)
        assert x.max() > 1  # raw 0..255, not normalized twice
        result = np.zeros((1,256,256,1), np.float32)
        result[:,100:150,100:150,:] = .9
        return result


def test_letterbox_and_inverse():
    rgb = np.full((80,160,3), [70,100,130], np.uint8)
    a,g = letterbox(rgb)
    assert a.shape == (256,256,3) and g == (0,64,256,128)
    p = np.zeros((256,256),np.float32)
    p[:64] = 1  # padding must not survive
    p[80:100,20:40] = .8
    restored = restore_mask(p,g,rgb.shape,.3)
    assert restored.shape == (80,160) and set(np.unique(restored)) == {0,255}
    assert not restored[:5].any()
    x,y,w,h = cv2.boundingRect(restored)
    assert 10 <= x <= 15 and 9 <= y <= 12


def test_unet_real_geometry(tmp_path):
    s=DefectSegmentation(tmp_path);s.model=FakeModel();s.config={'threshold':.3,'fruit_crop_margin':.12}
    rgb=apple();h,w=rgb.shape[:2]
    fruit=np.full((224,224),255,np.uint8)
    d=s.predict(rgb,fruit,{'x':10,'y':10,'w':w-20,'h':h-20})
    assert d['mask'].shape == (h,w) and d['summary']['regions']==1
    assert d['summary']['fruit_percent']>0 and d['summary']['threshold']==.3


def test_api_comparison_and_history(monkeypatch,tmp_path):
    s=DefectSegmentation(tmp_path);s.model=FakeModel();s.config={'threshold':.3,'fruit_crop_margin':.12}
    monkeypatch.setattr(main,'defect_model',s)
    monkeypatch.setattr(main,'store',AnalysisStore(tmp_path/'data'))
    r=client.post('/api/v1/analyze?method=rules&segmentation=compare',files={'file':('p.png',png(apple()),'image/png')})
    assert r.status_code==200,r.text
    o=r.json();assert o['unet']['ready'] and o['segmentation']=='compare'
    assert o['prediction']['source']=='rules' and o['cnn'] is None
    for name in ('unet_mask','unet_overlay','unet_rgb','overlay','suspect_mask'):
        assert client.get(o['visualizations'][name]).status_code==200
    assert client.get('/api/v1/analyses/'+o['id']).json()['detail']['unet']['ready']
    r=client.post('/api/v1/analyze?method=rules&segmentation=unet',files={'file':('p.png',png(several(3)),'image/png')})
    assert r.status_code==200,r.text
    assert len(r.json()['fruits'])==3 and all(f['unet']['ready'] for f in r.json()['fruits'])
    r=client.post('/api/v1/analyze?method=rules&segmentation=opencv',files={'file':('p.png',png(apple()),'image/png')})
    assert r.status_code==200 and r.json()['unet'] is None


def test_missing_unet_is_explicit(monkeypatch,tmp_path):
    s=DefectSegmentation(tmp_path)
    def missing(): raise FileNotFoundError('missing')
    monkeypatch.setattr(s,'load',missing)
    monkeypatch.setattr(main,'defect_model',s)
    r=client.post('/api/v1/analyze?method=rules&segmentation=unet',files={'file':('p.png',png(apple()),'image/png')})
    assert r.status_code==503
