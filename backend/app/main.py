"""FruitVision AI — FastAPI backend (pomme, trois grades visuels). Swagger: /docs."""
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import logging

import json
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from .settings import ALLOWED_ORIGINS, MODEL_DIR, DATA_DIR, MAX_UPLOAD_BYTES, REPORT_DIR
from .inference import QualityInference, ModelMissingError, decode_image
from .vision import encode_png
from .store import AnalysisStore
from .acquisition import assess_image_quality
from .decisions import CLASS_NAMES, SORT_DECISIONS
from .rules import load_thresholds
from . import pipeline

log = logging.getLogger('fruitvision')
inference = QualityInference(MODEL_DIR)
store = AnalysisStore(DATA_DIR)
RULE_THRESHOLDS = load_thresholds(MODEL_DIR)
VIS_KINDS = {'mask', 'suspect', 'overlay', 'crop', 'detection'}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if inference.model_path.is_file() and inference.config_path.is_file():
        try:
            inference.load()
            log.info('Modèle chargé')
        except Exception:
            log.exception('Le modèle ne peut pas être chargé ; /model/status donne le diagnostic')
    yield

app = FastAPI(
    title='FruitVision AI — API de contrôle qualité',
    version='2.0.0',
    description='Tri intelligent des pommes par Computer Vision : détection (multi-fruits), segmentation, caractéristiques HSV/texture/contours, défauts, classification en 3 qualités par règles OpenCV et/ou CNN, décision de tri. Aucun diagnostic de fraîcheur interne.',
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS,
                   allow_credentials=False, allow_methods=['GET', 'POST'], allow_headers=['*'])


def check_model():
    try:
        inference.load()
    except ModelMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log.exception('Chargement du modèle échoué')
        raise HTTPException(status_code=503, detail='Modèle indisponible ; consulter /model/status') from exc


def model_available():
    try:
        inference.load()
        return True
    except Exception:
        return False

async def read_image(file: UploadFile):
    allowed = {'image/jpeg', 'image/png', 'image/webp', 'application/octet-stream'}
    if file.content_type and file.content_type not in allowed:
        raise HTTPException(415, 'Formats acceptés : JPEG, PNG, WebP')
    try:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Image trop volumineuse')
        try:
            return decode_image(data)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    finally:
        await file.close()

@app.get('/', tags=['Service'])
def root():
    return {'service': 'FruitVision AI', 'scope': 'Qualité visuelle des pommes, pas reconnaissance du fruit', 'swagger': '/docs'}

@app.get('/health', tags=['Service'])
def health():
    return {'status': 'ok', 'model_ready': inference.model is not None}

@app.get('/model/status', tags=['Service'])
def model_status():
    return inference.status()

def _save_png(name, array):
    try:
        (store.images / name).write_bytes(encode_png(array))
    except OSError:
        log.exception('Impossible de sauvegarder %s', name)


@app.post('/api/v1/analyze', tags=['Analyse'], summary='Analyser une photo (1 ou plusieurs pommes)')
async def analyze(file: UploadFile = File(...),
                  method: Literal['hybrid', 'cnn', 'rules'] = Query('hybrid', description="'rules' : Computer Vision classique sans modèle ; 'cnn' : MobileNetV2 ; 'hybrid' : les deux fusionnés"),
                  multi: bool = Query(True, description='Détecter plusieurs fruits dans l\'image')):
    warnings = []
    if method == 'cnn':
        check_model()
    elif method == 'hybrid' and not model_available():
        method = 'rules'
        warnings.append('Modèle CNN indisponible : analyse par règles OpenCV uniquement.')
    rgb = await read_image(file)
    group_id = store.new_id()
    try:
        acquisition = assess_image_quality(rgb)
        if multi:
            mode, located = pipeline.locate_fruits(rgb)
        else:
            h, w = rgb.shape[:2]
            mode, located = 'single', [{'index': 1, 'bbox': {'x': 0, 'y': 0, 'w': w, 'h': h}, 'area_fraction': 1.0}]
        items = pipeline.split_inputs(rgb, mode, located)
        fruits = []
        for index, bbox, img in items:
            seg, cnn, rules, final, w_ = pipeline.analyze_fruit(img, method, inference, RULE_THRESHOLDS)
            warnings.extend(w_)
            ident = group_id if (mode == 'single') else store.new_id()
            vision = pipeline.vision_payload(seg)
            vis = {}
            if seg is not None:
                _save_png(f'{ident}_mask.png', seg['mask'])
                _save_png(f'{ident}_suspect.png', seg['suspect_mask'])
                _save_png(f'{ident}_overlay.png', seg['overlay'])
                _save_png(f'{ident}_crop.png', seg['rgb'])
                vis = {k: f'/api/v1/visualizations/{ident}/{p}' for k, p in
                       (('fruit_mask', 'mask'), ('suspect_mask', 'suspect'), ('overlay', 'overlay'), ('crop', 'crop'))}
            fruits.append({'id': ident, 'index': index, 'bbox': bbox, 'prediction': final, 'cnn': cnn,
                           'rules': rules, 'vision': vision, 'visualizations': vis})
    except ModelMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log.exception('Analyse échouée')
        raise HTTPException(500, 'Erreur pendant l’analyse') from exc

    detection_url = None
    try:
        _save_png(f'{group_id}_detection.png', pipeline.annotate_detection(rgb, fruits))
        detection_url = f'/api/v1/visualizations/{group_id}/detection'
    except Exception:
        log.exception('Image de détection non générée')

    timestamp = None
    for f in fruits:
        _, ts = store.add(ident=f['id'], group_id=group_id, fruit_index=f['index'], fruit_count=len(fruits),
                          filename=file.filename or 'image', method=method, result=f['prediction'],
                          vision=f['vision'], cnn=f['cnn'], rules=f['rules'], detail=f)
        timestamp = timestamp or ts
    summary = {'fruit_count': len(fruits)}
    for label in SORT_DECISIONS + ['À vérifier']:
        summary[label] = sum(1 for f in fruits if f['prediction']['decision'].startswith(label))
    first = fruits[0]
    if mode == 'multi':
        warnings.append(f'{len(fruits)} fruits détectés par OpenCV (seuillage couleur + watershed) : chacun est classé séparément.')
    return {
        'id': first['id'], 'group_id': group_id, 'timestamp': timestamp, 'filename': file.filename,
        'scope': 'pomme uniquement', 'method': method, 'acquisition': acquisition,
        'detection': {'mode': mode, 'fruit_count': len(fruits), 'image': detection_url},
        'summary': summary, 'fruits': fruits,
        'prediction': first['prediction'], 'cnn': first['cnn'], 'rules': first['rules'], 'vision': first['vision'],
        'visualizations': first['visualizations'],
        'warnings': list(dict.fromkeys(warnings + acquisition['warnings'] + [
            'Usage de démonstration : classement visuel, non une preuve de fraîcheur interne.',
            'Le seuil de confiance 0,60 est indicatif ; il ne garantit pas la qualité industrielle.',
            'Le modèle est entraîné sur les pommes uniquement.'])),
    }


@app.get('/api/v1/visualizations/{analysis_id}/{kind}', tags=['Analyse'])
def visualization(analysis_id: str, kind: str):
    if kind not in VIS_KINDS:
        raise HTTPException(404, 'Type de visualisation inexistant')
    if not (len(analysis_id) == 32 and all(c in '0123456789abcdef' for c in analysis_id)):
        raise HTTPException(404, 'Identifiant invalide')
    path = store.images / f'{analysis_id}_{kind}.png'
    if not path.is_file():
        raise HTTPException(404, 'Image non trouvée')
    return Response(path.read_bytes(), media_type='image/png')

@app.get('/api/v1/analyses', tags=['Historique'])
def history(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    return {'items': store.list(limit, offset), 'limit': limit, 'offset': offset}

@app.get('/api/v1/analyses/{analysis_id}', tags=['Historique'])
def analysis_detail(analysis_id: str):
    record = store.get(analysis_id)
    if record is None:
        raise HTTPException(404, 'Analyse inconnue')
    return record

@app.get('/api/v1/stats', tags=['Statistiques'])
def stats():
    return store.stats()

@app.get('/api/v1/export.csv', tags=['Statistiques'])
def export_csv():
    return Response(content=store.csv(), media_type='text/csv; charset=utf-8',
                    headers={'Content-Disposition': 'attachment; filename="fruitvision_analyses.csv"'})


@app.get('/api/v1/comparison', tags=['Statistiques'], summary='Comparer règles OpenCV et CNN')
def comparison():
    benchmark = None
    report = REPORT_DIR / 'benchmark.json'
    if report.is_file():
        try:
            benchmark = json.loads(report.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            log.exception('Rapport de benchmark illisible')
    return {'classes': CLASS_NAMES, 'decisions': SORT_DECISIONS, 'rule_thresholds': RULE_THRESHOLDS,
            'model_ready': inference.model is not None, 'live': store.live_comparison(), 'benchmark': benchmark}
