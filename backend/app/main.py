"""FruitVision AI — FastAPI backend (pomme, trois grades visuels). Swagger: /docs."""
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from PIL import Image

from .settings import ALLOWED_ORIGINS, MODEL_DIR, DATA_DIR, MAX_UPLOAD_BYTES
from .inference import QualityInference, ModelMissingError, decode_image
from .vision import segmentation_et_anomalies, encode_png
from .store import AnalysisStore

log = logging.getLogger('fruitvision')
inference = QualityInference(MODEL_DIR)
store = AnalysisStore(DATA_DIR)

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
    version='1.0.0',
    description='Classification visuelle de la qualité des pommes en 3 niveaux, segmentation et zones suspectes heuristiques. Aucun diagnostic de fraîcheur interne.',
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

@app.post('/api/v1/analyze', tags=['Analyse'], summary='Analyser une photo de pomme')
async def analyze(file: UploadFile = File(...)):
    check_model()
    rgb = await read_image(file)
    try:
        result = inference.predict_rgb(rgb)
        cv = segmentation_et_anomalies(rgb)
    except Exception as exc:
        log.exception('Analyse échouée')
        raise HTTPException(500, 'Erreur pendant l’analyse') from exc

    vision = {
        'segmentation_ok': cv is not None,
        'suspect_percent': cv['suspect_pct'] if cv else None,
        'regions': cv['regions'] if cv else None,
        'features': ({'h_mean': cv['h_mean'], 's_mean': cv['s_mean'], 'v_mean': cv['v_mean'],
                      'texture_mean': cv['texture_mean'], 'circularity': cv['circularity']} if cv else None),
        'warning': cv['warning'] if cv else 'Segmentation impossible : contrôle manuel nécessaire.',
        'localization_validated': False
    }
    if cv is None:
        result['decision'] = 'À vérifier (segmentation incertaine)'
        result['manual_review'] = True

    ident, timestamp = store.add(filename=file.filename or 'image', result=result, vision=vision)
    if cv:
        try:
            (store.images / f'{ident}_mask.png').write_bytes(encode_png(cv['mask']))
            (store.images / f'{ident}_suspect.png').write_bytes(encode_png(cv['suspect_mask']))
            (store.images / f'{ident}_overlay.png').write_bytes(encode_png(cv['overlay']))
        except OSError:
            log.exception('Impossible de sauvegarder les images de visualisation')
    return {
        'id': ident, 'timestamp': timestamp, 'filename': file.filename,
        'scope': 'pomme uniquement', 'prediction': result, 'vision': vision,
        'visualizations': ({'fruit_mask': f'/api/v1/visualizations/{ident}/mask',
                            'suspect_mask': f'/api/v1/visualizations/{ident}/suspect',
                            'overlay': f'/api/v1/visualizations/{ident}/overlay'} if cv else {}),
        'warnings': [
            'Usage de démonstration : classement visuel, non une preuve de fraîcheur interne.',
            'Le seuil de confiance 0,60 est indicatif ; il ne garantit pas la qualité industrielle.',
            'Le modèle est entraîné sur les pommes uniquement.'
        ]
    }

@app.get('/api/v1/visualizations/{analysis_id}/{kind}', tags=['Analyse'])
def visualization(analysis_id: str, kind: str):
    if kind not in {'mask','suspect','overlay'}:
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
