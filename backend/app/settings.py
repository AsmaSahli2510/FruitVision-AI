from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv('FRUITVISION_MODEL_DIR', str(BASE_DIR / 'models'))).resolve()
DATA_DIR = Path(os.getenv('FRUITVISION_DATA_DIR', str(BASE_DIR / 'data'))).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = int(os.getenv('FRUITVISION_MAX_UPLOAD_MB', '12')) * 1024 * 1024
ALLOWED_ORIGINS = [s.strip() for s in os.getenv('FRUITVISION_CORS_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',') if s.strip()]
REPORT_DIR = Path(os.getenv('FRUITVISION_REPORT_DIR', str(BASE_DIR / 'reports'))).resolve()
