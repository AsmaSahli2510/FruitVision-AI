import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .decisions import CLASS_NAMES

NEW_COLUMNS = {'group_id': 'TEXT', 'fruit_index': 'INTEGER', 'fruit_count': 'INTEGER', 'method': 'TEXT',
               'cnn_quality': 'TEXT', 'rules_quality': 'TEXT', 'color_homogeneity': 'REAL', 'detail_json': 'TEXT'}


class AnalysisStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = folder / 'fruitvision.sqlite3'
        self.images = folder / 'visualizations'
        self.images.mkdir(exist_ok=True)
        self.initialize()

    def connect(self):
        con = sqlite3.connect(self.db, timeout=15)
        con.row_factory = sqlite3.Row
        return con

    def initialize(self):
        with self.connect() as con:
            con.execute('''CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                filename TEXT NOT NULL, quality TEXT, grade INTEGER,
                decision TEXT NOT NULL, confidence REAL,
                suspect_percent REAL, regions INTEGER,
                segmentation_ok INTEGER NOT NULL, scores_json TEXT NOT NULL
            )''')
            existing = {r['name'] for r in con.execute('PRAGMA table_info(analyses)')}
            for col, kind in NEW_COLUMNS.items():       # migration d'une ancienne base
                if col not in existing:
                    con.execute(f'ALTER TABLE analyses ADD COLUMN {col} {kind}')

    def new_id(self):
        return uuid4().hex

    def add(self, *, ident=None, group_id=None, fruit_index=1, fruit_count=1, filename, method,
            result, vision, cnn=None, rules=None, detail=None):
        ident = ident or uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        feats = vision.get('features') or {}
        with self.connect() as con:
            con.execute('''INSERT INTO analyses
                (id,timestamp,filename,quality,grade,decision,confidence,suspect_percent,regions,
                 segmentation_ok,scores_json,group_id,fruit_index,fruit_count,method,cnn_quality,
                 rules_quality,color_homogeneity,detail_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (ident, now, filename[:200], result['quality'], result['grade'], result['decision'],
                 result['confidence'], vision.get('suspect_percent'), vision.get('regions'),
                 int(vision['segmentation_ok']), json.dumps(result.get('scores') or {}, ensure_ascii=False),
                 group_id or ident, fruit_index, fruit_count, method,
                 (cnn or {}).get('quality'), (rules or {}).get('quality'), feats.get('color_homogeneity'),
                 json.dumps(detail, ensure_ascii=False) if detail is not None else None))
        return ident, now

    @staticmethod
    def _dict(row, with_detail=False):
        d = dict(row)
        d['scores'] = json.loads(d.pop('scores_json'))
        d['segmentation_ok'] = bool(d['segmentation_ok'])
        detail = d.pop('detail_json', None)
        if with_detail and detail:
            d['detail'] = json.loads(detail)
        return d

    def list(self, limit=50, offset=0):
        with self.connect() as con:
            rows = con.execute('SELECT * FROM analyses ORDER BY timestamp DESC, fruit_index ASC LIMIT ? OFFSET ?',
                               (limit, offset)).fetchall()
        return [self._dict(r) for r in rows]

    def get(self, ident):
        with self.connect() as con:
            row = con.execute('SELECT * FROM analyses WHERE id=?', (ident,)).fetchone()
        return self._dict(row, with_detail=True) if row else None

    def stats(self):
        with self.connect() as con:
            total = con.execute('SELECT COUNT(*) FROM analyses').fetchone()[0]
            rows = con.execute('SELECT decision, COUNT(*) as qty FROM analyses GROUP BY decision').fetchall()
            qualities = con.execute('SELECT quality, COUNT(*) as qty FROM analyses GROUP BY quality').fetchall()
            reviews = con.execute("SELECT COUNT(*) FROM analyses WHERE decision LIKE 'À vérifier%'").fetchone()[0]
            methods = con.execute('SELECT method, COUNT(*) as qty FROM analyses WHERE method IS NOT NULL GROUP BY method').fetchall()
            images = con.execute('SELECT COUNT(DISTINCT group_id) FROM analyses').fetchone()[0]
        return {'total': total, 'images': images, 'decisions': {r['decision']: r['qty'] for r in rows},
                'qualities': {r['quality']: r['qty'] for r in qualities},
                'methods': {r['method']: r['qty'] for r in methods},
                'review_count': reviews,
                'note': 'Statistiques des analyses de cette installation, pas une mesure de performance sur données annotées.'}

    def live_comparison(self):
        """Accord CNN / règles OpenCV sur les analyses réelles (aucune vérité terrain ici)."""
        with self.connect() as con:
            rows = con.execute('SELECT cnn_quality, rules_quality FROM analyses '
                               'WHERE cnn_quality IS NOT NULL AND rules_quality IS NOT NULL').fetchall()
        matrix = {c: {r: 0 for r in CLASS_NAMES} for c in CLASS_NAMES}
        agree = 0
        for r in rows:
            if r['cnn_quality'] in matrix and r['rules_quality'] in matrix[r['cnn_quality']]:
                matrix[r['cnn_quality']][r['rules_quality']] += 1
                agree += int(r['cnn_quality'] == r['rules_quality'])
        n = len(rows)
        return {'compared': n, 'agreement_rate': (agree / n) if n else None, 'matrix_cnn_rows_vs_rules_cols': matrix,
                'note': "Mesure l'accord entre les deux méthodes, pas leur exactitude (pas de vérité terrain)."}

    def csv(self):
        with self.connect() as con:
            rows = con.execute('SELECT * FROM analyses ORDER BY timestamp DESC, fruit_index ASC').fetchall()
        out = io.StringIO()
        cols = ['id', 'group_id', 'timestamp', 'filename', 'fruit_index', 'fruit_count', 'method', 'grade', 'quality',
                'decision', 'confidence', 'cnn_quality', 'rules_quality', 'suspect_percent', 'regions',
                'color_homogeneity', 'segmentation_ok']
        writer = csv.DictWriter(out, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            d = dict(row)
            writer.writerow({k: d.get(k) for k in cols})
        return out.getvalue().encode('utf-8-sig')
