import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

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

    def add(self, *, filename, result, vision):
        ident = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as con:
            con.execute('''INSERT INTO analyses
                (id,timestamp,filename,quality,grade,decision,confidence,
                 suspect_percent,regions,segmentation_ok,scores_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                (ident, now, filename[:200], result['quality'], result['grade'], result['decision'],
                 result['confidence'], vision.get('suspect_percent'), vision.get('regions'),
                 int(vision['segmentation_ok']), json.dumps(result['scores'], ensure_ascii=False)))
        return ident, now

    def list(self, limit=50, offset=0):
        with self.connect() as con:
            rows = con.execute('SELECT * FROM analyses ORDER BY timestamp DESC LIMIT ? OFFSET ?',
                               (limit, offset)).fetchall()
        return [self._dict(r) for r in rows]

    @staticmethod
    def _dict(row):
        d = dict(row)
        d['scores'] = json.loads(d.pop('scores_json'))
        d['segmentation_ok'] = bool(d['segmentation_ok'])
        return d

    def get(self, ident):
        with self.connect() as con:
            row = con.execute('SELECT * FROM analyses WHERE id=?', (ident,)).fetchone()
        return self._dict(row) if row else None

    def stats(self):
        with self.connect() as con:
            total = con.execute('SELECT COUNT(*) FROM analyses').fetchone()[0]
            rows = con.execute('SELECT decision, COUNT(*) as qty FROM analyses GROUP BY decision').fetchall()
            qualities = con.execute('SELECT quality, COUNT(*) as qty FROM analyses GROUP BY quality').fetchall()
            reviews = con.execute("SELECT COUNT(*) FROM analyses WHERE decision LIKE 'À vérifier%'").fetchone()[0]
        return {'total': total, 'decisions': {r['decision']: r['qty'] for r in rows},
                'qualities': {r['quality']: r['qty'] for r in qualities},
                'review_count': reviews,
                'note': 'Statistiques des analyses de cette installation, pas une mesure de performance sur données annotées.'}

    def csv(self):
        with self.connect() as con:
            rows = con.execute('SELECT * FROM analyses ORDER BY timestamp DESC').fetchall()
        out = io.StringIO()
        cols = ['id','timestamp','filename','grade','quality','decision','confidence','suspect_percent','regions','segmentation_ok']
        writer = csv.DictWriter(out, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            d = dict(row)
            writer.writerow({k: d[k] for k in cols})
        return out.getvalue().encode('utf-8-sig')
