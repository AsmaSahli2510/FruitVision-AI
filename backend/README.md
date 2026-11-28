# FruitVision AI — Backend FastAPI 🍎

Backend de **tri intelligent et contrôle qualité visuelle des pommes**, conforme au notebook `FruitVision_AI_Controle_Qualite_Complet.ipynb`. **Aucune reconnaissance de variété de fruit** : ce prototype accepte des photos de **pommes** seulement.

## Fonctionnalités (pipeline de l'énoncé)

1. **Acquisition** : upload JPEG/PNG/WebP + contrôle des conditions de prise de vue (éclairage, contraste, netteté, dominante couleur) avec avertissements ; `scripts/make_lighting_variants.py` simule d'autres éclairages ; protocole dans `dataset/README.md`.
2. **Détection et segmentation** : segmentation OpenCV (seuillage couleur + GrabCut) ; **détection de plusieurs fruits** par image (transformée de distance + watershed), chaque fruit est analysé séparément.
3. **Caractéristiques** : HSV (moyenne et écart-type, teinte circulaire), **indice d'homogénéité de couleur**, Lab, texture, densité de contours, circularité, solidité, rapport d'aspect.
4. **Défauts** : zones suspectes typées **tache / meurtrissure / zone pourrie** (heuristique) avec surface et sévérité.
5. **Classification** — les deux approches de l'énoncé, au choix via `?method=` :
   - `rules` : Computer Vision classique **sans modèle** (règles R1–R5 explicables) ;
   - `cnn` : MobileNetV2, trois grades ;
   - `hybrid` (défaut) : fusion des deux ; sans modèle `.keras`, repli explicite sur les règles.
6. **Tri et visualisation** : catégorie (Bonne qualité / Qualité moyenne / Défectueux), décision **Accepté / Déclassé / Rejeté**, image annotée des fruits triés, masque, zones suspectes et superposition.

« **À vérifier** » est réservé à l'incertitude (confiance Softmax < 0,60, segmentation douteuse, désaccord CNN / règles). Ce n'est pas le grade « Qualité moyenne » (décision : **Déclassé**).

Historique SQLite (migré automatiquement), statistiques, export CSV, comparaison chiffrée (`/api/v1/comparison`) et Swagger sur `/docs`.

> **Limites scientifiques :** les zones suspectes sont des heuristiques sans masques de vérité terrain ; les grandes taches uniformes peuvent être sous-estimées (référence locale de couleur). Les scores Softmax ne sont pas des probabilités calibrées. Une image externe ne démontre pas la fraîcheur interne. Aucun pilotage de convoyeur.

## 1. Installer (Windows PowerShell)

Depuis le dossier `FruitVision_AI_Backend` :

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

La première installation de TensorFlow est volumineuse. Python 3.11 est une version conseillée ; installer Python 3.11 si nécessaire. Sur Linux/macOS : `python3 -m venv .venv && source .venv/bin/activate`.

## 2. Récupérer les fichiers du notebook Kaggle

Terminer l'exécution du notebook fourni, puis **Save Version → Save & Run All**. Dans ses sorties, télécharger `fruitvision_backend_artifacts.zip` et extraire **exactement** ces deux fichiers dans `models/` :

```
models/
  fruitvision_quality_3grades.keras
  quality_config.json
```

Le notebook peut également exporter des rapports CSV pour le mémoire, mais ils ne sont pas nécessaires au fonctionnement de l'API. Sans ces fichiers, `method=cnn` renvoie **503** ; `method=rules` fonctionne sans modèle ; `hybrid` bascule sur les règles avec un avertissement.

## 3. Démarrer le serveur

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Swagger : http://127.0.0.1:8000/docs
- État du modèle : http://127.0.0.1:8000/model/status
- Santé : http://127.0.0.1:8000/health

**Aucun serveur Kaggle nécessaire** : le modèle `.keras` est chargé sur ton ordinateur par TensorFlow.

## 4. Tester dans Swagger

1. Ouvrir `/docs`.
2. `POST /api/v1/analyze` → **Try it out** → choisir une photo de pomme → **Execute**.
3. La réponse contient `acquisition`, `detection`, `summary`, `fruits[]` (chacun avec `prediction`, `cnn`, `rules`, `vision`, `visualizations`) ; `prediction`/`vision` au premier niveau reprennent le premier fruit.
4. Ouvrir les chemins de `visualizations` pour le masque et les zones suspectes.
5. `GET /api/v1/stats` et `GET /api/v1/analyses` permettent d'afficher les résultats cumulés.

Exemple de structure de réponse **illustrative, non prédiction réelle** :

```json
{
  "prediction": {
    "grade": 1,
    "quality": "Qualité moyenne",
    "decision": "À vérifier",
    "confidence": 0.82,
    "scores": {"Bonne qualité": 0.08, "Qualité moyenne": 0.82, "Défectueux": 0.10},
    "manual_review": false,
    "review_threshold": 0.60
  },
  "vision": {
    "segmentation_ok": true,
    "suspect_percent": 12.3,
    "regions": 2,
    "features": {"h_mean": 9.0, "s_mean": 150.0, "v_mean": 171.0, "texture_mean": 4.1, "circularity": 0.8},
    "warning": "Masque de zones suspectes heuristique, pas une segmentation validée de défauts."
  }
}
```

La réponse réelle inclut aussi `id`, `timestamp`, `filename`, `scope`, `visualizations` et `warnings`.

## Routes disponibles

| Méthode | Route | Fonction |
|---|---|---|
| GET | `/health` | Santé de l'API |
| GET | `/model/status` | Vérification du modèle et de la configuration |
| POST | `/api/v1/analyze?method=hybrid\|cnn\|rules&multi=true` | Pipeline complet, 1 ou plusieurs pommes (multipart, champ `file`) |
| GET | `/api/v1/comparison` | Accord CNN/règles en usage réel + rapport de benchmark s'il existe |
| GET | `/api/v1/visualizations/{id}/{kind}` | PNG : `mask`, `suspect`, `overlay`, `crop` ou `detection` |
| GET | `/api/v1/analyses` | Historique paginé (`limit`, `offset`) |
| GET | `/api/v1/analyses/{id}` | Détail d'une analyse |
| GET | `/api/v1/stats` | Nombre analysé, distribution des grades et décisions |
| GET | `/api/v1/export.csv` | Export CSV de l'historique |
| GET | `/docs` | Swagger UI |

## 5. Liaison avec React

Dans React (Vite), par exemple :

```javascript
const form = new FormData();
form.append('file', selectedFile);
const response = await fetch('http://127.0.0.1:8000/api/v1/analyze', {
  method: 'POST',
  body: form,
});
if (!response.ok) throw new Error(await response.text());
const data = await response.json();
console.log(data.prediction.quality, data.prediction.decision);
// Pour afficher la superposition :
const overlayUrl = `http://127.0.0.1:8000${data.visualizations.overlay}`;
```

Ne pas forcer un `Content-Type` dans `fetch` pour `FormData`. Les origines Vite autorisées par défaut sont `http://localhost:5173` et `http://127.0.0.1:5173`. Modifier `FRUITVISION_CORS_ORIGINS` si nécessaire.

## 6. Tests et évaluation

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

Les tests utilisent des pommes synthétiques et un CNN simulé : ils vérifient le fonctionnement, **pas la précision**.

**Évaluation chiffrée** (accuracy, F1, matrices de confusion, robustesse à l'éclairage) sur un jeu annoté placé dans `dataset/` :

```powershell
python -m scripts.benchmark --data dataset            # règles vs CNN vs hybride
python -m scripts.benchmark --data dataset --no-cnn   # règles seules
```

Le rapport `reports/benchmark.json` est affiché automatiquement dans la page « Comparaison ». Aucun rapport n'est fourni : il doit être calculé sur vos images annotées.

## Architecture

```
FruitVision_AI_Backend/
├── app/
│   ├── main.py         # endpoints FastAPI, validation uploads, Swagger
│   ├── inference.py    # chargement du modèle Keras et inférence
│   ├── vision.py       # segmentation, caractéristiques, défauts typés
│   ├── detection.py    # détection multi-fruits (watershed)
│   ├── rules.py        # classification par règles (sans modèle)
│   ├── pipeline.py     # fusion CNN/règles, annotation de tri
│   ├── acquisition.py  # contrôle éclairage / netteté
│   ├── augment.py      # simulation de conditions d'éclairage
│   ├── settings.py     # configuration CORS et fichiers
│   └── store.py        # SQLite, historique et statistiques
├── models/             # ajouter le .keras et le JSON depuis Kaggle
├── scripts/            # benchmark.py, make_lighting_variants.py
├── dataset/ reports/   # jeu annoté (à fournir) et rapports
├── tests/
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## Notes d'architecture et de sécurité

- Usage local / démonstration académique. Ajouter authentification, TLS, restrictions de débit et stockage externe avant exposition publique.
- Pas d'images brutes conservées automatiquement : seuls les masques et superpositions de visualisation restent en local ; les noms de fichiers et les résultats sont conservés dans SQLite.
- Ne pas publier les modèles de plusieurs dizaines de Mo dans GitHub sans Git LFS ou stockage d'artefacts adapté.
- Sauvegarder les artefacts Kaggle après le calcul. Les variables RAM et les fichiers éphémères de session ne sont pas persistants par défaut.
