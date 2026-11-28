# FruitVision AI — Backend FastAPI 🍎

Backend de **tri intelligent et contrôle qualité visuelle des pommes**, conforme au notebook `FruitVision_AI_Controle_Qualite_Complet.ipynb`. **Aucune reconnaissance de variété de fruit** : ce prototype accepte des photos de **pommes** seulement.

## Fonctionnalités

- Analyse d'une photo de pomme JPEG/PNG/WebP avec **MobileNetV2**, **trois grades visuels** : `Bonne qualité`, `Qualité moyenne`, `Défectueux`.
- Correspondance de tri : `Accepté`, `À vérifier`, `Rejeté`.
- Si confiance Softmax `< 0.60` (seuil expérimental du notebook) ou segmentation impossible : `À vérifier` pour inspection humaine. **Ce statut d'incertitude n'est PAS le grade « Qualité moyenne »**.
- Segmentation du fruit principal, couleurs HSV/Lab, texture et forme, carte des **zones suspectes** et visualisation superposée (OpenCV).
- Historique local SQLite, statistiques et export CSV.
- Documentation Swagger interactive : `/docs` ; schéma OpenAPI : `/openapi.json`.
- CORS limité à la machine de développement ; taille de fichiers plafonnée ; types d'images contrôlés.

> **Limite scientifique :** zones suspectes OpenCV = heuristiques (pas masques de défauts validés). Les scores Softmax ne sont pas des probabilités calibrées de salubrité. Une image externe ne démontre pas la fraîcheur interne. La solution ne détecte pas plusieurs fruits dans une image et ne pilote pas de convoyeur.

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

Le notebook peut également exporter des rapports CSV pour le mémoire, mais ils ne sont pas nécessaires au fonctionnement de l'API. Sans ces deux fichiers, l'API démarre et renvoie **503** sur la prédiction : le backend **ne prétend pas qu'un modèle absent est chargé**.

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
3. La réponse JSON contient `prediction`, `vision` et `visualizations`.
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
| POST | `/api/v1/analyze` | Prédiction des 3 grades + OpenCV (multipart, champ `file`) |
| GET | `/api/v1/visualizations/{id}/{kind}` | PNG : `mask`, `suspect` ou `overlay` |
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

## 6. Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests unitaires de l'API et du traitement d'image avec **modèle simulé** ; les tests ne prétendent pas évaluer la précision du vrai modèle. L'accuracy / le F1-score / la matrice de confusion sont calculés dans le notebook sur le jeu de test annoté.

## Architecture

```
FruitVision_AI_Backend/
├── app/
│   ├── main.py         # endpoints FastAPI, validation uploads, Swagger
│   ├── inference.py    # chargement du modèle Keras et inférence
│   ├── vision.py       # segmentation et anomalies OpenCV du notebook
│   ├── settings.py     # configuration CORS et fichiers
│   └── store.py        # SQLite, historique et statistiques
├── models/             # ajouter le .keras et le JSON depuis Kaggle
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
