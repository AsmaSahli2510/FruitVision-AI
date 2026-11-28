# FruitVision AI — Application complète 🍎

Interface React fidèle à la maquette crème/bordeaux demandée, avec **les deux pommes HD fournies en PNG transparent**, et backend FastAPI inclus.

## Organisation
```
FruitVision_AI_Fullstack/
├── frontend/           React + Vite + Recharts + Lucide
│   ├── src/App.jsx     Écrans et appels API
│   ├── src/styles.css  Design responsive bordeaux/rose/crème
│   └── public/assets/ Logo et pomme réelle HD + aperçu illustratif
└── backend/            API FastAPI fournie précédemment
```

## Démarrer sur Windows — deux terminaux VS Code

### Terminal 1 : backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Documentation : http://127.0.0.1:8000/docs

> Si les dépendances du backend sont déjà installées dans un autre dossier, vous pouvez continuer à utiliser ce backend existant, sans réinstallation. Le frontend pointe sur le port 8000.

### Terminal 2 : frontend
```powershell
cd frontend
npm install
npm run dev
```
Ouvrir http://127.0.0.1:5173

> Node 20+ recommandé. Les dépendances frontend sont listées dans `frontend/package.json`.

## Ajouter le modèle Kaggle

Terminer l'entraînement dans le notebook, exporter :
- `fruitvision_quality_3grades.keras`
- `quality_config.json`

Les placer dans `backend/models/` puis redémarrer FastAPI. Le backend attend exactement ces noms. Si vous utilisez un backend déjà installé ailleurs, ajoutez les deux fichiers dans **son** dossier `models/`.

Le mode sans modèle affiche l'interface et ses sections, mais **ne simule jamais une vraie analyse**. Une image illustrative provenant de la maquette apparaît avant le premier import ; aucun taux inventé n'est affiché comme mesure réelle.

## Écrans et actions
- **Analyse de fruit** : glisser-déposer ou parcourir, aperçu, lancement réel via POST `/api/v1/analyze`, progression, score par grade, décision, zoom, activer/masquer OpenCV, choix masque / superposition / image originale.
- **Historique** : analyses conservées dans SQLite, recherche, détails et image de superposition.
- **Statistiques** : donuts de répartition, acceptés/à vérifier/rejetés, évolution 7 jours (données enregistrées).
- **Comparaison** : explication OpenCV / MobileNetV2 ; aucune prétention à un classifieur SVM ajouté.
- **Rapport** : export CSV des analyses via `/api/v1/export.csv`.
- **État du service** : indicateur de modèle connecté et statut dans la cloche.

## Remarques scientifiques
- **Pomme uniquement**, conformément au dataset d'entraînement à trois grades.
- OpenCV met en évidence des *zones suspectes heuristiques* : pas des masques de défauts validés.
- Les scores Softmax ne sont pas des probabilités de salubrité calibrées.
- L'interface n'affiche pas de chiffres fictifs comme résultats réels ; toutes les statistiques proviennent du backend local.
- La notion « À vérifier (incertitude) » peut être distincte du grade « Qualité moyenne ».

## Photos HD
- `frontend/public/assets/logo-apple.png` — logo pomme stylisée RGBA.
- `frontend/public/assets/sidebar-apple.png` — pomme réaliste et feuille, RGBA.
- `frontend/public/assets/demo-inspection.jpg` — image **d'illustration** extraite de la maquette de référence (affichée seulement avant une analyse).

## Personnalisation des couleurs
Définie dans `frontend/src/styles.css` : sidebar `#5e1b2a` à `#4c1724`, accent `#81203b`, fond `#fff9f7`, rose doux `#ffb4c5`.
