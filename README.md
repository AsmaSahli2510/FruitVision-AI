# 🍎 FruitVision AI

**Tri intelligent et contrôle qualité visuelle des fruits par Computer Vision**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)

FruitVision AI est une application web de contrôle qualité qui analyse des photographies de pommes, identifie les anomalies visibles, prédit leur catégorie de qualité et propose une décision de tri. Elle associe une approche classique de Computer Vision à deux réseaux de neurones : **MobileNetV2** pour la classification et **U-Net++** pour la segmentation des défauts.

> Projet académique — prototype d'aide à la décision portant exclusivement sur la qualité extérieure des pommes. Il ne constitue pas un dispositif de certification sanitaire.

## Sommaire

- [Objectifs](#objectifs)
- [Fonctionnalités](#fonctionnalités)
- [Architecture et pipeline](#architecture-et-pipeline)
- [Données et entraînement](#données-et-entraînement)
- [Résultats expérimentaux](#résultats-expérimentaux)
- [Technologies](#technologies)
- [Structure du projet](#structure-du-projet)
- [Installation et démarrage](#installation-et-démarrage)
- [Utilisation et démonstration](#utilisation-et-démonstration)
- [API REST](#api-rest)
- [Tests et reproductibilité](#tests-et-reproductibilité)
- [Limites et perspectives](#limites-et-perspectives)
- [Équipe et références](#équipe-et-références)

## Objectifs

- Automatiser l'inspection visuelle des pommes à partir d'images RGB.
- Isoler les fruits et extraire leurs caractéristiques de couleur, texture et forme.
- Localiser les défauts visibles et estimer leur surface.
- Classifier chaque pomme selon trois niveaux de qualité.
- Comparer objectivement la Computer Vision classique et le Deep Learning.
- Présenter les résultats, les statistiques et les décisions de tri dans une interface web.

| Classe de qualité | Décision de tri nominale |
| --- | --- |
| Bonne qualité | Accepté |
| Qualité moyenne | Déclassé |
| Défectueux | Rejeté |

La décision **À vérifier** est réservée aux cas d'incertitude, de segmentation douteuse ou de désaccord important entre les méthodes. Elle ne constitue pas une quatrième classe de qualité.

## Fonctionnalités

| Module | Description |
| --- | --- |
| Acquisition | Import JPEG, PNG ou WebP (12 Mo maximum par défaut) ; contrôle de l'éclairage, du contraste et de la netteté. |
| Détection | Localisation et recadrage de plusieurs pommes dans une même image, lorsque la détection le permet. |
| Analyse classique | Segmentation OpenCV, caractéristiques HSV/Lab, texture, contours et règles de décision. |
| Classification | Prédiction des trois grades avec MobileNetV2 et affichage des scores du modèle. |
| Segmentation | Masques binaires de défauts avec U-Net++, contours et estimation de surface visible affectée. |
| Comparaison | Visualisation OpenCV/U-Net++ côte à côte et consultation des métriques exportées du notebook. |
| Historique | Conservation locale des analyses et des visualisations dans SQLite et le système de fichiers. |
| Statistiques | Répartition des qualités, décisions de tri et évolution des analyses. |
| Rapport | Export CSV de l'historique. |

Deux sélecteurs indépendants sont disponibles dans l'interface :

| Classification | Localisation des défauts |
| --- | --- |
| Règles OpenCV | OpenCV |
| Deep Learning — MobileNetV2 | U-Net++ |
| Hybride — CNN + règles | Comparaison des deux masques |

## Architecture et pipeline

```mermaid
flowchart TD
    A[Image RGB importée dans React] --> B[API FastAPI]
    B --> C[Contrôle de la prise de vue]
    C --> D[Détection et isolation OpenCV]
    D --> E[Caractéristiques HSV, texture, contours]
    D --> F[MobileNetV2 : classification]
    D --> G[U-Net++ : segmentation binaire]
    E --> H[Règles OpenCV et zones suspectes]
    H --> I[Choix du mode de classification et fusion CNN / règles]
    F --> I
    I --> J[Catégorie et décision de tri]
    H --> K[Comparaison des masques et surfaces]
    G --> K
    J --> L[Interface, historique et statistiques]
    K --> L
    L --> M[(SQLite et visualisations locales)]
```

### 1. Computer Vision classique — OpenCV

L'approche classique utilise notamment le seuillage couleur, GrabCut et Watershed pour isoler les pommes, puis analyse les caractéristiques de couleur, de texture et de géométrie. Des règles explicables proposent un grade et des régions suspectes. La typologie des défauts proposée par ces règles est heuristique.

### 2. Classification — MobileNetV2

Le réseau convolutif pré-entraîné sur ImageNet est adapté à la classification en trois grades par Transfer Learning puis Fine-tuning. Il reçoit une image RGB de **160 × 160 × 3** et renvoie des scores pour les trois classes. La normalisation est intégrée au modèle exporté.

### 3. Segmentation — U-Net++

U-Net++ utilise un encodeur MobileNetV2 pré-entraîné et un décodeur à connexions imbriquées pour reconstruire un masque de défauts pixel par pixel. Contrairement au classificateur, il localise les anomalies sans prédire leur sous-type.

| Paramètre | Configuration |
| --- | --- |
| Entrée | RGB, 256 × 256 × 3, valeurs 0–255 |
| Prétraitement | Recadrage avec marge de 12 %, redimensionnement proportionnel et remplissage par couleur RGB médiane |
| Normalisation | Intégrée au modèle |
| Sortie | Carte de probabilités 256 × 256 × 1 |
| Seuil de segmentation | 0,30, sélectionné sur la validation |
| Paramètres à la construction | 929 065 (environ 3,54 Mio pour les poids) |
| Fonction de perte | Binary Cross-Entropy + Dice Loss |
| Optimiseur | Adam |

Le masque prédit est remis aux dimensions de l'image analysée. La fraction du fruit affectée est estimée en rapportant les pixels prédits à la silhouette du fruit calculée par OpenCV. Si cette silhouette est indisponible, la fraction de fruit n'est pas fournie.

### 4. Fusion hybride et décision

Le mode hybride compare la classification MobileNetV2 aux règles OpenCV. En cas d'accord, le grade commun est retenu ; un désaccord léger est traité selon la confiance du CNN ; un désaccord important déclenche une vérification humaine.

**Dans la version actuelle, U-Net++ intervient uniquement dans la localisation des défauts et la visualisation.** Son masque ne modifie pas directement la catégorie ou la décision hybride de tri.

## Données et entraînement

### Classification

Source : [AFruitDB — Project-AgML](https://huggingface.co/datasets/Project-AgML/AFruitDB_fruit_grade_classification).

Sous-ensemble de 453 images de pommes réparties en trois grades. Le notebook utilise un redimensionnement à 160 × 160, une séparation entraînement/validation/test et une augmentation réservée à l'entraînement. Le jeu de test contient 68 images.

### Segmentation

| Source | Images sources sélectionnées | Utilisation |
| --- | ---: | --- |
| [Apple (Rot, Mold, Decay)](https://universe.roboflow.com/alexander-jann-espia/apple-rot-mold-decay) | 86 | Pourritures et meurtrissures ; annotations COCO, CC BY 4.0 |
| [Penn State — Fruit Defects](https://universe.roboflow.com/penn-state-university/fruit_defects) | 70 | Défauts en verger ; annotations COCO, CC BY 4.0 |
| AFruitDB | 47 | Exemples visuellement sains, masques vides |
| **Total** | **203** | **206 échantillons après recadrage individuel** |

Les annotations polygonales des défauts sont converties en masques binaires. Les annotations de la pomme entière ne sont pas assimilées à des défauts. Les images saines sélectionnées après vérification visuelle possèdent un masque noir.

| Ensemble | Défauts annotés | Saines | Total |
| --- | ---: | ---: | ---: |
| Entraînement | 111 | 32 | 143 |
| Validation | 25 | 7 | 32 |
| Test | 23 | 8 | 31 |
| **Total** | **159** | **47** | **206** |

L'entraînement sur Kaggle GPU utilise des retournements et des rotations synchronisés entre image et masque, ainsi que des variations de luminosité et de contraste sur l'image seule. La recherche de quasi-doublons entre les ensembles n'a signalé aucune exclusion dans cette exécution ; elle ne garantit pas l'absence de toutes les images similaires.

- Phase 1 : 35 epochs, encodeur gelé, learning rate initial de 0,001.
- Phase 2 : Fine-tuning partiel de l'encodeur, learning rate initial de 0,00001 ; arrêt après 9 epochs par Early Stopping.
- Sélection selon la perte de validation ; modèle fine-tuné retenu (val_loss ≈ 0,6596).
- Calibration du seuil sur la validation uniquement, puis évaluation sur le test.

## Résultats expérimentaux

### Classification — MobileNetV2

Résultats du notebook de classification, sur 68 images de test :

| Modèle | Accuracy | F1-score macro |
| --- | ---: | ---: |
| MobileNetV2 — Transfer Learning | 83,82 % | 83,32 % |
| MobileNetV2 — Fine-tuning | **94,12 %** | **94,41 %** |

Matrice de confusion du modèle fine-tuné (lignes : classe réelle ; colonnes : classe prédite) :

| Réelle / Prédite | Bonne | Moyenne | Défectueuse |
| --- | ---: | ---: | ---: |
| Bonne | 30 | 0 | 0 |
| Moyenne | 4 | 17 | 0 |
| Défectueuse | 0 | 0 | 17 |

Le modèle a correctement classé 64 images sur 68. Les quatre erreurs concernent la qualité moyenne prédite comme bonne. Ces scores concernent l'expérience du notebook, et ne constituent pas une mesure de performance de bout en bout de l'application.

### Segmentation — OpenCV vs U-Net++

Évaluation sur les mêmes 31 recadrages de pommes (23 défectueux et 8 sains), avec le seuil U-Net++ fixé à 0,30 avant le test.

| Métrique | OpenCV | U-Net++ |
| --- | ---: | ---: |
| IoU macro (images défectueuses) | 4,10 % | **57,78 %** |
| Dice macro (images défectueuses) | 7,06 % | **69,08 %** |
| IoU micro | 3,16 % | **61,07 %** |
| Dice micro | 6,13 % | **75,83 %** |
| Précision pixel | 7,94 % | **70,47 %** |
| Rappel pixel | 4,99 % | **82,07 %** |
| Fraction moyenne de pixels prédits défectueux sur images saines | 0,69 % | **0,29 %** |
| Temps moyen mesuré par échantillon | **112 ms** | 189 ms |

Les durées sont celles du benchmark Kaggle, pas une garantie de latence sur un autre ordinateur. Le Dice macro progresse de 62,02 points sur ce test. Malgré l'amélioration, 5 images saines sur 8 présentent au moins un pixel prédit défectueux par U-Net++.

![Benchmark de segmentation](backend/reports/segmentation/benchmark.png)

| Source (images positives uniquement) | IoU U-Net++ | Dice U-Net++ |
| --- | ---: | ---: |
| Rot, Mold, Decay | 70,22 % | 81,44 % |
| Penn State | 41,60 % | 53,03 % |

Les résultats sont meilleurs sur les grandes zones de pourriture et les meurtrissures que sur certains défauts en verger. Les [résultats CSV](backend/reports/segmentation/benchmark_segmentation.csv), [prédictions](backend/reports/segmentation/test_predictions.png), [courbes d'apprentissage](backend/reports/segmentation/learning_curves.png) et [manifestes de séparation](backend/reports/segmentation/split_manifest.csv) sont inclus dans la mise à jour U-Net++.

### Exemple dans l'application

Sur la pomme défectueuse utilisée lors de la démonstration locale :

| Indicateur | Résultat observé |
| --- | --- |
| MobileNetV2 | Défectueux — score 99,9 % |
| OpenCV | 2 zones, surface suspecte estimée 0,59 % |
| U-Net++ | 1 zone, surface suspecte estimée 19,83 % |
| Décision hybride | À vérifier — désaccord CNN / règles |

Le masque U-Net++ couvre visuellement une part bien plus importante du défaut principal. Les deux surfaces restent des estimations ; aucune mesure manuelle de référence n'a été calculée pour cette démonstration. Le score de 99,9 % porte sur cette image, et non sur l'exactitude globale du modèle.

## Technologies

| Couche | Technologies |
| --- | --- |
| Frontend | React 18, Vite 6, CSS, Recharts, Lucide React |
| Backend | Python, FastAPI, Uvicorn |
| Computer Vision | OpenCV, NumPy, Pillow |
| Deep Learning | TensorFlow, Keras, MobileNetV2, U-Net++ |
| Stockage | SQLite, fichiers PNG locaux |
| Expérimentation | Kaggle, notebooks Jupyter, GPU |
| Tests | Pytest, HTTPX |

## Structure du projet

Arborescence simplifiée après application de la mise à jour U-Net++ :

```text
FruitVisionAi/
├── backend/
│   ├── app/
│   │   ├── main.py              # API REST
│   │   ├── acquisition.py       # Qualité de la prise de vue
│   │   ├── detection.py         # Détection multi-fruits
│   │   ├── vision.py            # Analyse OpenCV
│   │   ├── rules.py             # Classification par règles
│   │   ├── inference.py         # Classification MobileNetV2
│   │   ├── segmentation.py      # Inférence U-Net++
│   │   ├── pipeline.py          # Fusion CNN / règles et tri
│   │   ├── decisions.py         # Classes et décisions
│   │   ├── augment.py           # Variations de prise de vue
│   │   ├── settings.py          # Configuration
│   │   └── store.py             # Persistance SQLite
│   ├── models/
│   │   ├── fruitvision_quality_3grades.keras
│   │   ├── quality_config.json
│   │   ├── fruitvision_unetplusplus.keras
│   │   └── segmentation_config.json
│   ├── dataset/                 # Jeu de test de classification à fournir
│   ├── data/                    # SQLite et visualisations
│   ├── reports/segmentation/    # Résultats du notebook U-Net++
│   ├── scripts/                 # Benchmark et variations d'éclairage
│   ├── tests/                   # Tests API, vision et segmentation
│   ├── requirements.txt
│   └── requirements-dev.txt
├── frontend/
│   ├── public/assets/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── package.json
│   └── vite.config.js
└── README.md
```

## Installation et démarrage

### Prérequis

- Python 3.11 recommandé, avec pip.
- Node.js 20 ou supérieur et npm.
- Les deux fichiers `.keras` et leurs configurations JSON.
- Les archives du projet et de la mise à jour U-Net++ extraites dans la même racine, si la mise à jour n'a pas encore été appliquée.

Un GPU n'est pas nécessaire pour l'inférence locale. Kaggle n'est nécessaire que pour reproduire les entraînements, pas pour utiliser l'application.

### 1. Backend — terminal PowerShell

Depuis la racine du projet :

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Si l'environnement virtuel existe déjà, réutiliser celui-ci sans le recréer ni réinstaller inutilement les dépendances.

### 2. Frontend — deuxième terminal PowerShell

Depuis la racine du projet :

```powershell
cd frontend
npm ci
npm run dev
```

### 3. Accès aux services

| Service | Adresse |
| --- | --- |
| Application | http://127.0.0.1:5173 |
| API | http://127.0.0.1:8000 |
| Documentation Swagger | http://127.0.0.1:8000/docs |
| Santé du backend | http://127.0.0.1:8000/health |
| État des modèles | http://127.0.0.1:8000/model/status |

Vérifier `ready: true` pour la classification et `segmentation.ready: true` pour U-Net++ (seuil `0.3`). Laisser les deux terminaux ouverts pendant l'utilisation. Pour arrêter les services, utiliser `Ctrl+C` dans chaque terminal.

### Configuration facultative

| Variable | Valeur par défaut / rôle |
| --- | --- |
| `FRUITVISION_MODEL_DIR` | `backend/models` |
| `FRUITVISION_DATA_DIR` | `backend/data` |
| `FRUITVISION_REPORT_DIR` | `backend/reports` |
| `FRUITVISION_MAX_UPLOAD_MB` | `12` |
| `FRUITVISION_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` |
| `VITE_API_URL` | `http://127.0.0.1:8000` |

Les variables du backend sont lues depuis l'environnement du processus (par exemple `$env:FRUITVISION_MAX_UPLOAD_MB = "12"` dans PowerShell avant le démarrage). Le frontend utilise la configuration Vite, avec un exemple dans `frontend/.env.example`.

## Utilisation et démonstration

1. Ouvrir la page **Analyse de fruit** et importer une photo de pomme.
2. Sélectionner le mode de classification **Deep Learning**, **Règles OpenCV** ou **Hybride**.
3. Choisir **Comparaison** dans la section de localisation pour obtenir les deux masques.
4. Activer la détection de plusieurs fruits si nécessaire et lancer l'analyse.
5. Consulter le grade, les scores, la décision de tri, les contours et les surfaces suspectes.
6. Comparer les masques OpenCV et U-Net++ ; visualiser les erreurs éventuelles.
7. Consulter l'historique, les statistiques, le benchmark et exporter le rapport CSV.

Pour la démonstration, tester au minimum une pomme saine, une pomme légèrement abîmée, une pomme fortement défectueuse et une image de plusieurs pommes. Utiliser des images nouvelles et conserver les erreurs observées, pas seulement les bons résultats.

## API REST

| Méthode | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Santé du service |
| GET | `/model/status` | État des deux modèles |
| POST | `/api/v1/analyze` | Analyse d'une ou plusieurs pommes |
| GET | `/api/v1/visualizations/{analysis_id}/{kind}` | Masques et superpositions PNG |
| GET | `/api/v1/analyses` | Historique paginé |
| GET | `/api/v1/analyses/{analysis_id}` | Détails d'une analyse |
| GET | `/api/v1/stats` | Statistiques |
| GET | `/api/v1/comparison` | Comparaisons et résultats expérimentaux disponibles |
| GET | `/api/v1/export.csv` | Export CSV |

Paramètres de `POST /api/v1/analyze` : `method=hybrid|cnn|rules`, `multi=true|false`, `segmentation=opencv|unet|compare`. Le fichier est envoyé en multipart dans le champ `file`.

Exemple PowerShell (remplacer `pomme.jpg` par le chemin réel) :

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/analyze?method=hybrid&multi=true&segmentation=compare" -F "file=@pomme.jpg"
```

La réponse contient notamment `acquisition`, `detection`, `fruits`, `prediction`, `cnn`, `rules`, `vision`, `unet`, `visualizations` et `warnings`. En cas d'absence de U-Net++, les modes `unet` et `compare` peuvent retourner HTTP 503 ; le mode `opencv` reste disponible. En mode hybride, l'absence du CNN provoque un repli explicite vers les règles.

## Tests et reproductibilité

### Tests techniques

Depuis `backend/`, avec l'environnement Python activé :

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

La mise à jour U-Net++ comprend des tests de segmentation en plus des tests API et vision. Les tests techniques ne remplacent pas une évaluation sur des annotations réelles.

Pour vérifier la compilation du frontend, depuis `frontend/` :

```powershell
npm run build
```

### Benchmark de classification de l'application

Préparer un jeu de test indépendant, organisé ainsi :

```text
backend/dataset/
├── bonne_qualite/
├── qualite_moyenne/
└── defectueux/
```

Depuis `backend/` :

```powershell
python -m scripts.benchmark --data dataset
```

Le script compare les grades prédits par les règles, le CNN et le mode hybride, y compris sous différentes conditions simulées de prise de vue. Il génère `reports/benchmark.json` et `reports/benchmark.md`. Le rapport JSON est utilisé par la page Comparaison.

Le benchmark de classification complet de la version intégrée reste à exécuter sur un jeu indépendant. Le taux de mauvais tris doit également être évalué séparément sur les décisions finales (notamment les fruits défectueux acceptés et la proportion de cas à vérifier). Il ne faut pas assimiler automatiquement une erreur de classification à une mauvaise décision de tri lorsque le système demande un contrôle humain.

### Notebooks et modèles

Les notebooks sont fournis séparément des archives applicatives : `notebook-computer-vison.ipynb` pour la classification et `FruitVisionAI_UNetPlusPlus_Segmentation.ipynb` pour la segmentation. Pour reproduire U-Net++, importer le notebook dans Kaggle, joindre les deux sources COCO (archive `FruitVision_segmentation_sources.zip`), activer Internet et le GPU, puis exécuter les sections dans l'ordre. Vérifier visuellement les candidats sains avant de confirmer leur inclusion. La sélection utilisée ici exclut les indices 11, 12, 15, 19, 20, 26, 39, 41, 42, 47, 55, 56 et 58 de la liste originale de 60 candidats ; ne pas réutiliser ces indices si l'ordre des images change.

L'export `fruitvision_unetplusplus_export.zip` contient le modèle, sa configuration, les CSV et les figures. Copier le modèle et sa configuration dans `backend/models/` ; conserver les rapports dans `backend/reports/segmentation/`.

## Limites et perspectives

**Limites actuelles**

- Le modèle est spécialisé dans les pommes ; la généralisation à d'autres fruits n'est pas démontrée.
- Le jeu de segmentation est limité et les exemples sains sont majoritairement jaunes, issus d'une seule source.
- Les petits défauts, les variations naturelles de couleur, les ombres et les arrière-plans complexes peuvent provoquer des omissions ou des faux positifs.
- U-Net++ segmente les défauts de manière binaire, sans identifier leur nature exacte. Les annotations disponibles ne garantissent pas que tous les défauts visibles ont été annotés.
- Les métriques de segmentation sont calculées sur des recadrages annotés, pas sur une chaîne de détection et de tri complète.
- Les scores Softmax et les surfaces estimées ne constituent pas des mesures de fraîcheur interne ou de sécurité alimentaire.
- Le mode hybride ne tient pas encore compte du masque U-Net++ dans sa décision de tri. Aucun convoyeur physique n'est piloté.

**Perspectives**

- Enrichir le dataset avec des pommes saines rouges et vertes, ainsi que des petits défauts annotés.
- Calibrer et évaluer une fusion OpenCV + MobileNetV2 + U-Net++ sur des données de validation, puis sur un test indépendant.
- Finaliser le benchmark de classification et le taux de mauvais tris de bout en bout.
- Renforcer les tests de robustesse sous des éclairages, angles et fonds variés.
- Étendre le système à d'autres fruits et, éventuellement, à un dispositif physique de tri.

L'application est prévue pour un usage local. Une exposition publique nécessiterait des mesures supplémentaires de sécurité, d'authentification et de protection des données. Avant de publier sur GitHub, exclure les environnements virtuels, `node_modules/`, les données d'analyses privées et les caches ; utiliser Git LFS ou un stockage d'artefacts pour les modèles volumineux.

## Équipe et références

**Réalisé par :** Asma Sahli · Yassine Kreim · Omar Kalfat · Sara Zarrd.

Projet académique de Computer Vision.

### Références techniques et données

- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, 2018 — [article](https://arxiv.org/abs/1801.04381).
- Zhou et al., *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*, 2018 — [article](https://arxiv.org/abs/1807.10165).
- [AFruitDB — Project-AgML](https://huggingface.co/datasets/Project-AgML/AFruitDB_fruit_grade_classification).
- [Apple (Rot, Mold, Decay) — Roboflow Universe](https://universe.roboflow.com/alexander-jann-espia/apple-rot-mold-decay) — CC BY 4.0.
- [Fruit Defects — Penn State University, Roboflow Universe](https://universe.roboflow.com/penn-state-university/fruit_defects) — CC BY 4.0.
- [OpenCV](https://opencv.org/) · [TensorFlow](https://www.tensorflow.org/) · [Keras](https://keras.io/) · [FastAPI](https://fastapi.tiangolo.com/) · [React](https://react.dev/).

Les licences des sources de données doivent être respectées lors de leur réutilisation. Aucune licence de distribution du code du projet n'est déclarée ici en l'absence de choix explicite de l'équipe.

---

**FruitVision AI — La qualité, à chaque fruit.**
