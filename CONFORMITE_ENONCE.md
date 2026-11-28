# Conformité à l'énoncé — Tri intelligent et contrôle qualité des fruits (pomme)

| Étape de l'énoncé | Implémentation | Fichiers |
|---|---|---|
| 1. Acquisition (états, éclairages, prises de vue) | Jeu AFruitDB + protocole de prise de vue ; contrôle automatique de l'éclairage/netteté ; simulation de 8 conditions d'éclairage | `backend/dataset/README.md`, `app/acquisition.py`, `app/augment.py`, `scripts/make_lighting_variants.py` |
| 2. Détection et segmentation (OpenCV, plusieurs fruits) | Seuillage couleur + GrabCut ; multi-fruits par distance transform + watershed | `app/vision.py`, `app/detection.py` |
| 3. Caractéristiques (couleur HSV et homogénéité, texture, contours) | HSV moy./σ (teinte circulaire), indice d'homogénéité, Lab, texture, densité de contours Canny, circularité, solidité, aspect | `app/vision.py` |
| 4. Détection des défauts (taches, meurtrissures, zones pourries) | Zones suspectes typées tache / meurtrissure / zone pourrie, surface, sévérité | `app/vision.py` |
| 5. Classification (règles OU Deep Learning) | **Les deux** : règles R1–R5 explicables et MobileNetV2, plus fusion hybride | `app/rules.py`, `app/inference.py`, `app/pipeline.py` |
| 6. Tri et visualisation | Fruit, zones défectueuses, catégorie, décision Accepté / Déclassé / Rejeté, image annotée multi-fruits | `app/main.py`, `frontend/src/App.jsx` |
| Comparaison des deux approches | Accord en usage réel + benchmark accuracy / F1 / matrices / robustesse éclairage | `scripts/benchmark.py`, page « Comparaison » |

## À faire de votre côté
- Lancer `python -m scripts.benchmark --data dataset` sur vos images annotées pour produire les chiffres du mémoire.
- Citer les limites : zones suspectes heuristiques non validées, pas de fraîcheur interne, détection multi-fruits par OpenCV (pas de YOLO).
