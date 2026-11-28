# Jeu de données (étape 1 — acquisition)

Source utilisée pour l'entraînement du CNN : **AFruitDB** (`Project-AgML/AFruitDB_fruit_grade_classification`,
pommes, trois grades). Pour tester le projet, placez ici un jeu annoté **sous cette forme** :

```
dataset/
  bonne_qualite/     (pommes saines)
  qualite_moyenne/   (défauts légers / maturité avancée)
  defectueux/        (taches étendues, meurtrissures, pourriture)
```

## Protocole de prise de vue recommandé

| Condition | À varier |
|---|---|
| Éclairage | lumière du jour, lampe chaude, lampe froide, faible lumière, ombre latérale |
| Fond | blanc / gris uni (idéal), tissu, plateau sombre |
| Angle | face, dessus, côté, pédoncule visible / non visible |
| Maturité / conservation | pomme fraîche, quelques jours, début de brunissement, pourrie |

L'API signale automatiquement les images sous-/sur-exposées ou floues (`acquisition` dans la réponse de `/api/v1/analyze`).

## Outils fournis

```bash
python -m scripts.make_lighting_variants --src dataset --dst dataset_variants   # simule d'autres éclairages
python -m scripts.benchmark --data dataset                                       # règles vs CNN vs hybride
```
