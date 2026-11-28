"""Libellés partagés : trois catégories de qualité et décisions de tri associées."""
CLASS_NAMES = ['Bonne qualité', 'Qualité moyenne', 'Défectueux']
# Tri : bonne -> acceptée ; moyenne -> déclassée (catégorie 2) ; défectueuse -> rejetée.
# « À vérifier » est réservé à l'INCERTITUDE (faible confiance, segmentation douteuse, désaccord).
SORT_DECISIONS = ['Accepté', 'Déclassé', 'Rejeté']
UNKNOWN_QUALITY = 'Indéterminé'
METHODS = ('hybrid', 'cnn', 'rules')

DEFAULT_RULE_THRESHOLDS = {'low_percent': 10.007467513346585, 'high_percent': 32.65775818306046}
