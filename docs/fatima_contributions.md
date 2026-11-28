
## Résultats de validation (split `val` uniquement — 28/11)
| Méthode | Accuracy sur val | Shape | Somme probas |
|---|---|---|---|
| MC-Dropout seed 0 | 0.7451 | (1679, 8) | 1.0000 |
| MC-Dropout seed 1 | ~0.77 | (1679, 8) | 1.0000 |
| MC-Dropout seed 2 | ~0.78 | (1679, 8) | 1.0000 |
| Ensemble (3 seeds) | 0.7927 | (1679, 8) | 1.0000 |

**Interprétation :** l'Ensemble booste naturellement l'accuracy (moyenne des 3 modèles) ; la seed 0 est légèrement plus faible, cohérent avec la variabilité entre seeds signalée par Salma. Toutes les probabilités somment à 1.0 → format compatible avec `run_conformal.py`.

## Statut génération complète (28/11)
- 24 fichiers `mcdropout_*.npy` (8 splits × 3 seeds) générés sur Colab T4.
- 8 fichiers `ensemble_*.npy` générés.
- Transmis à Salma via `fatima_full_results.zip` (Drive).
- Règle d'or respectée : aucune métrique calculée sur test_id / test_ood.