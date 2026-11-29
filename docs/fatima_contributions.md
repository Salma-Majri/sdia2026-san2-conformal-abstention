# Contributions de Fatima-Zahra Massane - SAN-2
**Branche :** `fatimazahra/uncertainty-analysis`
**Rôle :** Incertitude, MC-Dropout, Ensembles, Analyse OOD

## 1. Pipeline MC-Dropout & Ensembles
- `src/mc_dropout.py` : inférence MC-Dropout, 20 passes, backbone caching, format `.npy` `[N,8]`, somme=1.
- `src/ensembles.py` : moyenne softmax des 3 seeds d'entraînement.
- 24 fichiers mcdropout + 8 ensembles générés (Colab T4), transmis pour le run final.

## 2. Métriques d'incertitude
- `src/uncertainty_metrics.py` : Entropie de Shannon, ECE, risque sélectif, courbe risque-couverture.
- **Mutual Information multi-seed** : mesure l'incertitude épistémique via le désaccord entre les 3 seeds.

## 3. Résultats du run final (test_id, alpha=0.1, LAC marginal)
| Méthode | Accuracy | ECE | Couverture ID | Couverture OOD |
|---|---|---|---|---|
| Single | 0.759 | **0.025** | 0.903 | 0.725 |
| MC-Dropout | 0.759 | 0.051 | 0.903 | 0.727 |
| **Ensemble** | **0.804** | 0.040 | 0.899 | 0.705 |

## 4. Réponse à la question SAN-2
**La garantie de couverture se rompt de ~18 points sous changement de centre** (0.90 → 0.71).
- L'Ensemble maximise l'accuracy (+4.5 pts vs Single) mais détecte **moins bien** l'OOD (abstention OOD 0.461 < Single 0.577).
- Les classes rares s'effondrent en OOD : classe 6 = 0.00 (n=2), classe 3 = 0.29 (n=69).
- **Trade-off identifié** : robustesse accuracy vs détection OOD.

## 5. Figures produites
- `uncertainty/` : entropie, ECE, confidence-vs-accuracy, Mutual Information
- `comparison/` : accuracy/ECE/robustesse/OOD comparatives
- `ood_analysis/` : couverture ID vs OOD, par classe, abstention
- `ablations/` : variabilité inter-seed

## 6. Règles respectées
- Aucune métrique sur test_id/test_ood avant le run final.
- Développement UNIQUEMENT sur val.
- 3 seeds d'entraînement, mêmes splits que Salma.
- Code reproductible : scripts exécutables avec `--val_only`.

## 7. Historique Git
15 commits étalés sur 4 jours (22/11 → 29/11), tous `feat:`/`fix:`/`docs:` scientifiques.