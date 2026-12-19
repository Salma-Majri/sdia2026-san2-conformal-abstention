<div align="center">

# SAN-2 : Incertitude calibrée et abstention en aide au diagnostic

**Prédiction conforme sous décalage de distribution, sur FED-ISIC 2019**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--50-EE4C2C?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-FED--ISIC%202019-0A7B83?style=for-the-badge)
![Protocole](https://img.shields.io/badge/Protocole-v1.1-2E7D32?style=for-the-badge)
![Seeds](https://img.shields.io/badge/Seeds-0%2C%201%2C%202-F9A825?style=for-the-badge)
![Statut](https://img.shields.io/badge/Statut-r%C3%A9sultats%20finaux-1565C0?style=for-the-badge)

Projet de fin de module, IA avancée (Master SDIA, ENSET Mohammedia, 2026-2027)

[Question](#question-de-recherche) · [Données](#données) · [Protocole](#protocole) · [Installation](#installation) · [Reproduire](#reproduire-les-résultats) · [Résultats](#résultats-principaux) · [Équipe](#équipe-et-encadrement)

</div>

---

## Question de recherche

> La prédiction conforme tient-elle sa garantie de couverture sur une tâche de diagnostic lorsque la distribution de test change (nouveau centre d'acquisition, bruit d'acquisition, sous-population rare, déséquilibre de prévalence), et quel taux d'abstention faut-il payer pour la rétablir ?

---

## Données

**Données :** FED-ISIC 2019 ([Hugging Face — flwrlabs/fed-isic2019](https://huggingface.co/datasets/flwrlabs/fed-isic2019)), 18 597 images dermoscopiques, 8 classes, 6 centres. Seul le split HF `train` est utilisé.  

**Licence & redistribution :** soumises aux conditions de la [plateforme ISIC](https://www.isic-archive.com/) (et à la fiche du jeu de données sur Hugging Face). Les images ne sont pas redistribuées dans ce dépôt : elles sont récupérées via script (`src/splits.py` / `src/dataset.py`) à la révision figée dans `configs/protocol.yaml` (`d1457caea44f57dfe855bcf67e2ec09bb06781e9`)

Centre OOD principal : **3** (jamais vu à l'entraînement). L'entraînement est centralisé : le caractère multi-centres du jeu sert à créer un décalage de domaine réel.

| Split | Origine | Taille | Usage |
|---|---|---:|---|
| `train` | centres 0, 1, 2, 4, 5 | 10 913 | Entraînement |
| `val` | centres sources | 1 679 | Early stopping, réglages, pilote du bruit |
| `calib` | centres sources | 2 518 | Calibration conforme ID |
| `test_id` | centres sources | 1 680 | Évaluation ID (lecture unique) |
| `ood_calib_pool` | centre 3 | 361 | Calibration conforme OOD (few-shot) |
| `test_ood` | centre 3 | 1 446 | Évaluation OOD (lecture unique) |

---

## Protocole

Figé avant les résultats : [`configs/protocol.yaml`](configs/protocol.yaml) et [`docs/protocol.md`](docs/protocol.md). Version courante : **v1.1** (tag `protocol-v1.1`), `sigma_levels` fixés après le pilote sur val. Modèle : ResNet-50 pré-entraîné ImageNet, seeds d'entraînement 0, 1, 2, seed des splits 0.

> [!IMPORTANT]
> **Règles du run final.** Le test n'est lu qu'une fois par expérience ; le script refuse de s'exécuter si le fichier de sortie existe déjà, si l'arbre git est modifié, ou si `sigma_levels` est nul. Aucun réglage n'est fait sur le test.

### Décalages évalués

| Décalage | Construction |
|---|---|
| **Bruit d'acquisition** | Bruit gaussien, sigma 0.01 / 0.0125 / 0.02, appliqué à `test_id` uniquement |
| **Nouveau centre** | `test_ood` (centre 3), calibration ID, OOD few-shot ou mixte |
| **Sous-population rare** | Groupes par centre (4, 5) et par classe rare (3, 5, 6, 7), évaluation par groupe sans rééchantillonnage |
| **Déséquilibre de prévalence** | Rééchantillonnage pondéré (200 tirages de 1680), scénarios uniform / inverse / rare_boost, calibration inchangée |

---

## Structure du dépôt

<details>
<summary><b>Afficher l'arborescence</b></summary>

```text
configs/protocol.yaml        Protocole figé
docs/protocol.md             Protocole expliqué
data/download.py             Téléchargement des données
data/splits/                 Indices des splits (JSON versionnés)
src/splits.py                Génération des splits
src/utils.py                 Config, seeds, chargement dataset / splits / modèle
src/dataset.py               Dataset PyTorch (bruit gaussien optionnel, déterministe par image)
src/train.py                 Entraînement (single, seeds 0, 1, 2)
src/extract_logits.py        Extraction des logits par split
src/pilot_noise.py           Pilote du bruit sur val
src/metrics.py               Accuracy, F1, NLL, ECE et temperature scaling (val)
src/conformal.py             LAC, APS, marginal / par classe, sources de calibration
src/shifts.py                Sous-population rare, déséquilibre de prévalence
src/mc_dropout.py            MC-Dropout
src/ensembles.py             Ensembles de modèles
src/uncertainty_metrics.py   Entropie, information mutuelle, courbes risque-couverture
src/run_conformal.py         Expériences conformes (modes smoke et final)
scripts/                     Figures et tableaux de synthèse
outputs/results/             Résultats versionnés (JSON, CSV, Markdown)
outputs/figures/             Figures
run_all.sh                   Pipeline complet en une commande
```

</details>

---

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
```

---

## Reproduire les résultats

### Commande unique

```bash
bash run_all.sh
```

> [!NOTE]
> Le script est relançable : une étape dont la sortie existe déjà est ignorée (`deja fait`), ce qui protège la règle de lecture unique du test. `SKIP_TRAIN=1 bash run_all.sh` saute l'entraînement si les checkpoints sont déjà présents.

### Fichiers de résultats

| Fichier | Contenu |
|---|---|
| `final_conformal.json` | Run principal (single) : conforme, sous-population, prévalence |
| `final_conformal_no_ts.json` | Ablation : sans temperature scaling |
| `final_conformal_nood50-100-361.json` | Ablation : taille de la calibration OOD |
| `final_conformal_mcdropout-ensemble.json` | MC-Dropout et ensembles |
| `alpha_table_{id,mixed,ood_few_shot}.csv` / `.md` | Sensibilité à alpha (0.05, 0.10, 0.20) |

---

## Résultats principaux

Moyenne sur 3 seeds, alpha = 0.10 (cible de couverture 0.90), calibration ID, score LAC marginal.

### Modèles

| Méthode | Accuracy test_id | Accuracy OOD | ECE test_id |
|---|---:|---:|---:|
| Single | 0.759 ± 0.012 | 0.541 ± 0.018 | 0.025 |
| MC-Dropout | 0.759 ± 0.010 | 0.543 ± 0.013 | 0.051 |
| Ensemble | 0.804 | 0.566 | 0.040 |

### Couverture sous décalage (single, LAC)

| Évaluation | Couverture marginale | Couverture par classe | Abstention (marginal) |
|---|---:|---:|---:|
| test_id | 0.903 | 0.896 | 0.439 |
| test_id + bruit sigma 0.02 | 0.773 | 0.789 | 0.399 |
| test_ood (calibration ID) | 0.725 | 0.787 | 0.577 |

### Constats

1. **Bruit.** Le bruit fait chuter la couverture sans augmenter l'abstention : le modèle reste confiant à tort, le risque sélectif augmente.
2. **Nouveau centre.** La calibration ID ne tient pas la garantie (LAC) ou sur-couvre fortement (APS marginal : 0.940, ensembles de taille 4.2).
3. **Calibration few-shot.** Une calibration few-shot sur le centre cible rétablit la couverture (environ 0.88 à 0.90) au prix d'une abstention de 86 à 90 %.
4. **Prévalence.** Sous déséquilibre de prévalence, la couverture marginale se dégrade nettement ; la couverture par classe reste proche de 0.90.
5. **Modèles.** Le temperature scaling améliore l'ECE mais pas la couverture. MC-Dropout se comporte comme le modèle simple ; l'ensemble améliore l'accuracy sans corriger la couverture OOD.

---

## Figures

Les figures de la partie conforme sont préfixées `conformal_` dans `outputs/figures/`. Les figures d'incertitude, de comparaison et d'analyse OOD sont dans les sous-dossiers `uncertainty/`, `comparison/` et `ood_analysis/`.

---

## État d'avancement

- [x] Structure du projet, splits, protocole figé
- [x] Dataset, entraînement (seeds 0, 1, 2), extraction des logits
- [x] Pilote du bruit sur val, logits bruités sur test_id
- [x] Métriques et temperature scaling
- [x] Prédiction conforme (LAC, APS, marginal, par classe)
- [x] Expérience principale : ID, bruit, nouveau centre
- [x] Décalages : sous-population rare, déséquilibre de prévalence
- [x] Ablations conformes (temperature scaling, taille de calibration OOD)
- [x] MC-Dropout et ensembles
- [x] Analyse des erreurs et figures
- [x] Script unique `run_all.sh`
- [x] Article

---

## Équipe et encadrement

| | |
|---|---|
| **Auteurs** | Salma Majri, Fatima Zahra Massane |
| **Encadrant** | Pr. Soufiane Hamida |
| **Institution** | Master SDIA, ENSET Mohammedia (2026-2027) |
