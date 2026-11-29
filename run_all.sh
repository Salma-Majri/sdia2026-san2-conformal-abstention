#!/usr/bin/env bash
# =====================================================================
# run_all.sh : reproduit toute l'experience SAN-2 (protocole v1.1) d'une seule commande.
#
#     bash run_all.sh
#
# Le script est relancable : une etape dont la sortie existe deja est sautee.
# Le mode final de run_conformal.py n'est execute qu'UNE fois par configuration
# (il refuse de tourner si son fichier de sortie existe ou si git n'est pas propre).
#
# Variables optionnelles :
#   PYTHON=python3       interpreteur a utiliser
#   SKIP_TRAIN=1         ne pas entrainer (checkpoints deja presents)
# GPU recommande (Colab T4) pour l'entrainement et l'extraction des logits.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
SEEDS="0 1 2"
SIGMAS="0.01 0.0125 0.02"        # niveaux fixes dans configs/protocol.yaml (leger, moyen, fort)

step() { printf '\n==== %s ====\n' "$1"; }

# ---------------------------------------------------------------------
step "1/8 Donnees (revision Hugging Face figee) et splits"
# ---------------------------------------------------------------------
$PY data/download.py
SPLITS=data/splits/splits_ood3_seed0.json
if [ ! -f "$SPLITS" ]; then
  $PY src/splits.py --main_ood_center 3 --seed 0 --out "$SPLITS"
fi

# ---------------------------------------------------------------------
step "2/8 Entrainement ResNet-50 (3 seeds)"
# ---------------------------------------------------------------------
if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  for s in $SEEDS; do
    if [ ! -f "checkpoints/resnet50_main_seed${s}.pt" ]; then
      $PY src/train.py --seed "$s"
    fi
  done
fi

# ---------------------------------------------------------------------
step "3/8 Extraction des logits (sans bruit)"
# ---------------------------------------------------------------------
for s in $SEEDS; do
  if [ ! -f "outputs/logits/test_ood_seed${s}.npy" ]; then
    $PY src/extract_logits.py --seed "$s"
  fi
done

# ---------------------------------------------------------------------
step "4/8 Pilote du bruit sur val (seed 0) puis logits bruites de test_id"
# ---------------------------------------------------------------------
# Le pilote a deja fixe sigma_levels dans configs/protocol.yaml (v1.1).
# On le relance seulement si son resultat est absent.
if [ ! -f outputs/results/pilot_noise_seed0.json ]; then
  $PY src/pilot_noise.py --seed 0
fi
for s in $SEEDS; do
  for sg in $SIGMAS; do
    if [ ! -f "outputs/logits/test_id_seed${s}_sigma${sg}.npy" ]; then
      $PY src/extract_logits.py --seed "$s" --splits test_id --noise_sigma "$sg"
    fi
  done
done

# ---------------------------------------------------------------------
step "5/8 Metriques et temperature scaling (val)"
# ---------------------------------------------------------------------
$PY src/metrics.py

# ---------------------------------------------------------------------
step "6/8 MC-Dropout et ensembles (partie Fatima) : generation des probabilites"
# ---------------------------------------------------------------------
# Les fichiers attendus par run_conformal.py :
#   outputs/mcdropout/mcdropout_{split}_seed{N}[_sigma{s}].npy
#   outputs/ensembles/ensemble_{split}[_sigma{s}].npy
if [ ! -d outputs/mcdropout ] && [ -f src/mc_dropout.py ]; then
  $PY src/mc_dropout.py
fi
if [ ! -d outputs/ensembles ] && [ -f src/ensembles.py ]; then
  $PY src/ensembles.py
fi
if [ ! -d outputs/mcdropout ] || [ ! -d outputs/ensembles ]; then
  echo "(MC-Dropout / ensembles : fichiers absents, etape sautee)"
fi

# ---------------------------------------------------------------------
step "7/8 Prediction conforme : run final et ablations (UNE execution chacun)"
# ---------------------------------------------------------------------
$PY src/run_conformal.py --mode smoke      # verification du pipeline : calib -> val, AUCUN test lu

run_final() {   # $1 = fichier de sortie attendu, reste = arguments
  out="$1"; shift
  if [ -f "$out" ]; then
    echo "deja fait : $out"
  else
    $PY src/run_conformal.py --mode final "$@"
  fi
}
run_final outputs/results/final_conformal.json
run_final outputs/results/final_conformal_no_ts.json --no_ts
run_final outputs/results/final_conformal_nood50-100-361.json --n_ood 50 100 361
# NB : ne pas ajouter "single" ici : il est deja evalue ci-dessus, et le test ne se lit qu'une fois.
if [ -d outputs/mcdropout ] && [ -d outputs/ensembles ]; then
  run_final outputs/results/final_conformal_mcdropout-ensemble.json --methods mcdropout ensemble
fi

# ---------------------------------------------------------------------
step "8/8 Figures et tableau alpha"
# ---------------------------------------------------------------------
$PY scripts/make_figures.py
$PY scripts/make_conformal_figures.py
$PY scripts/alpha_table.py
for f in extract_results make_uncertainty_figures make_comparison_figures \
         compute_mutual_information ablation_seed_variability; do
  if [ -f "scripts/${f}.py" ]; then $PY "scripts/${f}.py"; else echo "(scripts/${f}.py absent, saute)"; fi
done

echo
echo "Termine. Resultats : outputs/results/   Figures : outputs/figures/"