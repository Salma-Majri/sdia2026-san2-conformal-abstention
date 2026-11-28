"""
validate_val.py - Vérification rapide des prédictions générées sur val.
Valide shapes, somme des probabilités, et accuracy (SEULEMENT sur val).
Usage : python scripts/validate_val.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).parent.parent / "src"))
from utils import ROOT

LOGITS_DIR = ROOT / "outputs" / "logits"
MCD_DIR = ROOT / "outputs" / "mcdropout"
ENS_DIR = ROOT / "outputs" / "ensembles"


def check(path, labels):
    p = np.load(path).astype(np.float64)
    assert p.shape == (len(labels), 8), f"{path.name}: shape {p.shape} != ({len(labels)}, 8)"
    assert np.allclose(p.sum(1), 1.0, atol=1e-3), f"{path.name}: lignes ne somment pas à 1"
    acc = (p.argmax(1) == labels).mean()
    print(f"   {path.name} | shape={p.shape} | acc_val={acc:.4f}")
    return acc


def main():
    y = np.load(LOGITS_DIR / "val_labels.npy").astype(np.int64)
    print(f"🔎 Validation sur val (n={len(y)})")

    print("\n[MC-Dropout]")
    accs = [check(MCD_DIR / f"mcdropout_val_seed{s}.npy", y) for s in (0, 1, 2)]
    print(f"  → moyenne : {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    print("\n[Ensemble]")
    check(ENS_DIR / "ensemble_val.npy", y)

    print("\n🎉 Tous les contrôles passés. Prêt pour le run final de Salma.")


if __name__ == "__main__":
    main()