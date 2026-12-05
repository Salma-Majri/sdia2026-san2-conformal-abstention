"""
compute_mutual_information.py - MI multi-seed sur val (incertitude épistémique).
Utilise les 3 fichiers mcdropout_val_seedX.npy déjà générés.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(Path(__file__).parent.parent / "src"))

from uncertainty_metrics import mutual_information_multi_seed, shannon_entropy

MCD_DIR = ROOT / "outputs" / "mcdropout"
LOGITS_DIR = ROOT / "outputs" / "logits"
FIG_DIR = ROOT / "outputs" / "figures" / "uncertainty"
FIG_DIR.mkdir(parents=True, exist_ok=True)

probs = [np.load(MCD_DIR / f"mcdropout_val_seed{s}.npy").astype(np.float64) for s in (0, 1, 2)]
labels = np.load(LOGITS_DIR / "val_labels.npy").astype(np.int64)

mi, pe = mutual_information_multi_seed(probs)
correct = (probs[0].argmax(1) == labels)

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(mi[correct], pe[correct], alpha=0.4, s=15, label="Correct", color="#4CAF50")
ax.scatter(mi[~correct], pe[~correct], alpha=0.4, s=15, label="Erreur", color="#F44336")
ax.set_xlabel("Mutual Information (épistémique)", fontsize=12)
ax.set_ylabel("Predictive Entropy (totale)", fontsize=12)
ax.set_title("Incertitude MC-Dropout sur val : MI vs Entropie\n"
             "Les erreurs (rouge) se concentrent en haute MI = le modèle hésite",
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_mutual_information_val.png", bbox_inches='tight')
print(f"✅ MI moyenne = {mi.mean():.4f} | Figure : fig4_mutual_information_val.png")