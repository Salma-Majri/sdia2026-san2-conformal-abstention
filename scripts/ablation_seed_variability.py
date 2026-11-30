"""
ablation_seed_variability.py - Sensibilité du MC-Dropout à la seed d'entraînement.
Compare ECE, accuracy et entropie des 3 seeds sur val.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]

sys.path.append(str(Path(__file__).parent.parent / "src"))

from uncertainty_metrics import expected_calibration_error, shannon_entropy

MCD_DIR = ROOT / "outputs" / "mcdropout"
LOGITS_DIR = ROOT / "outputs" / "logits"
FIG_DIR = ROOT / "outputs" / "figures" / "ablations"
FIG_DIR.mkdir(parents=True, exist_ok=True)

labels = np.load(LOGITS_DIR / "val_labels.npy").astype(np.int64)
seeds = [0, 1, 2]
eces, accs, ents = [], [], []

for s in seeds:
    p = np.load(MCD_DIR / f"mcdropout_val_seed{s}.npy").astype(np.float64)
    ece, _ = expected_calibration_error(p, labels)
    eces.append(ece)
    accs.append((p.argmax(1) == labels).mean())
    ents.append(shannon_entropy(p).mean())

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, vals, name in [(ax[0], accs, "Accuracy"), (ax[1], eces, "ECE"), (ax[2], ents, "Entropie")]:
    a.bar([f"seed {s}" for s in seeds], vals, color="#FF9800", edgecolor='black')
    a.set_title(name, fontsize=12, fontweight='bold')
    a.set_ylim(min(vals)*0.95, max(vals)*1.05)
    for i, v in enumerate(vals):
        a.text(i, v, f"{v:.3f}", ha='center', fontsize=10, fontweight='bold')

fig.suptitle("Ablation : variabilité inter-seed (MC-Dropout, val)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / "ablation_seed_variability.png", bbox_inches='tight')
print(f"✅ Ablation seed. Accuracy: {accs} | ECE: {eces} | Entropie: {ents}")
print(f"   Écart-type accuracy : {np.std(accs):.4f}")
print(f"   Figure : ablation_seed_variability.png")