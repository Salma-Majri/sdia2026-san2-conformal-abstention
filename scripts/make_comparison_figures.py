"""
make_comparison_figures.py - Génère les figures comparatives entre Single, MC-Dropout et Ensemble.
Lit le JSON du run final et produit des graphiques pour l'article.
"""
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))
from utils import ROOT

RESULTS_PATH = ROOT / "outputs" / "results" / "final_conformal_single-mcdropout-ensemble.json"
FIG_DIR = ROOT / "outputs" / "figures" / "comparison"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Style professionnel
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 300

# Chargement des données
with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

prob_metrics = data["probs_metrics"]
methods = ["single", "mcdropout", "ensemble"]
colors = {"single": "#2196F3", "mcdropout": "#FF9800", "ensemble": "#4CAF50"}

def get_metric(method, split, sigma=None, key="acc"):
    """Extrait une métrique du JSON."""
    rows = [r for r in prob_metrics if r["method"] == method and r["split"] == split]
    if sigma is not None:
        rows = [r for r in rows if r.get("sigma") == sigma]
    if rows:
        return rows[0][key], rows[0].get(f"{key}_std", 0)
    return None, None

# ==========================================
# FIGURE 1 : Accuracy et ECE sur test_id
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

accs = [get_metric(m, "test_id", key="acc")[0] for m in methods]
eces = [get_metric(m, "test_id", key="ece")[0] for m in methods]

# Barres Accuracy
axes[0].bar(methods, accs, color=[colors[m] for m in methods], edgecolor='black', width=0.6)
axes[0].set_title("Accuracy sur test_id (sans bruit)", fontsize=13, fontweight='bold')
axes[0].set_ylim(0.5, 0.9)
for i, v in enumerate(accs): 
    axes[0].text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)

# Barres ECE
axes[1].bar(methods, eces, color=[colors[m] for m in methods], edgecolor='black', width=0.6)
axes[1].set_title("Expected Calibration Error (ECE) sur test_id", fontsize=13, fontweight='bold')
axes[1].set_ylim(0, 0.1)
for i, v in enumerate(eces): 
    axes[1].text(i, v + 0.005, f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_acc_ece_test_id.png", bbox_inches='tight')
plt.close()

# ==========================================
# FIGURE 2 : Robustesse au bruit (Sigma)
# ==========================================
sigmas = [None, 0.01, 0.0125, 0.02]
sigma_labels = ["0 (Clean)", "0.01", "0.0125", "0.02"]

plt.figure(figsize=(10, 6))
for m in methods:
    accs_noise = [get_metric(m, "test_id", sigma=s, key="acc")[0] for s in sigmas]
    plt.plot(sigma_labels, accs_noise, 'o-', linewidth=2.5, markersize=8, 
             label=m.capitalize(), color=colors[m])

plt.title("Robustesse au bruit d'acquisition (test_id)", fontsize=14, fontweight='bold')
plt.xlabel("Niveau de bruit (sigma)", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.ylim(0.5, 0.85)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_robustness_noise.png", bbox_inches='tight')
plt.close()

# ==========================================
# FIGURE 3 : Performance OOD (Centre 3)
# ==========================================
plt.figure(figsize=(8, 5))
accs_ood = [get_metric(m, "test_ood", key="acc")[0] for m in methods]
plt.bar(methods, accs_ood, color=[colors[m] for m in methods], edgecolor='black', width=0.6)
plt.title("Accuracy OOD (Centre 3 - jamais vu)", fontsize=13, fontweight='bold')
plt.ylim(0.4, 0.7)
for i, v in enumerate(accs_ood): 
    plt.text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_accuracy_ood.png", bbox_inches='tight')
plt.close()

print(" 3 figures comparatives générées dans outputs/figures/comparison/")