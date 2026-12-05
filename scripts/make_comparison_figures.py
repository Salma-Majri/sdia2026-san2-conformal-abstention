"""
make_comparison_figures.py - Figures comparatives entre Single, MC-Dropout et Ensemble.
Moyenne +- std sur les seeds ; lignes sans bruit quand sigma=None.
"""
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "outputs" / "results" / "final_conformal_single-mcdropout-ensemble.json"
FIG_DIR = ROOT / "outputs" / "figures" / "comparison"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['savefig.dpi'] = 300

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

prob_metrics = data["probs_metrics"]
methods = ["single", "mcdropout", "ensemble"]
colors = {"single": "#2196F3", "mcdropout": "#FF9800", "ensemble": "#4CAF50"}


def get_metric(method, split, sigma=None, key="acc"):
    """Moyenne +- std sur les seeds ; filtre sigma=None par défaut."""
    rows = [r for r in prob_metrics if r["method"] == method and r["split"] == split]
    if sigma is None:
        rows = [r for r in rows if not r.get("sigma")]
    else:
        rows = [r for r in rows if r.get("sigma") == sigma]
    if not rows:
        return None, None
    vals = np.array([r[key] for r in rows], dtype=float)
    return vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0


# FIGURE 1 : Accuracy et ECE sur test_id
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

accs, accs_std = [], []
eces, eces_std = [], []
for m in methods:
    a, sa = get_metric(m, "test_id", key="acc")
    e, se = get_metric(m, "test_id", key="ece")
    accs.append(a); accs_std.append(sa)
    eces.append(e); eces_std.append(se)

axes[0].bar(methods, accs, yerr=accs_std, color=[colors[m] for m in methods], edgecolor='black', width=0.6)
axes[0].set_title("Accuracy sur test_id (sans bruit, moyenne seeds)", fontsize=13, fontweight='bold')
axes[0].set_ylim(0.5, 0.9)
for i, v in enumerate(accs):
    axes[0].text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)

axes[1].bar(methods, eces, yerr=eces_std, color=[colors[m] for m in methods], edgecolor='black', width=0.6)
axes[1].set_title("Expected Calibration Error (ECE) sur test_id", fontsize=13, fontweight='bold')
axes[1].set_ylim(0, 0.1)
for i, v in enumerate(eces):
    axes[1].text(i, v + 0.005, f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_acc_ece_test_id.png", bbox_inches='tight')
plt.close()

# FIGURE 2 : Robustesse au bruit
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

# FIGURE 3 : Performance OOD
plt.figure(figsize=(8, 5))
accs_ood, accs_ood_std = [], []
for m in methods:
    a, sa = get_metric(m, "test_ood", key="acc")
    accs_ood.append(a); accs_ood_std.append(sa)

plt.bar(methods, accs_ood, yerr=accs_ood_std, color=[colors[m] for m in methods], edgecolor='black', width=0.6)
plt.title("Accuracy OOD (Centre 3 - jamais vu)", fontsize=13, fontweight='bold')
plt.ylim(0.4, 0.7)
for i, v in enumerate(accs_ood):
    plt.text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_accuracy_ood.png", bbox_inches='tight')
plt.close()

print("✅ 3 figures comparatives régénérées (moyenne seeds, sigma filtré)")