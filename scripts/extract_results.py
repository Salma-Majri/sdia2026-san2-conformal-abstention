"""
extract_results.py - Metriques cles du run final (moyenne +- std sur les seeds).
Lit les JSON officiels produits par run_all.sh.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results"
FILES = [RES / "final_conformal.json", RES / "final_conformal_mcdropout-ensemble.json"]
METHODS = ["single", "mcdropout", "ensemble"]


def load():
    pm, cf = [], []
    for p in FILES:
        if not p.exists():
            print(f"[WARN] absent : {p.name}")
            continue
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        pm += d["probs_metrics"]
        cf += d["conformal"]
    return pm, cf


def ms(vals):
    v = np.array(vals, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def clean(r):
    return not r.get("sigma")


def main():
    pm, cf = load()
    print("=" * 70)
    print("RESULTATS CLES - SAN-2 (moyenne +- std sur les seeds, n = nb seeds)")
    print("=" * 70)

    print("\n1. ACCURACY & ECE sur test_id (sans bruit)")
    for m in METHODS:
        rows = [r for r in pm if r["method"] == m and r["split"] == "test_id" and clean(r)]
        if rows:
            a, sa, n = ms([r["acc"] for r in rows])
            e, se, _ = ms([r["ece"] for r in rows])
            print(f"{m:<10} acc {a:.3f} +- {sa:.3f}   ECE {e:.3f} +- {se:.3f}   (n={n})")

    print("\n2. COUVERTURE test_id (LAC marginal, source id, alpha=0.1, cible 0.90)")
    for m in METHODS:
        rows = [r for r in cf if r["method"] == m and r["split"] == "test_id"
                and r["alpha"] == 0.1 and r["source"] == "id"
                and r["score"] == "lac" and r["conditioning"] == "marginal"
                and clean(r) and r.get("n_ood") in (None, 0)]
        if rows:
            c, sc, n = ms([r["coverage"] for r in rows])
            s, _, _ = ms([r["mean_set_size"] for r in rows])
            k, _, _ = ms([r["selective_risk"] for r in rows])
            print(f"{m:<10} cov {c:.3f} +- {sc:.3f}   taille {s:.2f}   risque_sel {k:.3f}   (n={n})")

    print("\n3. BRUIT FORT (sigma=0.02) : accuracy et chute vs sans bruit")
    for m in METHODS:
        c0 = [r["acc"] for r in pm if r["method"] == m and r["split"] == "test_id" and clean(r)]
        c1 = [r["acc"] for r in pm if r["method"] == m and r["split"] == "test_id" and r.get("sigma") == 0.02]
        if c0 and c1:
            a1 = np.mean(c1)
            print(f"{m:<10} acc {a1:.3f}   chute {a1 - np.mean(c0):+.1%}")

    print("\n4. OOD (centre 3)")
    for m in METHODS:
        rows = [r for r in pm if r["method"] == m and r["split"] == "test_ood"]
        if rows:
            a, sa, n = ms([r["acc"] for r in rows])
            e, se, _ = ms([r["ece"] for r in rows])
            print(f"{m:<10} acc {a:.3f} +- {sa:.3f}   ECE {e:.3f} +- {se:.3f}   (n={n})")
    print("=" * 70)


if __name__ == "__main__":
    main()