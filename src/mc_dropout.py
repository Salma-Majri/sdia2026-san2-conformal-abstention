"""
mc_dropout.py - Inférence MC-Dropout pour SAN-2.
- 20 passes, dropout actif, BatchNorm en eval.
- Sortie : probabilités BRUTES [N, 8] au format .npy (somme = 1).
- Pas de temperature scaling.
Adapté à l'architecture de Salma (ISICDataset, build_transform, load_hf_dataset).
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).parent))
from utils import (ROOT, set_seed, load_config, build_model, 
                   load_hf_dataset, load_split_indices, get_device)
from dataset import ISICDataset, build_transform

MC_DIR = ROOT / "outputs" / "mcdropout"
NUM_PASSES = 20


def run_mc_passes(model, dataloader, device, num_passes=NUM_PASSES, seed=None):
    """
    Fait N passes d'inférence avec Dropout activé.
    """
    if seed is not None:
        set_seed(seed)
    
    model.eval()
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            m.train()
    
    all_probs = []
    all_labels = []
    all_indices = []
    
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 3:
                images, labels, indices = batch
            else:
                images, labels = batch
                indices = torch.arange(len(labels))
            
            images = images.to(device)
            labels_np = labels.cpu().numpy()
            
            batch_probs = []
            for _ in range(num_passes):
                logits = model(images)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                batch_probs.append(probs)
            
            mean_probs = np.mean(batch_probs, axis=0)
            
            all_probs.append(mean_probs)
            all_labels.append(labels_np)
            
            # CORRECTION : forcer indices en tableau 1D numpy
            if torch.is_tensor(indices):
                idx_np = indices.cpu().numpy()
            else:
                idx_np = np.asarray(indices)
            idx_np = np.atleast_1d(idx_np)  # garantit un tableau 1D
            all_indices.append(idx_np)
            
    return (np.concatenate(all_probs, axis=0), 
            np.concatenate(all_labels), 
            np.concatenate(all_indices))


def generate_mcdropout(cfg, split, seed, sigma=None, num_passes=NUM_PASSES):
    """Génère les prédictions MC-Dropout pour un split donné."""
    device = get_device()
    set_seed(seed)
    
    # 1. Charger le modèle
    model = build_model(cfg).to(device)
    checkpoint_path = ROOT / "checkpoints" / f"resnet50_main_seed{seed}.pt"
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        model.load_state_dict(state['model'])
    else:
        model.load_state_dict(state)
    
    # 2. Charger les données (comme dans train.py de Salma)
    hf = load_hf_dataset(cfg)
    split_indices = load_split_indices(cfg)
    indices = split_indices[split]
    
    # 3. Dataset et Dataloader
    # noise_sigma=0.0 par défaut, sinon on applique le bruit
    noise = sigma if sigma is not None else 0.0
    transform = build_transform(cfg, train=False, noise_sigma=noise)
    dataset = ISICDataset(hf, indices, transform, return_index=True)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)
    
    # 4. Inférence MC-Dropout
    probs, labels, ids = run_mc_passes(model, dataloader, device, num_passes, seed=seed)
    
    # 5. Vérifications strictes
    assert probs.shape == (len(labels), cfg["dataset"]["n_classes"]), \
        f"Shape inattendu : {probs.shape}"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3), \
        "Les probabilités ne somment pas à 1"
    
    # 6. Sauvegarde .npy
    MC_DIR.mkdir(parents=True, exist_ok=True)
    sigma_suffix = f"_sigma{sigma}" if sigma else ""
    out_path = MC_DIR / f"mcdropout_{split}_seed{seed}{sigma_suffix}.npy"
    np.save(out_path, probs)
    print(f"✅ {out_path} | shape={probs.shape} | sum_check={probs[0].sum():.4f}")
    
    return probs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/protocol.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--num_passes", type=int, default=NUM_PASSES)
    ap.add_argument("--val_only", action="store_true",
                    help="Ne générer que val (pour développement)")
    args = ap.parse_args()
    
    cfg = load_config(args.config)
    splits = ["val"] if args.val_only else ["val", "calib", "ood_calib_pool", "test_id", "test_ood"]
    sigmas = [None, 0.01, 0.0125, 0.02]
    
    for seed in args.seeds:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
        for split in splits:
            for sigma in sigmas:
                # On n'applique le bruit que sur test_id
                if split != "test_id" and sigma is not None:
                    continue
                generate_mcdropout(cfg, split, seed, sigma, args.num_passes)


if __name__ == "__main__":
    main()