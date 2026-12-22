"""
conditions.py — Les 3 conditions comparées, avec un protocole strictement commun

    simple   SimpleSegNet : pas de skip connections
    unet     U-Net        : + skip connections
    unet_wm  U-Net + WM   : + weight map de bordure dans la BCE

Pour une graine donnée, les trois voient les mêmes images, dans le même ordre,
avec les mêmes augmentations. U-Net et U-Net+WM partent aussi des mêmes poids
initiaux : seule la weight map les distingue.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.augmentations import get_train_transform, get_val_transform
from src.data.dataset import NucleusDataset
from src.models.baseline import SimpleSegNet
from src.models.unet import UNet
from src.training.engine import get_device, load_checkpoint, set_seed, train_model

CONDITIONS = {
    "simple":  {"label": "SimpleSegNet", "model": SimpleSegNet, "weight_map": False},
    "unet":    {"label": "U-Net",        "model": UNet,         "weight_map": False},
    "unet_wm": {"label": "U-Net + WM",   "model": UNet,         "weight_map": True},
}


def build_datasets(data_dir, splits, img_size=(256, 256)) -> dict[str, NucleusDataset]:
    """Un dataset en mémoire par lot. Seul le train est augmenté."""
    datasets = {}
    for name, ids in splits.items():
        tf = get_train_transform(img_size) if name == "train" else get_val_transform(img_size)
        datasets[name] = NucleusDataset(data_dir, ids=ids, transform=tf,
                                        img_size=img_size, cache=True)
    return datasets


def run_condition(name, seed, datasets, ckpt_dir, weight_maps=None,
                  epochs=50, batch_size=8, lr=1e-4, device=None):
    """Entraîne une condition, ou recharge son checkpoint s'il est terminé.

    Un checkpoint obtenu avec d'autres réglages (par exemple un essai à
    1 epoch) n'est pas réutilisé.

    Returns:
        (model, ckpt) — ckpt["history"] contient toujours les courbes complètes
    """
    cond = CONDITIONS[name]
    device = device or get_device()
    path = Path(ckpt_dir) / f"{name}_seed{seed}.pth"

    set_seed(seed)
    model = cond["model"](in_channels=3, out_channels=1)

    if path.exists():
        ckpt = load_checkpoint(model, path, device)
        wanted = {"epochs": epochs, "lr": lr}
        same = all(ckpt.get("config", {}).get(k) == v for k, v in wanted.items())
        if ckpt.get("finished") and same:
            print(f"{path.name} : déjà entraîné (meilleure epoch {ckpt['epoch']}), rechargé")
            return model, ckpt
        reason = "autres réglages (epochs, lr)" if ckpt.get("finished") else "entraînement interrompu"
        print(f"{path.name} : {reason}, on recommence")
        set_seed(seed)
        model = cond["model"](in_channels=3, out_channels=1)

    train_set = datasets["train"]
    train_set.transform = get_train_transform(train_set.img_size, seed=seed)
    if cond["weight_map"]:
        if weight_maps is None:
            raise ValueError("unet_wm demande weight_maps")
        train_set.weight_maps = weight_maps
    else:
        train_set.weight_maps = None

    # num_workers=0 : tout est déjà en mémoire, et l'ordre des tirages reste reproductible
    order = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              drop_last=True, generator=order)
    val_loader = DataLoader(datasets["val"], batch_size=batch_size)

    print(f"\n{cond['label']} (graine {seed})")
    ckpt = train_model(model, train_loader, val_loader, path, epochs=epochs, lr=lr,
                       device=device, config={"condition": name, "seed": seed})
    return model, ckpt
