"""
transfer.py — Transfert de la fluorescence (source) vers l'histologie (cible)

Question : quand on dispose de peu d'images annotées du nouveau domaine, que
gagne-t-on à partir d'un modèle entraîné sur un autre domaine ?

Lots
    source : images de fluorescence, avec les lots train / val / calib / test
             déjà définis dans splits.py
    cible  : images d'histologie, coupées en un test fixe et une réserve.
             Le modèle source n'en voit aucune.

Dans la réserve, on tire k images annotées. Pour un même tirage, les images
sont emboîtées : les 5 premières font partie des 10 premières, etc. Entre deux
valeurs de k, seul le nombre d'images change.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from src.data.augmentations import get_train_transform
from src.data.modality import FLUORESCENCE, HISTOLOGY
from src.models.losses import BCEDiceLoss
from src.models.unet import UNet
from src.training.engine import get_device, set_seed

METHODS = {
    "scratch": "De zéro",
    "frozen": "Fine-tuning, encodeur gelé",
    "full": "Fine-tuning complet",
}


# ── Lots ────────────────────────────────────────────────────────────────────


def make_transfer_splits(modality: dict[str, str], splits: dict[str, list[str]],
                         n_test: int = 40, seed: int = 42) -> tuple[dict, dict]:
    """Retourne (source, cible) : {train, val, calib, test} et {pool, test}."""
    source = {lot: [i for i in ids if modality[i] == FLUORESCENCE] for lot, ids in splits.items()}
    ids = sorted(i for i, m in modality.items() if m == HISTOLOGY)
    if len(ids) <= n_test:
        raise ValueError(f"{len(ids)} images d'histologie : trop peu pour un test de {n_test}")
    ids = [ids[j] for j in np.random.default_rng(seed).permutation(len(ids))]
    return source, {"test": sorted(ids[:n_test]), "pool": sorted(ids[n_test:])}


def draw_indices(n_pool: int, k: int, draw: int) -> list[int]:
    """k indices de la réserve pour le tirage ``draw`` (emboîtés quand k augmente)."""
    if k > n_pool:
        raise ValueError(f"k = {k} mais la réserve n'a que {n_pool} images")
    return np.random.default_rng(1000 + draw).permutation(n_pool)[:k].tolist()


def map_images(dataset, fn):
    """Copie d'un dataset en mémoire, avec fn appliquée à chaque image uint8."""
    out = copy.copy(dataset)
    out._cache = [(fn(image), mask) for image, mask in dataset._cache]
    return out


def invert(image: np.ndarray) -> np.ndarray:
    return 255 - image


def invert_gray(image: np.ndarray) -> np.ndarray:
    gray = image.astype(np.float32).mean(axis=2)
    return np.repeat((255 - gray).round().astype(np.uint8)[..., None], 3, axis=2)


# ── Entraînement avec peu d'images ──────────────────────────────────────────


def init_model(method: str, source_state: dict, seed: int):
    """Modèle de départ : poids aléatoires (scratch) ou poids du modèle source."""
    if method not in METHODS:
        raise ValueError(method)
    set_seed(seed)
    model = UNet(in_channels=3, out_channels=1)
    if method != "scratch":
        model.load_state_dict(source_state)
    if method == "frozen":
        for part in (model.encoder, model.bottleneck):
            part.requires_grad_(False)
    return model


def _set_train_mode(model, method: str) -> None:
    model.train()
    if method == "frozen":        # sinon la batch norm de l'encodeur continuerait à bouger
        model.encoder.eval()
        model.bottleneck.eval()


def train_few_shot(model, method, pool, indices, seed, steps=600, batch_size=8,
                   lr=1e-4, pos_weight=6.2, device=None):
    """Entraîne pendant un nombre FIXE de pas et garde les derniers poids.

    Avec k images annotées, il n'y a pas de lot de validation : choisir la
    meilleure epoch demanderait des annotations supplémentaires, et les prendre
    dans le test fausserait le score. Le learning rate descend donc jusqu'à 0
    (cosinus) et on garde le modèle final. Le budget est le même pour toutes
    les méthodes et tous les k.
    """
    device = device or get_device()
    model.to(device)
    data = copy.copy(pool)
    data.transform = get_train_transform(pool.img_size, seed=seed)
    order = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(indices, replacement=True, num_samples=steps * batch_size, generator=order)
    loader = DataLoader(Subset(data, indices), batch_size=batch_size, sampler=sampler)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    criterion = BCEDiceLoss(bce_weight=0.5, pos_weight=pos_weight)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    _set_train_mode(model, method)
    for batch in loader:
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(batch["image"].to(device))
        loss = criterion(logits.float(), batch["mask"].to(device))
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.eval()
