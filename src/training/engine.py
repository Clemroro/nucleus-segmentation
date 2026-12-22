"""
engine.py — Boucle d'entraînement et évaluation, communes aux notebooks et à train.py

Le checkpoint contient l'historique complet (loss, IoU, Dice par epoch). Avant,
il ne contenait que la meilleure val_loss : en rechargeant un modèle déjà
entraîné, les courbes et le tableau affichaient NaN.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.losses import BCEDiceLoss
from src.utils.metrics import dsb_score, label_components


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # couvre aussi CUDA


def _per_image_iou_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    """IoU et Dice de chaque image du batch, sans moyenne. Entrées (B, 1, H, W)."""
    pred, target = pred.flatten(1).float(), target.flatten(1).float()
    inter = (pred * target).sum(1)
    total = pred.sum(1) + target.sum(1)
    return (inter + eps) / (total - inter + eps), (2 * inter + eps) / (total + eps)


def run_epoch(loader, model, criterion, device, optimizer=None, scaler=None) -> dict:
    """Une passe sur le loader. Avec optimizer : entraînement ; sans : évaluation.

    Les moyennes sont faites par image : un dernier batch incomplet ne compte
    pas plus que les autres.
    """
    is_train = optimizer is not None
    model.train(is_train)
    use_amp = is_train and device.type == "cuda"   # évaluation toujours en float32
    loss_sum = iou_sum = dice_sum = 0.0
    n = 0

    with torch.set_grad_enabled(is_train):
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            weight = batch["weight"].to(device) if is_train and "weight" in batch else None

            with torch.autocast(device.type, enabled=use_amp):
                logits = model(imgs)
            # Loss calculée en float32 : la somme du Dice déborderait en float16
            logits = logits.float()
            loss = criterion(logits, masks, weight_map=weight)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            iou, dice = _per_image_iou_dice(logits.detach() > 0, masks)   # logit > 0 ⇔ p > 0.5
            b = len(imgs)
            loss_sum += loss.item() * b
            iou_sum += iou.sum().item()
            dice_sum += dice.sum().item()
            n += b

    return {"loss": loss_sum / n, "iou": iou_sum / n, "dice": dice_sum / n}


def train_model(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    ckpt_path: str | Path,
    epochs: int = 50,
    lr: float = 1e-4,
    pos_weight: float | None = 6.2,
    device: torch.device | None = None,
    config: dict | None = None,
    log_every: int = 5,
) -> dict:
    """Entraîne le modèle et garde les poids de l'epoch à la plus faible val_loss.

    Le fichier est écrit à chaque amélioration avec ``finished=False``, puis
    réécrit à la fin avec ``finished=True`` : un entraînement coupé par Colab
    n'est donc jamais pris pour un entraînement complet.

    À la sortie, ``model`` porte les poids de la meilleure epoch.
    """
    device = device or get_device()
    model.to(device)
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    criterion = BCEDiceLoss(bce_weight=0.5, pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history = {k: [] for k in ("train_loss", "val_loss", "val_iou", "val_dice", "lr")}
    best = {"epoch": 0, "val_loss": float("inf"), "model_state": None}
    config = {**(config or {}), "epochs": epochs, "lr": lr, "pos_weight": pos_weight}

    def save(finished: bool) -> None:
        torch.save({**best, "history": history, "config": config, "finished": finished}, ckpt_path)

    start = time.time()
    for epoch in range(1, epochs + 1):
        history["lr"].append(optimizer.param_groups[0]["lr"])
        tr = run_epoch(train_loader, model, criterion, device, optimizer, scaler)
        vl = run_epoch(val_loader, model, criterion, device)
        scheduler.step(vl["loss"])

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(vl["loss"])
        history["val_iou"].append(vl["iou"])
        history["val_dice"].append(vl["dice"])

        improved = vl["loss"] < best["val_loss"]
        if improved:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = {"epoch": epoch, "val_loss": vl["loss"], "model_state": state}
            save(finished=False)

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f"  ep {epoch:3d}/{epochs} | train={tr['loss']:.4f} val={vl['loss']:.4f} "
                  f"iou={vl['iou']:.4f} dice={vl['dice']:.4f} | "
                  f"{(time.time() - start) / 60:.1f} min{'  <-- best' if improved else ''}")

    if best["model_state"] is None:
        raise RuntimeError("val_loss n'a jamais été finie : l'entraînement a divergé")
    save(finished=True)
    model.load_state_dict(best["model_state"])
    return {**best, "history": history, "config": config, "finished": True}


def load_checkpoint(model, path: str | Path, device: torch.device | None = None) -> dict:
    """Charge les poids (ancien ou nouveau format) et retourne le contenu du fichier."""
    device = device or get_device()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return ckpt


@torch.no_grad()
def predict_probs(model, loader, device: torch.device | None = None):
    """Probabilités et masques vrais : (ids, probs, masks), tableaux (N, H, W)."""
    device = device or get_device()
    model.to(device).eval()
    ids, probs, masks = [], [], []
    for batch in loader:
        p = torch.sigmoid(model(batch["image"].to(device)).float())
        probs.append(p[:, 0].cpu().numpy())
        masks.append(batch["mask"][:, 0].numpy() > 0.5)
        ids.extend(batch["id"])
    return ids, np.concatenate(probs), np.concatenate(masks)


def evaluate_per_image(model, dataset, batch_size: int = 8, device=None, threshold: float = 0.5):
    """Tableau d'une ligne par image : IoU, Dice (pixels) et score DSB (noyaux)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    ids, probs, masks = predict_probs(model, loader, device)
    rows = []
    for i, sid in enumerate(ids):
        pred = probs[i] > threshold
        inter = np.logical_and(pred, masks[i]).sum()
        total = pred.sum() + masks[i].sum()
        rows.append({
            "id": sid,
            "iou": 1.0 if total == 0 else inter / (total - inter),
            "dice": 1.0 if total == 0 else 2 * inter / total,
            "dsb": dsb_score(label_components(pred), dataset.load_instances(sid)),
        })
    return pd.DataFrame(rows)
