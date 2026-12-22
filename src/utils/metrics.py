"""
metrics.py — Métriques pour la segmentation binaire (DSB 2018)

Deux niveaux d'API :

  • Fonctions PyTorch (batches tensors) — utilisées dans la boucle d'entraînement :
        iou_score(pred, target)    → tensor scalaire, moyenne sur le batch
        dice_score(pred, target)   → tensor scalaire, moyenne sur le batch

  • Fonctions numpy — utilisées à l'évaluation finale :
        label_components(mask)              → un numéro par noyau prédit
        dsb_score(pred_labels, true_labels) → métrique du DSB 2018, noyau par noyau
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage


# ── Métriques PyTorch (boucle d'entraînement) ───────────────────────────────

def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """IoU (Jaccard) moyen sur un batch de prédictions binaires.

    Args:
        pred:   tensor float binaire (0/1), shape (B, 1, H, W)
        target: tensor float binaire (0/1), shape (B, 1, H, W)
        smooth: terme de stabilité numérique

    Returns:
        tensor scalaire float — IoU moyen sur le batch
    """
    pred   = pred.view(pred.shape[0], -1).float()    # (B, H*W)
    target = target.view(target.shape[0], -1).float()

    intersection = (pred * target).sum(dim=1)                    # (B,)
    union        = pred.sum(dim=1) + target.sum(dim=1) - intersection  # (B,)

    iou = (intersection + smooth) / (union + smooth)             # (B,)
    return iou.mean()


def dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """Dice score moyen sur un batch de prédictions binaires.

    Args:
        pred:   tensor float binaire (0/1), shape (B, 1, H, W)
        target: tensor float binaire (0/1), shape (B, 1, H, W)
        smooth: terme de stabilité numérique

    Returns:
        tensor scalaire float — Dice moyen sur le batch
    """
    pred   = pred.view(pred.shape[0], -1).float()    # (B, H*W)
    target = target.view(target.shape[0], -1).float()

    intersection = (pred * target).sum(dim=1)        # (B,)
    dice = (2.0 * intersection + smooth) / (
        pred.sum(dim=1) + target.sum(dim=1) + smooth
    )                                                # (B,)
    return dice.mean()


# ── Métrique du DSB 2018 (numpy, évaluation finale) ─────────────────────────

DSB_THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def label_components(mask: np.ndarray) -> np.ndarray:
    """Numérote les composantes connexes : 0 = fond, 1..K = noyaux prédits.

    Deux noyaux qui se touchent dans le masque prédit forment une seule
    composante : le score DSB pénalise donc les fusions, pas l'IoU pixel.
    """
    labels, _ = ndimage.label(mask)
    return labels


def instance_iou_matrix(pred_labels: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
    """IoU entre chaque noyau prédit (lignes) et chaque vrai noyau (colonnes)."""
    # Renumérotation 0..K sans trou (le fond reste 0)
    pred = np.searchsorted(np.unique(np.append(pred_labels, 0)), pred_labels)
    true = np.searchsorted(np.unique(np.append(true_labels, 0)), true_labels)
    n_pred, n_true = pred.max() + 1, true.max() + 1

    inter = np.bincount((pred * n_true + true).ravel(), minlength=n_pred * n_true)
    inter = inter.reshape(n_pred, n_true)
    union = inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter
    return inter[1:, 1:] / np.maximum(union[1:, 1:], 1)      # sans le fond


def dsb_score(pred_labels: np.ndarray, true_labels: np.ndarray) -> float:
    """Métrique du Data Science Bowl 2018 pour une image.

    Pour chaque seuil t de 0.50 à 0.95 :
        TP = paires (prédit, vrai) d'IoU > t
        FP = noyaux prédits sans correspondance
        FN = vrais noyaux manqués
        score(t) = TP / (TP + FP + FN)
    On retourne la moyenne sur les 10 seuils.

    Comme t >= 0.5, un noyau ne peut pas avoir deux correspondances.
    """
    iou = instance_iou_matrix(pred_labels, true_labels)
    n_pred, n_true = iou.shape
    if n_pred == 0 and n_true == 0:
        return 1.0
    scores = []
    for t in DSB_THRESHOLDS:
        tp = int((iou > t).sum())
        scores.append(tp / (n_pred + n_true - tp))          # TP+FP+FN = P+V-TP
    return float(np.mean(scores))
