"""
metrics.py — Métriques pour la segmentation binaire (DSB 2018)

Deux niveaux d'API :

  • Fonctions PyTorch (batches tensors) — utilisées dans la boucle d'entraînement :
        iou_score(pred, target)    → tensor scalaire, moyenne sur le batch
        dice_score(pred, target)   → tensor scalaire, moyenne sur le batch

  • Fonction numpy (Kaggle officiel) — utilisée à l'évaluation finale :
        mean_iou_at_thresholds(pred_mask, true_mask)
"""
from __future__ import annotations

import numpy as np
import torch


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


# ── Métrique Kaggle officielle (numpy, évaluation finale) ───────────────────

def _iou_numpy(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """IoU entre deux masques binaires numpy 2D."""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    union        = np.logical_or(pred_mask, true_mask).sum()
    return float(intersection / union) if union > 0 else 1.0


def mean_iou_at_thresholds(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    thresholds: list[float] | None = None,
) -> float:
    """Métrique officielle Kaggle DSB 2018.

    Moyenne des précisions sur les seuils IoU de 0.50 à 0.95 (pas de 0.05).

    Args:
        pred_mask:  masque binaire prédit (bool ou 0/1), shape (H, W)
        true_mask:  masque de vérité terrain, shape (H, W)
        thresholds: liste de seuils IoU (défaut : [0.50, 0.55, …, 0.95])

    Returns:
        score float entre 0 et 1
    """
    if thresholds is None:
        thresholds = np.arange(0.5, 1.0, 0.05).tolist()

    iou = _iou_numpy(pred_mask, true_mask)
    return float(np.mean([1.0 if iou >= t else 0.0 for t in thresholds]))
