"""
metrics.py — Métriques Kaggle DSB 2018 : mean IoU sur seuils multiples
"""
import numpy as np


def iou_score(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Calcule l'IoU entre deux masques binaires."""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    return intersection / union if union > 0 else 1.0


def mean_iou_at_thresholds(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    thresholds: list[float] = None,
) -> float:
    """
    Métrique officielle Kaggle DSB 2018 :
    moyenne des précisions sur les seuils IoU de 0.5 à 0.95 (pas de 0.05).

    Args:
        pred_mask: masque binaire prédit (bool ou 0/1), shape (H, W)
        true_mask: masque de vérité terrain, shape (H, W)
        thresholds: liste de seuils IoU (défaut : 0.50, 0.55, ..., 0.95)

    Returns:
        score float entre 0 et 1
    """
    if thresholds is None:
        thresholds = np.arange(0.5, 1.0, 0.05)

    iou = iou_score(pred_mask, true_mask)
    return float(np.mean([1.0 if iou >= t else 0.0 for t in thresholds]))
