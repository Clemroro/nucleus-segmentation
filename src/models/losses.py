"""
losses.py — Fonctions de perte pour la segmentation binaire
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combinaison BCE (pondérée) + Dice Loss.

    Le paramètre ``pos_weight`` compense le déséquilibre fond/noyaux.
    Pour DSB 2018, le ratio fond/noyaux est ≈ 6.2 → ``pos_weight=6.2``
    amplifie le gradient sur les pixels positifs (noyaux) dans la BCE.
    La Dice Loss est naturellement robuste au déséquilibre de classes et
    n'a pas besoin de pondération supplémentaire.

    Args:
        bce_weight:  poids de la BCE dans la combinaison (1 - bce_weight pour Dice)
        smooth:      terme de lissage de la Dice Loss (évite la division par zéro)
        pos_weight:  rapport fond/noyaux transmis à ``F.binary_cross_entropy_with_logits``
                     (None = pas de pondération, 6.2 recommandé pour DSB 2018)
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        smooth: float = 1.0,
        pos_weight: Optional[float] = None,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice = DiceLoss(smooth)
        # Stocké comme float scalaire ; le tensor est créé à la volée dans forward
        # pour être automatiquement sur le bon device (CPU / CUDA / MPS).
        self._pos_weight_val = pos_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits:     (B, 1, H, W) — logits bruts du modèle
            targets:    (B, 1, H, W) — masques binaires ground-truth
            weight_map: (B, 1, H, W) — pondération par pixel (border weight map).
                        Appliquée uniquement à la BCE, pas à la Dice Loss.
                        None = pas de pondération spatiale.
        """
        pw = None
        if self._pos_weight_val is not None:
            pw = torch.tensor(
                [self._pos_weight_val], device=logits.device, dtype=logits.dtype
            )
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, weight=weight_map, pos_weight=pw
        )
        dice = self.dice(logits, targets)
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice
