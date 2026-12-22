"""
augmentations.py — Pipelines d'augmentation pour DSB 2018

Trois principes appliqués :
  1. Normalisation z-score *par image* (PerChannelNormalize) :
       - Calcule μ et σ par canal sur chaque image individuelle.
       - Unifie les distributions entre les modalités brightfield et
         fluorescence sans supposer de statistiques globales fixes.
       - Retourne un tableau float32 (valeurs centrées, σ ≈ 1).

  2. Augmentations géométriques (train uniquement) :
       - HorizontalFlip, VerticalFlip : invariances naturelles pour les
         images de microscopie (pas d'orientation privilégiée).
       - RandomRotate90 : équivariance à la rotation de 90°.
       - ElasticTransform : déformation élastique, très efficace pour la
         segmentation de cellules (U-Net original, Ronneberger 2015).

  3. Symétrie train / val :
       - Le val transform applique *uniquement* la normalisation z-score,
         pas les augmentations géométriques.
       - Les deux pipelines retournent des numpy float32 (même dtype) pour
         que dataset.py les traite de façon identique.

Usage :
    from src.data.augmentations import get_train_transform, get_val_transform

    train_tf = get_train_transform()
    val_tf   = get_val_transform()
    loader   = build_dataloaders(..., train_transform=train_tf,
                                       val_transform=val_tf)
"""
from __future__ import annotations

import cv2
import numpy as np
import albumentations as A
from albumentations.core.transforms_interface import ImageOnlyTransform


# ── Normalisation per-image z-score ─────────────────────────────────────────


class PerChannelNormalize(ImageOnlyTransform):
    """Normalisation z-score indépendante par canal et par image.

    Pour chaque canal c :
        out_c = (img_c / 255 - μ_c) / max(σ_c, eps)

    Le résultat est un tableau float32 (non borné, centré à 0, σ ≈ 1).
    Ce transform est conçu pour être le *dernier* de la chaîne afin que
    tous les transforms géométriques précédents travaillent sur uint8.

    Args:
        eps: seuil minimum pour σ (évite la division par zéro sur les
             images uniformes ou presque uniformes)
    """

    def __init__(self, eps: float = 1e-6, p: float = 1.0):
        super().__init__(p=p)
        self.eps = eps

    def apply(self, img: np.ndarray, **params) -> np.ndarray:  # type: ignore[override]
        img_f = img.astype(np.float32) / 255.0                     # [0, 1]
        mean = img_f.mean(axis=(0, 1), keepdims=True)               # (1, 1, C)
        std  = img_f.std(axis=(0, 1), keepdims=True).clip(self.eps) # (1, 1, C)
        return (img_f - mean) / std                                  # float32

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("eps",)


# ── Pipelines publics ────────────────────────────────────────────────────────


def get_train_transform(
    img_size: tuple[int, int] = (256, 256),
    seed: int | None = None,
) -> A.Compose:
    """Pipeline d'augmentation pour le split *train*.

    Ordre des transforms :
      1. Géométrie aléatoire (HFlip, VFlip, Rotate90, Elastic)
      2. Normalisation z-score per-canal (toujours appliquée en dernier)

    ``img_size`` est conservé pour compatibilité avec la signature de
    ``build_dataloaders`` mais le redimensionnement est déjà fait dans
    ``NucleusDataset._load_image`` / ``_load_mask``.

    ``weight_map`` est déclarée comme une cible de type masque : elle subit
    exactement la même géométrie que l'image. Sans cela, elle garde son
    orientation d'origine et les poids tombent au mauvais endroit.

    ``seed`` rend la suite d'augmentations reproductible.
    """
    return A.Compose(
        [
            # ── Géométrie ────────────────────────────────────────────────────
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # Déformation élastique — efficace pour cellules rondes/irrégulières
            # alpha : amplitude de déplacement (px) ; sigma : lissage gaussien
            # Valeurs inspirées du papier U-Net (Ronneberger 2015)
            A.ElasticTransform(
                alpha=60,
                sigma=6,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.3,
            ),
            # ── Normalisation (toujours appliquée, après géométrie) ───────────
            PerChannelNormalize(p=1.0),
        ],
        additional_targets={"weight_map": "mask"},
        seed=seed,
    )


def get_val_transform(img_size: tuple[int, int] = (256, 256)) -> A.Compose:
    """Pipeline pour le split *val* : normalisation z-score uniquement.

    Aucune augmentation géométrique — on évalue sur les images brutes
    normalisées pour avoir des métriques stables et reproductibles.
    """
    return A.Compose(
        [
            PerChannelNormalize(p=1.0),
        ]
    )
