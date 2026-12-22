"""
weightmap.py — Border weight map (U-Net paper, Ronneberger 2015, Eq. 2)

Formule du papier :
    w(x) = wc(x) + w0 * exp( -(d1(x) + d2(x))² / (2*σ²) )

Version utilisée ici :
    w(x) = 1 + w0 * exp( -(d1(x) + d2(x))² / (2*σ²) )   si x est dans le fond
    w(x) = 1                                            si x est dans un noyau

Où :
    d1(x)  = distance du pixel x au noyau le plus proche
    d2(x)  = distance du pixel x au deuxième noyau le plus proche
    w0     = amplitude du pic de bordure (papier : 10)
    σ      = largeur du pic (papier : 5 pixels)

Deux différences avec la première version du projet :
  1. wc(x), qui équilibre les classes, est remplacé par 1. La BCE a déjà
     pos_weight=6.2 pour cela ; garder les deux comptait le déséquilibre deux
     fois et donnait des poids jusqu'à 3275 sur les images presque vides.
     Conséquence utile : U-Net et U-Net+WM ne diffèrent plus que par le terme
     de bordure, la comparaison isole bien son effet.
  2. Le terme de bordure ne s'applique qu'au fond. Dans un noyau, d1 = 0 : la
     formule y donnerait aussi un poids fort, ce qui pousserait à prédire
     « noyau » alors que le but est d'apprendre le fond qui sépare.

Intuition :
    Entre deux noyaux proches, d1 et d2 sont faibles → exp grand → poids élevé.
    Fusionner deux noyaux coûte donc cher au réseau.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm


def compute_border_weight_map(
    sample_dir: str | Path,
    img_size: tuple[int, int] = (256, 256),
    w0: float = 10.0,
    sigma: float = 5.0,
) -> np.ndarray:
    """Calcule la weight map de bordure pour un sample.

    Args:
        sample_dir: dossier du sample (contient images/ et masks/)
        img_size:   (H, W) cible — doit correspondre à celui du dataset
        w0:         amplitude du pic de bordure (défaut papier : 10)
        sigma:      largeur du pic en pixels (défaut papier : 5)

    Returns:
        np.ndarray float32 de forme (H, W), valeurs entre 1 et 1 + w0
    """
    h, w = img_size
    masks = []
    for path in sorted((Path(sample_dir) / "masks").glob("*.png")):
        m = np.array(Image.open(path).convert("L").resize((w, h), Image.NEAREST)) > 0
        if m.any():                       # un très petit noyau peut disparaître au resize
            masks.append(m)

    if len(masks) < 2:                    # pas de deuxième noyau : pas de bordure commune
        return np.ones((h, w), dtype=np.float32)

    # d1 <= d2 : les deux plus petites distances, mises à jour noyau par noyau
    d1 = np.full((h, w), np.inf)
    d2 = np.full((h, w), np.inf)
    for m in masks:
        d = distance_transform_edt(~m)    # distance de chaque pixel à ce noyau
        d2 = np.minimum(d2, np.maximum(d1, d))
        d1 = np.minimum(d1, d)

    border = w0 * np.exp(-((d1 + d2) ** 2) / (2.0 * sigma ** 2))
    background = ~np.logical_or.reduce(masks)
    return (1.0 + border * background).astype(np.float32)


def precompute_weight_maps(
    data_dir: str | Path,
    img_size: tuple[int, int] = (256, 256),
    w0: float = 10.0,
    sigma: float = 5.0,
    ids: Optional[list[str]] = None,
) -> dict[str, np.ndarray]:
    """Précalcule les weight maps une seule fois (les distances coûtent cher).

    Args:
        ids: samples à traiter ; None = tous. Seul le train en a besoin.

    Returns:
        dict {sample_id: weight_map (H, W) float32}
    """
    data_dir = Path(data_dir)
    if ids is None:
        ids = sorted(d.name for d in data_dir.iterdir() if d.is_dir())

    def one(sid: str) -> np.ndarray:
        return compute_border_weight_map(data_dir / sid, img_size, w0, sigma)

    with ThreadPoolExecutor() as pool:
        maps = list(tqdm(pool.map(one, ids), total=len(ids), desc="Weight maps"))
    return dict(zip(ids, maps))
