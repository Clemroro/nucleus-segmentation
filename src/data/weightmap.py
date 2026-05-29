"""
weightmap.py — Border weight map (U-Net paper, Ronneberger 2015, Eq. 2)

Formule :
    w(x) = wc(x) + w0 * exp( -(d1(x) + d2(x))² / (2*σ²) )

Où :
    wc(x)  = pondération d'équilibre de classes (inverse des fréquences)
    d1(x)  = distance du pixel x à la bordure du noyau le plus proche
    d2(x)  = distance du pixel x à la bordure du deuxième noyau le plus proche
    w0     = amplitude du pic de bordure (papier : 10)
    σ      = largeur du pic (papier : 5 pixels)

Intuition :
    Les pixels situés dans le mince espace entre deux noyaux qui se touchent
    ont d1 et d2 tous les deux faibles → d1+d2 faible → exp grand → poids élevé.
    Le réseau reçoit un signal d'entraînement amplifié sur ces zones critiques,
    ce qui l'oblige à apprendre la ligne de séparation entre les noyaux adjacents.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from tqdm.notebook import tqdm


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
        sigma:      demi-largeur du pic en pixels (défaut papier : 5)

    Returns:
        np.ndarray float32 de forme (H, W), valeurs ≥ 1
    """
    h, w = img_size
    sample_dir = Path(sample_dir)
    mask_paths = sorted((sample_dir / "masks").glob("*.png"))

    if not mask_paths:
        return np.ones((h, w), dtype=np.float32)

    # ── Chargement des masques d'instances ──────────────────────────────────
    masks: list[np.ndarray] = []
    for mp in mask_paths:
        m = Image.open(mp).convert("L").resize((w, h), Image.NEAREST)
        masks.append(np.array(m) > 0)            # bool (H, W)

    n = len(masks)

    # ── wc : pondération d'équilibre de classes ───────────────────────────
    merged  = np.logical_or.reduce(masks).astype(np.float32)
    n_pos   = float(merged.sum())
    n_total = float(h * w)
    n_neg   = n_total - n_pos

    if n_pos == 0:
        wc = np.ones((h, w), dtype=np.float32)
    else:
        # Poids inversement proportionnel à la fréquence de classe
        freq_pos = n_pos / n_total
        freq_neg = n_neg / n_total
        wc = np.where(merged > 0,
                      freq_neg / (freq_pos + 1e-6),
                      freq_pos / (freq_neg + 1e-6)).astype(np.float32)
        wc /= wc.mean() + 1e-6       # normalisation : mean(wc) = 1

    if n < 2:
        # Pas assez d'instances pour calculer d2 → renvoyer wc seul
        return wc

    # ── Distances à la bordure de chaque instance ─────────────────────────
    # distance_transform_edt(~mask_i) : distance de chaque pixel au pixel
    # le plus proche appartenant à l'instance i.
    # Pour un pixel de fond : approxime la distance à la bordure de l'instance.
    dists = np.stack(
        [distance_transform_edt(~m) for m in masks], axis=0
    )  # (N, H, W)

    dists.sort(axis=0)          # tri croissant par pixel
    d1 = dists[0]               # distance au noyau le plus proche
    d2 = dists[1]               # distance au deuxième noyau le plus proche

    # ── Terme de bordure (Eq. 2 du papier) ───────────────────────────────
    border_w = w0 * np.exp(-((d1 + d2) ** 2) / (2.0 * sigma ** 2))

    weight_map = wc + border_w
    return weight_map.astype(np.float32)


def precompute_weight_maps(
    data_dir: str | Path,
    img_size: tuple[int, int] = (256, 256),
    w0: float = 10.0,
    sigma: float = 5.0,
) -> dict[str, np.ndarray]:
    """Précalcule les weight maps pour tous les samples du dataset.

    Le calcul (distance transforms) est coûteux mais effectué une seule fois ;
    le dict résultant est réutilisé à chaque epoch.

    Returns:
        dict {sample_id: weight_map (H, W) float32}
    """
    data_dir = Path(data_dir)
    sample_ids = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])

    weight_maps: dict[str, np.ndarray] = {}
    for sid in tqdm(sample_ids, desc="Weight maps"):
        weight_maps[sid] = compute_border_weight_map(
            data_dir / sid, img_size, w0, sigma
        )
    return weight_maps
