"""
submission.py — Fichier de soumission du Data Science Bowl 2018

Le format attendu est une ligne par NOYAU, en run-length encoding, à la taille
d'origine de l'image. L'ancien notebook écrivait une ligne par image, avec un
masque resté en 256 x 256 : ses fichiers étaient invalides.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.data.rle import rle_decode, rle_encode
from src.utils.metrics import label_components


def nuclei_labels(prob: np.ndarray, shape: tuple[int, int], threshold: float = 0.5) -> np.ndarray:
    """Un numéro par noyau, à la taille d'origine (H, W).

    On agrandit la carte de probabilités puis on seuille. L'inverse (agrandir le
    masque binaire) donnerait des contours en escalier.
    """
    h, w = shape
    big = Image.fromarray(prob.astype(np.float32)).resize((w, h), Image.BILINEAR)
    return label_components(np.asarray(big) > threshold)


def submission_rows(image_id: str, labels: np.ndarray) -> list[dict]:
    """Une ligne par noyau ; une ligne vide si l'image n'a aucun noyau prédit."""
    rows = [{"ImageId": image_id, "EncodedPixels": rle_encode(labels == k)}
            for k in range(1, labels.max() + 1)]
    return rows or [{"ImageId": image_id, "EncodedPixels": ""}]


def labels_from_rles(rles, shape: tuple[int, int]) -> np.ndarray:
    """Reconstruit la carte des noyaux annotés à partir des lignes de la solution."""
    labels = np.zeros(shape, dtype=np.int32)
    for k, rle in enumerate(rles, start=1):
        labels[rle_decode(rle, shape)] = k
    return labels
