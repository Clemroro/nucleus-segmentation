"""
modality.py — Type d'imagerie de chaque image (fluorescence, histologie, champ clair)

Pourquoi ce fichier : le notebook 01 calculait la luminosité moyenne sur les
4 canaux RGBA. Le canal alpha vaut toujours 255, donc la moyenne ne pouvait pas
descendre sous 255 / 4 = 63.75, et le seuil « < 50 » ne détectait aucune image
de fluorescence. Ici on ne regarde que les canaux RGB.

Deux mesures par image :
    fond   = médiane de la luminosité (le fond est majoritaire dans l'image)
    chroma = moyenne de max(R,G,B) - min(R,G,B)   (0 pour une image grise)

Règle :
    chroma élevée            → histologie   (coloration violette / rose, type H&E)
    image grise, fond sombre → fluorescence (noyaux clairs)
    image grise, fond clair  → champ_clair  (noyaux sombres)

C'est une heuristique : le notebook affiche des exemples de chaque groupe pour
la contrôler à l'œil.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

FLUORESCENCE = "fluorescence"
HISTOLOGY = "histologie"
BRIGHTFIELD = "champ_clair"

CHROMA_THRESHOLD = 8.0
BACKGROUND_THRESHOLD = 127.0


def image_color_stats(img_rgb: np.ndarray) -> tuple[float, float]:
    """Retourne (fond, chroma) pour une image RGB uint8 (H, W, 3)."""
    img = img_rgb[..., :3].astype(np.float32)
    background = float(np.median(img.mean(axis=2)))
    chroma = float((img.max(axis=2) - img.min(axis=2)).mean())
    return background, chroma


def classify_modality(img_rgb: np.ndarray) -> str:
    background, chroma = image_color_stats(img_rgb)
    if chroma > CHROMA_THRESHOLD:
        return HISTOLOGY
    return FLUORESCENCE if background < BACKGROUND_THRESHOLD else BRIGHTFIELD


def modality_table(data_dir: str | Path) -> dict[str, dict]:
    """{id: {"modality", "background", "chroma"}} pour tous les samples."""
    table = {}
    for sample_dir in sorted(d for d in Path(data_dir).iterdir() if d.is_dir()):
        path = next((sample_dir / "images").glob("*.png"))
        with Image.open(path) as im:
            img = np.array(im.convert("RGB"))
        background, chroma = image_color_stats(img)
        table[sample_dir.name] = {
            "modality": classify_modality(img),
            "background": background,
            "chroma": chroma,
        }
    return table
