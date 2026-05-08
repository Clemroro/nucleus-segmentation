"""
rle.py — Encode / Decode Run-Length Encoding (format Kaggle DSB 2018)
"""
import numpy as np


def rle_decode(mask_rle: str, shape: tuple[int, int]) -> np.ndarray:
    """
    Décode une chaîne RLE en masque binaire numpy.

    Args:
        mask_rle: chaîne RLE "start1 length1 start2 length2 ..."
        shape: (height, width) du masque cible

    Returns:
        np.ndarray booléen de forme (height, width)
    """
    if mask_rle == "" or mask_rle != mask_rle:  # vide ou NaN
        return np.zeros(shape, dtype=bool)

    s = mask_rle.split()
    starts, lengths = (np.asarray(x, dtype=int) for x in (s[0::2], s[1::2]))
    starts -= 1  # Kaggle utilise un index 1-based

    mask = np.zeros(shape[0] * shape[1], dtype=bool)
    for start, length in zip(starts, lengths):
        mask[start : start + length] = True

    return mask.reshape(shape, order="F")  # colonne-major (Kaggle)


def rle_encode(mask: np.ndarray) -> str:
    """
    Encode un masque binaire numpy en chaîne RLE (format Kaggle).

    Args:
        mask: np.ndarray booléen 2D (height, width)

    Returns:
        str RLE "start1 length1 start2 length2 ..."
    """
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)
