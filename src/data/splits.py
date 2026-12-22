"""
splits.py — Découpage en 4 lots d'images disjoints

    train : apprentissage des poids
    val   : choix de la meilleure epoch et du learning rate
    calib : calibration de la prédiction conforme (notebook 04)
    test  : score final, regardé une seule fois

Le découpage se fait par image (jamais par pixel) et il est stratifié par
modalité : chaque lot contient la même proportion de fluorescence, d'histologie
et de champ clair.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLIT_NAMES = ("train", "val", "calib", "test")
FRACTIONS = (0.70, 0.10, 0.10, 0.10)


def make_splits(
    modalities: dict[str, str],
    fractions: tuple[float, ...] = FRACTIONS,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Découpe les ids en 4 lots, modalité par modalité.

    Args:
        modalities: {id: modalité}
        fractions:  parts de train, val, calib, test (somme = 1)
        seed:       graine du mélange
    """
    if len(fractions) != len(SPLIT_NAMES) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions doit contenir 4 valeurs de somme 1")

    rng = np.random.default_rng(seed)
    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}

    for modality in sorted(set(modalities.values())):
        ids = sorted(i for i, m in modalities.items() if m == modality)
        ids = [ids[j] for j in rng.permutation(len(ids))]
        # Bornes cumulées : [0.70, 0.80, 0.90] * n, arrondies
        cuts = np.round(np.cumsum(fractions)[:-1] * len(ids)).astype(int)
        for name, part in zip(SPLIT_NAMES, np.split(np.array(ids, dtype=object), cuts)):
            splits[name].extend(part.tolist())

    return {name: sorted(ids) for name, ids in splits.items()}


def save_splits(splits: dict[str, list[str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=1), encoding="utf-8")


def load_splits(path: str | Path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
