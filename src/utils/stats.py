"""
stats.py — Intervalles de confiance par bootstrap sur les images

L'unité rééchantillonnée est l'image, pas le pixel : les pixels d'une même
image sont corrélés.

bootstrap_mean_ci et paired_diff_ci mesurent la variabilité due au choix des
images de test, pas celle due à l'entraînement. paired_diff_ci_seeds mesure les
deux : il rééchantillonne aussi les graines.
"""
from __future__ import annotations

import numpy as np


def bootstrap_mean_ci(values, level: float = 0.95, n_boot: int = 10_000, seed: int = 0):
    """Retourne (moyenne, borne basse, borne haute) — méthode des percentiles."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(values.mean()), float(lo), float(hi)


def paired_diff_ci(a, b, **kwargs):
    """IC de la moyenne de (a - b), les deux modèles étant évalués sur les mêmes images."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a et b doivent porter sur les mêmes images, dans le même ordre")
    return bootstrap_mean_ci(a - b, **kwargs)


def paired_diff_ci_seeds(diff, level: float = 0.95, n_boot: int = 10_000, seed: int = 0):
    """IC d'une différence moyenne, en rééchantillonnant les images ET les graines.

    Args:
        diff: tableau (n_images, n_graines) des différences entre deux modèles

    Avec 3 graines, l'intervalle reste approximatif, mais il évite de prendre
    l'effet d'une seule graine pour un effet du modèle.
    """
    diff = np.asarray(diff, dtype=float)
    n, s = diff.shape
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, n, n)][:, rng.integers(0, s, s)].mean()
                      for _ in range(n_boot)])
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(diff.mean()), float(lo), float(hi)
