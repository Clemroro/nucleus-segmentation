"""
conformal.py — Prédiction conforme pour la segmentation, avec l'image comme unité

Deux outils :

1. conformal_quantile : le quantile de la prédiction conforme classique.
   Pour n scores échangeables, le seuil est le k-ième plus petit score avec
       k = ceil((n + 1) * (1 - alpha))
   L'ancien notebook prenait k = ceil((n + 1) * alpha) : 10 % de couverture au
   lieu de 90 %.

2. Conformal risk control (CRC, Angelopoulos et al., arXiv:2208.02814) : on
   contrôle la moyenne d'une perte calculée par image, au lieu d'une couverture.
   Si la perte est comprise entre 0 et B et ne fait que baisser quand on devient
   plus prudent, on prend le réglage le moins prudent qui vérifie
       (n * R_calib + B) / (n + 1) <= alpha
   et alors E[perte sur une nouvelle image] <= alpha.

Pourquoi l'image et non le pixel : la garantie demande des données échangeables.
Les pixels voisins sont très corrélés, alors que les images peuvent être
considérées comme tirées de la même population. n vaut donc le nombre d'images.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Réglages candidats : pas régulier en logit, donc fin près de 0 et de 1, là où
# se trouvent presque toutes les probabilités du réseau.
GRID = 1.0 / (1.0 + np.exp(-np.linspace(-12, 12, 2401)))


def conformal_quantile(scores, alpha: float) -> float:
    """k-ième plus petit score, k = ceil((n+1)(1-alpha)). +inf si n est trop petit."""
    scores = np.sort(np.asarray(scores, dtype=float).ravel())
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))     # -1e-9 : erreurs d'arrondi
    return float("inf") if k > n else float(scores[k - 1])


# ── Pertes par image, pour tous les réglages de GRID ────────────────────────


def _fraction_at_most(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Part des valeurs <= g, pour chaque g de la grille."""
    return np.searchsorted(np.sort(values), grid, side="right") / len(values)


def miscoverage_losses(probs, masks, grid=GRID) -> np.ndarray:
    """Part des pixels dont le vrai label est hors de l'ensemble, (N, len(grid)).

    Score s = |p - y| ; le label y est dans l'ensemble si s <= q.
    Colonne j : q = grid[j]. La perte baisse quand q augmente.
    """
    out = np.empty((len(probs), len(grid)))
    for i, (p, y) in enumerate(zip(probs, masks)):
        out[i] = 1.0 - _fraction_at_most(np.abs(p - y).ravel(), grid)
    return out


def missed_nuclei_losses(probs, masks, grid=GRID) -> np.ndarray:
    """Part des pixels de noyaux absents du masque {p >= 1 - lam}, (N, len(grid)).

    Colonne j : lam = grid[j], donc seuil t = 1 - grid[j]. La perte baisse quand
    lam augmente, car le masque s'agrandit. Une image sans noyau a une perte nulle.
    """
    out = np.zeros((len(probs), len(grid)))
    for i, (p, y) in enumerate(zip(probs, masks)):
        inside = p[np.asarray(y, dtype=bool)]
        if inside.size:                                # manqué <=> 1 - p > lam
            out[i] = 1.0 - _fraction_at_most(1.0 - inside, grid)
    return out


# ── Conformal risk control ──────────────────────────────────────────────────


@dataclass
class Calibration:
    alpha: float
    index: int            # position dans la grille
    value: float          # réglage retenu : q ou lam
    feasible: bool        # False si alpha < B / (n + 1) : trop peu d'images

    @property
    def threshold(self) -> float:
        """Seuil sur la probabilité, pour missed_nuclei_losses : t = 1 - lam."""
        return 1.0 - self.value


def calibrate(losses: np.ndarray, alpha: float, grid=GRID, bound: float = 1.0) -> Calibration:
    """Plus petit réglage de la grille qui vérifie la condition du CRC.

    Args:
        losses: pertes des images de calibration (n, len(grid)), décroissantes
        alpha:  risque moyen visé
        bound:  borne supérieure B de la perte
    """
    n = len(losses)
    bounded_risk = (losses.sum(axis=0) + bound) / (n + 1)
    ok = np.flatnonzero(bounded_risk <= alpha)
    if len(ok) == 0:                                   # réglage le plus prudent
        return Calibration(alpha, len(grid) - 1, 1.0, False)
    return Calibration(alpha, int(ok[0]), float(grid[ok[0]]), True)


def repeated_splits(losses, alpha, n_calib, n_rep=2000, seed=0, grid=GRID) -> np.ndarray:
    """Risque de test pour n_rep découpages calibration / test tirés au hasard.

    La garantie porte sur la moyenne de ces risques. Un seul découpage peut
    tomber au-dessus de alpha sans la contredire.
    """
    rng = np.random.default_rng(seed)
    risks = np.empty(n_rep)
    for r in range(n_rep):
        perm = rng.permutation(len(losses))
        cal = calibrate(losses[perm[:n_calib]], alpha, grid)
        test = losses[perm[n_calib:]]
        risks[r] = test[:, cal.index].mean() if cal.feasible else 0.0
    return risks


def set_sizes(probs, q: float) -> dict[str, float]:
    """Part des pixels dont l'ensemble est vide, {0} ou {1}, ou {0, 1}."""
    p = np.asarray(probs)
    size = (p <= q).astype(np.int8) + (1 - p <= q).astype(np.int8)
    return {"vide": float((size == 0).mean()),
            "un label": float((size == 1).mean()),
            "{0, 1}": float((size == 2).mean())}
