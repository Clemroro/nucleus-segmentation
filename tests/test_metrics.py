import numpy as np
import pytest

from src.utils.metrics import dsb_score, label_components
from src.utils.stats import bootstrap_mean_ci, paired_diff_ci, paired_diff_ci_seeds


def two_nuclei():
    t = np.zeros((20, 20), int)
    t[2:8, 2:8], t[2:8, 9:15] = 1, 2
    return t


def test_perfect_and_empty():
    t = two_nuclei()
    assert dsb_score(t, t) == 1.0
    assert dsb_score(np.zeros_like(t), np.zeros_like(t)) == 1.0
    assert dsb_score(np.zeros_like(t), t) == 0.0


def test_one_missed_nucleus():
    t = two_nuclei()
    assert dsb_score(np.where(t == 1, 1, 0), t) == pytest.approx(0.5)    # TP=1, FN=1


def test_merged_nuclei_are_penalised():
    """IoU pixel presque parfait, mais les deux noyaux sont fusionnés."""
    t = two_nuclei()
    pred = t > 0
    pred[2:8, 8] = True
    inter, union = (pred & (t > 0)).sum(), (pred | (t > 0)).sum()
    assert inter / union > 0.9
    assert dsb_score(label_components(pred), t) == 0.0


def test_partial_overlap_by_hand():
    t = np.zeros((10, 10), int); t[0, :10] = 1
    p = np.zeros((10, 10), int); p[0, :7] = 1            # IoU = 0.7
    # t = .50 .55 .60 .65 → vrai ; .70 et plus → faux (0.7 > 0.7 est faux)
    assert dsb_score(p, t) == pytest.approx(0.4)


def test_bootstrap():
    x = np.random.default_rng(0).normal(0.8, 0.1, 400)
    m, lo, hi = bootstrap_mean_ci(x)
    assert lo < m < hi
    assert (hi - lo) == pytest.approx(2 * 1.96 * x.std() / 20, rel=0.1)
    assert paired_diff_ci(x + 0.05, x) == pytest.approx((0.05, 0.05, 0.05))


def test_seed_variability_widens_the_interval():
    """Un effet qui change de signe selon la graine ne doit pas sembler certain."""
    noise = np.random.default_rng(0).normal(0, 0.01, (60, 1))
    diff = noise + np.array([[0.03, -0.02, 0.03]])
    _, lo_img, _ = paired_diff_ci(diff.mean(1), np.zeros(60))
    _, lo, hi = paired_diff_ci_seeds(diff, n_boot=2000)
    assert lo_img > 0            # images seules : effet « certain »
    assert lo < 0 < hi           # images + graines : on ne peut pas conclure
