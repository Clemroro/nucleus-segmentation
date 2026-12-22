import numpy as np
import pytest

from src.predict.conformal import (GRID, calibrate, conformal_quantile, miscoverage_losses,
                                   missed_nuclei_losses, repeated_splits, set_sizes)


def fake_predictions(n=200, size=24, seed=0):
    """Pixels très corrélés : chaque image a sa propre difficulté."""
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, size, size), bool)
    masks[:, 6:18, 6:18] = True
    difficulty = rng.gamma(2, 1.0, (n, 1, 1))
    logits = np.where(masks, 4, -4) + difficulty * rng.normal(0, 1.5, (n, 1, 1)) \
        + rng.normal(0, 1, masks.shape)
    return 1 / (1 + np.exp(-logits)), masks


def test_quantile_by_hand():
    s = np.arange(1, 10) / 10                      # n = 9 ; k = ceil(10 * 0.9) = 9
    assert conformal_quantile(s, 0.10) == 0.9
    assert conformal_quantile(s, 0.50) == 0.5
    assert conformal_quantile(s, 0.05) == float("inf")      # k = 10 > n


def test_quantile_coverage_and_old_bug():
    rng = np.random.default_rng(1)
    n, alpha = 50, 0.1
    good, old = [], []
    for _ in range(4000):
        s = rng.random(n + 1)
        good.append(s[-1] <= conformal_quantile(s[:-1], alpha))
        old.append(s[-1] <= np.sort(s[:-1])[int(np.ceil((n + 1) * alpha)) - 1])
    assert 0.88 < np.mean(good) < 0.94             # entre 1-alpha et 1-alpha+1/(n+1)
    assert np.mean(old) < 0.15                     # quantile inversé


def test_losses_match_direct_computation():
    p, y = fake_predictions(5)
    mis, fnr = miscoverage_losses(p, y), missed_nuclei_losses(p, y)
    for j in (100, 1200, 1900):
        for i in range(5):
            assert mis[i, j] == pytest.approx((np.abs(p[i] - y[i]) > GRID[j]).mean())
            assert fnr[i, j] == pytest.approx((1 - p[i][y[i]] > GRID[j]).mean())
    assert (np.diff(mis) <= 0).all() and (np.diff(fnr) <= 0).all()


def test_image_without_nucleus_has_no_loss():
    assert (missed_nuclei_losses(np.full((1, 4, 4), 0.3), np.zeros((1, 4, 4), bool)) == 0).all()


@pytest.mark.parametrize("loss", [miscoverage_losses, missed_nuclei_losses])
@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_risk_is_controlled_on_average(loss, alpha):
    losses = loss(*fake_predictions(2000))
    rng = np.random.default_rng(0)
    risks = []
    for _ in range(400):                           # 60 images de calibration, 60 de test
        ids = rng.choice(len(losses), 120, replace=False)
        risks.append(repeated_splits(losses[ids], alpha, 60, n_rep=1, seed=0)[0])
    assert np.mean(risks) <= alpha + 0.005
    assert np.mean(risks) > alpha - 0.03           # pas inutilement prudent


def test_calibration_is_the_least_cautious_choice():
    losses = missed_nuclei_losses(*fake_predictions(80))
    c = calibrate(losses, 0.1)
    bound = lambda j: (losses[:, j].sum() + 1) / 81
    assert c.feasible and bound(c.index) <= 0.1 < bound(c.index - 1)
    assert c.threshold == pytest.approx(1 - c.value)


def test_too_few_images():
    c = calibrate(missed_nuclei_losses(*fake_predictions(9)), 0.05)     # 1/10 > 0.05
    assert not c.feasible and c.threshold == 0.0


def test_set_sizes():
    p = np.array([0.05, 0.4, 0.95])
    assert set_sizes(p, 0.1) == pytest.approx({"vide": 1/3, "un label": 2/3, "{0, 1}": 0})
    assert set_sizes(p, 0.7)["{0, 1}"] == pytest.approx(1/3)
