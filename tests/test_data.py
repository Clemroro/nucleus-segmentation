import numpy as np
import pytest

from src.data.augmentations import get_train_transform
from src.data.dataset import NucleusDataset
from src.data.modality import modality_table
from src.data.splits import make_splits
from src.data.weightmap import compute_border_weight_map


def test_modality_ignores_alpha(fake_dsb):
    root, truth = fake_dsb
    assert {k: v["modality"] for k, v in modality_table(root).items()} == truth


def test_splits_are_disjoint_complete_and_stratified():
    modalities = {f"a{i}": "fluorescence" for i in range(500)}
    modalities |= {f"b{i}": "histologie" for i in range(100)}
    s = make_splits(modalities)
    every = [i for ids in s.values() for i in ids]
    assert len(every) == len(set(every)) == 600
    assert [len(s[k]) for k in ("train", "val", "calib", "test")] == [420, 60, 60, 60]
    assert sum(i.startswith("b") for i in s["test"]) == 10
    assert s == make_splits(modalities)                       # reproductible


def test_weight_map_follows_the_image():
    """La carte transformée doit rester alignée avec le masque transformé."""
    rng = np.random.default_rng(0)
    mask = (rng.random((64, 64)) > 0.5).astype(np.uint8) * 255
    image = np.dstack([mask] * 3)
    tf = get_train_transform(seed=0)
    moved = 0
    for _ in range(30):
        out = tf(image=image, mask=mask, weight_map=mask.astype(np.float32))
        assert np.array_equal(out["weight_map"], out["mask"].astype(np.float32))
        moved += not np.array_equal(out["mask"], mask)
    assert moved > 15


def test_weight_map_values(fake_dsb):
    root, _ = fake_dsb
    ds = NucleusDataset(root, img_size=(64, 64))
    for sid in ds.ids[:5]:
        w = compute_border_weight_map(root / sid, (64, 64))
        assert w.min() >= 1 and w.max() <= 11
        assert np.all(w[ds.load_instances(sid) > 0] == 1)     # 1 dans les noyaux


def test_weight_map_matches_direct_formula(fake_dsb):
    from scipy.ndimage import distance_transform_edt

    root, _ = fake_dsb
    labels = NucleusDataset(root, img_size=(64, 64)).load_instances("img000")
    d = np.sort([distance_transform_edt(labels != k) for k in range(1, labels.max() + 1)], axis=0)
    expected = 1 + 10 * np.exp(-((d[0] + d[1]) ** 2) / 50) * (labels == 0)
    got = compute_border_weight_map(root / "img000", (64, 64))
    np.testing.assert_allclose(got, expected, rtol=1e-5)


def test_cache_gives_same_samples(fake_dsb):
    root, _ = fake_dsb
    a = NucleusDataset(root, img_size=(64, 64))
    b = NucleusDataset(root, img_size=(64, 64), cache=True)
    for i in (0, 7):
        assert (a[i]["image"] == b[i]["image"]).all() and (a[i]["mask"] == b[i]["mask"]).all()
