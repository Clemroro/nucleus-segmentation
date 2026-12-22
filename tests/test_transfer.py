import copy

import numpy as np
import pytest
import torch

import src.training.transfer as T
from src.data.augmentations import get_val_transform
from src.data.dataset import NucleusDataset
from src.data.splits import make_splits
from src.models.unet import UNet


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(T, "UNet", lambda in_channels, out_channels:
                        UNet(in_channels, out_channels, features=[8, 16]))
    torch.manual_seed(0)
    return T.UNet(3, 1).state_dict()


def test_target_images_never_in_source():
    modality = {f"f{i}": "fluorescence" for i in range(100)}
    modality |= {f"h{i}": "histologie" for i in range(60)} | {f"c{i}": "champ_clair" for i in range(9)}
    source, target = T.make_transfer_splits(modality, make_splits(modality), n_test=40)
    src = {i for ids in source.values() for i in ids}
    assert len(src) == 100 and all(i.startswith("f") for i in src)
    assert len(target["test"]) == 40 and len(target["pool"]) == 20
    assert not set(target["test"]) & set(target["pool"])
    assert all(i.startswith("h") for i in target["test"] + target["pool"])


def test_draws_are_nested_and_different():
    a = [T.draw_indices(60, k, 0) for k in (5, 10, 40)]
    assert a[1][:5] == a[0] and a[2][:10] == a[1]
    assert len(set(a[2])) == 40
    assert T.draw_indices(60, 5, 1) != a[0]
    with pytest.raises(ValueError):
        T.draw_indices(10, 11, 0)


def test_invert():
    img = np.dstack([np.full((2, 2), v, np.uint8) for v in (0, 100, 200)])
    assert T.invert(img)[0, 0].tolist() == [255, 155, 55]
    assert T.invert_gray(img)[0, 0].tolist() == [155, 155, 155]


@pytest.mark.parametrize("method", list(T.METHODS))
def test_what_each_method_trains(fake_dsb, small, method):
    root, _ = fake_dsb
    pool = NucleusDataset(root, transform=get_val_transform(), img_size=(64, 64), cache=True)
    model = T.init_model(method, small, seed=1)
    before = copy.deepcopy(model.state_dict())
    from_source = all(torch.equal(before[k], small[k]) for k in small)
    assert from_source == (method != "scratch")

    T.train_few_shot(model, method, pool, [0, 1, 2], 0, steps=4, batch_size=2,
                     lr=1e-2, device=torch.device("cpu"))
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    frozen_changed = {k for k in changed if k.startswith(("encoder", "bottleneck"))}
    assert any(k.startswith("decoder") for k in changed)
    assert bool(frozen_changed) == (method != "frozen")       # poids ET batch norm
    assert pool.transform.__class__ and "HorizontalFlip" not in str(pool.transform)


def test_only_drawn_images_are_used(fake_dsb, small):
    root, _ = fake_dsb
    pool = NucleusDataset(root, transform=get_val_transform(), img_size=(64, 64), cache=True)
    seen = set()

    class Spy(list):
        def __getitem__(self, i):
            seen.add(i)
            return super().__getitem__(i)

    pool._cache = Spy(pool._cache)
    T.train_few_shot(T.init_model("full", small, 0), "full", pool, [3, 7, 11], 0, steps=10,
                     batch_size=2, device=torch.device("cpu"))
    assert seen == {3, 7, 11}
