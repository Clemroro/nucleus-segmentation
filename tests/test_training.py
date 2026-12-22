import math

import pytest
import torch

import src.training.conditions as C
from src.data.splits import make_splits
from src.data.weightmap import precompute_weight_maps
from src.training.engine import evaluate_per_image


@pytest.fixture
def small(monkeypatch):
    """Mêmes architectures, moins de canaux, pour tourner sur CPU."""
    for name, cond in C.CONDITIONS.items():
        cls = cond["model"]
        monkeypatch.setitem(C.CONDITIONS, name, {
            **cond, "model": lambda in_channels, out_channels, cls=cls:
                cls(in_channels, out_channels, features=[8, 16])})


def test_train_reload_and_evaluate(fake_dsb, tmp_path, small, capsys):
    root, truth = fake_dsb
    splits = make_splits(truth)
    data = C.build_datasets(root, splits, (64, 64))
    maps = precompute_weight_maps(root, (64, 64), ids=splits["train"])

    kw = dict(epochs=6, batch_size=4, lr=3e-3, device=torch.device("cpu"))
    for name in C.CONDITIONS:
        model, ckpt = C.run_condition(name, 0, data, tmp_path, maps, **kw)
        assert len(ckpt["history"]["val_iou"]) == 6
        assert ckpt["history"]["train_loss"][-1] < ckpt["history"]["train_loss"][0]
        first = evaluate_per_image(model, data["test"])

        # Rechargement : mêmes scores, et plus aucun NaN dans l'historique
        again, ckpt2 = C.run_condition(name, 0, data, tmp_path, maps, **kw)
        assert "déjà entraîné" in capsys.readouterr().out
        assert not any(math.isnan(v) for vs in ckpt2["history"].values() for v in vs)
        assert ckpt2["history"] == ckpt["history"]
        assert evaluate_per_image(again, data["test"]).equals(first)


def test_interrupted_run_is_not_reused(fake_dsb, tmp_path, small, capsys):
    root, truth = fake_dsb
    data = C.build_datasets(root, make_splits(truth), (64, 64))
    kw = dict(epochs=1, batch_size=4, device=torch.device("cpu"))
    C.run_condition("unet", 0, data, tmp_path, **kw)
    path = tmp_path / "unet_seed0.pth"
    torch.save({**torch.load(path), "finished": False}, path)
    C.run_condition("unet", 0, data, tmp_path, **kw)
    assert "interrompu" in capsys.readouterr().out
    assert torch.load(path)["finished"]


def test_same_seed_same_result(fake_dsb, tmp_path, small):
    root, truth = fake_dsb
    data = C.build_datasets(root, make_splits(truth), (64, 64))
    kw = dict(epochs=2, batch_size=4, device=torch.device("cpu"))
    a = C.run_condition("unet", 1, data, tmp_path / "a", **kw)[1]
    b = C.run_condition("unet", 1, data, tmp_path / "b", **kw)[1]
    assert a["history"] == b["history"]


def test_short_trial_is_not_reused(fake_dsb, tmp_path, small, capsys):
    """Un essai à 1 epoch ne doit pas passer pour l'entraînement complet."""
    root, truth = fake_dsb
    data = C.build_datasets(root, make_splits(truth), (64, 64))
    kw = dict(batch_size=4, device=torch.device("cpu"))
    C.run_condition("unet", 0, data, tmp_path, epochs=1, **kw)
    _, ckpt = C.run_condition("unet", 0, data, tmp_path, epochs=2, **kw)
    assert "autres réglages" in capsys.readouterr().out
    assert len(ckpt["history"]["val_loss"]) == 2
