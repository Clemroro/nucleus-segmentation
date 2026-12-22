"""Faux jeu DSB : mêmes dossiers que stage1_train, noyaux = disques."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_fake_dsb(root: Path, n: int = 40, size: int = 64, seed: int = 0) -> dict[str, str]:
    """Crée n samples RGBA ; retourne {id: modalité}."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    styles = {                       # (fond RGB, noyau RGB)
        "fluorescence": ((8, 8, 8), (120, 120, 120)),
        "histologie": ((225, 190, 225), (110, 60, 150)),
        "champ_clair": ((220, 220, 220), (90, 90, 90)),
    }
    truth = {}
    for i in range(n):
        name = ["fluorescence", "fluorescence", "histologie", "champ_clair"][i % 4]
        sid = f"img{i:03d}"
        (root / sid / "images").mkdir(parents=True)
        (root / sid / "masks").mkdir()
        bg, fg = styles[name]
        img = np.full((size, size, 3), bg, dtype=float)
        taken = np.zeros((size, size), dtype=bool)
        k = 0
        for _ in range(8):
            cy, cx, r = rng.integers(8, size - 8), rng.integers(8, size - 8), rng.integers(4, 8)
            disk = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r**2) & ~taken
            if disk.sum() < 20:
                continue
            taken |= disk
            img[disk] = fg
            Image.fromarray((disk * 255).astype(np.uint8)).save(root / sid / "masks" / f"m{k}.png")
            k += 1
        img = np.clip(img + rng.normal(0, 4, (size, size, 1)), 0, 255).astype(np.uint8)
        rgba = np.dstack([img, np.full((size, size), 255, np.uint8)])
        Image.fromarray(rgba, "RGBA").save(root / sid / "images" / f"{sid}.png")
        truth[sid] = name
    return truth


@pytest.fixture(scope="session")
def fake_dsb(tmp_path_factory):
    root = tmp_path_factory.mktemp("dsb")
    return root, make_fake_dsb(root)
