"""
dataset.py — Dataset PyTorch pour DSB 2018 (nucleus segmentation)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class NucleusDataset(Dataset):
    """
    Dataset PyTorch pour la Data Science Bowl 2018.

    Structure attendue dans `root` ::

        <image_id>/
            images/<image_id>.png
            masks/<mask_id_1>.png
            masks/<mask_id_2>.png   # un fichier par instance
            ...

    Les masques d'instances sont fusionnés en un masque binaire unique.

    Args:
        root:      chemin vers stage1_train ou stage1_test
        ids:       liste explicite d'IDs ; si None, tous les sous-dossiers sont utilisés
        transform: callable albumentations — signature ``f(image=..., mask=...)``
        img_size:  (H, W) de redimensionnement ; None conserve la taille d'origine
        weight_maps: {id: carte (H, W) float32} ; ajoute la clé "weight" au sample.
                     La carte est augmentée avec l'image et le masque.
        cache:     charge images et masques en mémoire une seule fois. Une image a
                   ~44 fichiers de masques : les relire à chaque epoch coûte cher.
    """

    def __init__(
        self,
        root: str | Path,
        ids: Optional[list[str]] = None,
        transform: Optional[Callable] = None,
        img_size: Optional[tuple[int, int]] = (256, 256),
        weight_maps: Optional[dict[str, np.ndarray]] = None,
        cache: bool = False,
    ):
        self.root = Path(root)
        self.weight_maps = weight_maps
        self.transform = transform
        self.img_size = img_size

        if ids is not None:
            self.ids = ids
        else:
            self.ids = sorted([d.name for d in self.root.iterdir() if d.is_dir()])

        if not self.ids:
            raise FileNotFoundError(
                f"Aucun sample trouvé dans {self.root}.\n"
                "Téléchargez les données depuis : "
                "https://www.kaggle.com/c/data-science-bowl-2018/data"
            )

        self._cache: Optional[list[tuple[np.ndarray, np.ndarray]]] = None
        if cache:
            with ThreadPoolExecutor(max_workers=8) as pool:
                self._cache = list(pool.map(self._load_pair, self.ids))

    # ── Propriétés utiles ───────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.ids)

    def get_image_path(self, idx: int) -> Path:
        sample_dir = self.root / self.ids[idx] / "images"
        return next(sample_dir.glob("*.png"))

    # ── Chargement ──────────────────────────────────────────────────────────

    def _load_pair(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        sample_dir = self.root / sample_id
        return self._load_image(sample_dir), self._load_mask(sample_dir)

    def _load_image(self, sample_dir: Path) -> np.ndarray:
        img_path = next((sample_dir / "images").glob("*.png"))
        img = Image.open(img_path).convert("RGB")
        if self.img_size:
            img = img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        return np.array(img, dtype=np.uint8)

    def _load_mask(self, sample_dir: Path) -> np.ndarray:
        """Fusionne tous les masques d'instances en un masque binaire (H, W)."""
        if self.img_size:
            h, w = self.img_size
        else:
            h, w = self._native_size(sample_dir)

        combined = np.zeros((h, w), dtype=np.uint8)
        for mask_path in sorted((sample_dir / "masks").glob("*.png")):
            m = Image.open(mask_path).convert("L")
            if self.img_size:
                m = m.resize((w, h), Image.NEAREST)
            combined = np.maximum(combined, np.array(m, dtype=np.uint8))
        return combined

    def load_instances(self, sample_id: str) -> np.ndarray:
        """Carte des noyaux annotés (H, W) : 0 = fond, 1..K = un numéro par noyau."""
        sample_dir = self.root / sample_id
        h, w = self.img_size if self.img_size else self._native_size(sample_dir)
        labels = np.zeros((h, w), dtype=np.int32)
        for k, mask_path in enumerate(sorted((sample_dir / "masks").glob("*.png")), start=1):
            m = Image.open(mask_path).convert("L")
            if self.img_size:
                m = m.resize((w, h), Image.NEAREST)
            labels[np.array(m) > 0] = k
        return labels

    def _native_size(self, sample_dir: Path) -> tuple[int, int]:
        img_path = next((sample_dir / "images").glob("*.png"))
        with Image.open(img_path) as img:
            w, h = img.size
        return h, w

    # ── __getitem__ ─────────────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        # image (H, W, 3) uint8 — mask (H, W) uint8 — weight (H, W) float32
        image, mask = self._cache[idx] if self._cache else self._load_pair(self.ids[idx])
        weight = self.weight_maps[self.ids[idx]] if self.weight_maps is not None else None

        if self.transform:
            targets = {"image": image, "mask": mask}
            if weight is not None:
                targets["weight_map"] = weight
            aug = self.transform(**targets)
            image, mask = aug["image"], aug["mask"]
            weight = aug.get("weight_map")

        # numpy → tensor
        # Deux cas selon que le transform inclut PerChannelNormalize ou non :
        #   • uint8  → pas de normalisation dans le transform → on divise par 255
        #   • float32 → PerChannelNormalize a déjà normalisé en z-score → copie directe
        if isinstance(image, np.ndarray):
            if image.dtype == np.uint8:
                image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            else:
                # float32 issu de PerChannelNormalize (z-score, non borné)
                image = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).unsqueeze(0).float() / 255.0

        sample = {"image": image, "mask": mask, "id": self.ids[idx]}
        if weight is not None:
            sample["weight"] = torch.from_numpy(np.ascontiguousarray(weight)).unsqueeze(0)
        return sample

    # ── Statistiques (sans transform) ───────────────────────────────────────

    def image_stats(self, idx: int) -> dict:
        """Retourne des méta-données brutes pour l'EDA (sans transform)."""
        sample_dir = self.root / self.ids[idx]
        img_path = next((sample_dir / "images").glob("*.png"))
        with Image.open(img_path) as img:
            w, h = img.size
            mode = img.mode
        n_masks = len(list((sample_dir / "masks").glob("*.png")))
        return {
            "id": self.ids[idx],
            "width": w,
            "height": h,
            "mode": mode,
            "n_nuclei": n_masks,
        }


# ── DataLoaders ─────────────────────────────────────────────────────────────


def build_dataloaders(
    train_dir: str | Path,
    val_split: float = 0.15,
    img_size: tuple[int, int] = (256, 256),
    batch_size: int = 8,
    num_workers: int = 4,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """
    Construit les DataLoaders train / val depuis ``stage1_train``.

    Ancien découpage en 2 lots (570 / 100), conservé pour réévaluer les
    checkpoints de mai 2026. Les nouveaux entraînements utilisent ``splits.py``.

    Le split est reproductible via ``seed``.  Les transforms peuvent différer
    entre train (augmentations) et val (resize seul).

    Returns:
        (train_loader, val_loader)
    """
    train_dir = Path(train_dir)
    all_ids = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(all_ids).tolist()

    n_val = max(1, int(len(shuffled) * val_split))
    val_ids = shuffled[:n_val]
    train_ids = shuffled[n_val:]

    train_dataset = NucleusDataset(train_dir, ids=train_ids, transform=train_transform, img_size=img_size)
    val_dataset = NucleusDataset(train_dir, ids=val_ids, transform=val_transform, img_size=img_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
