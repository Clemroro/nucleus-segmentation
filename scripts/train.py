"""
train.py — Script d'entraînement U-Net (CLI)

Usage :
    python scripts/train.py --epochs 50 --batch_size 8 --lr 1e-4
"""
import argparse
import sys
from pathlib import Path

# Ajouter src/ au path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.models.unet import UNet
from src.models.losses import BCEDiceLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement U-Net — Nucleus Segmentation")
    parser.add_argument("--data_dir",    type=str,   default="data/raw/stage1_train", help="Dossier des données d'entraînement")
    parser.add_argument("--epochs",      type=int,   default=50,    help="Nombre d'epochs")
    parser.add_argument("--batch_size",  type=int,   default=8,     help="Taille de batch")
    parser.add_argument("--lr",          type=float, default=1e-4,  help="Learning rate initial")
    parser.add_argument("--img_size",    type=int,   default=256,   help="Taille des images redimensionnées")
    parser.add_argument("--val_split",   type=float, default=0.15,  help="Fraction du val set (conformal + validation)")
    parser.add_argument("--checkpoint",  type=str,   default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--device",      type=str,   default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return parser.parse_args()


def get_device(choice: str) -> torch.device:
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(choice)


def main():
    args = parse_args()
    device = get_device(args.device)
    print(f"🚀 Device : {device}")

    # ── Modèle ────────────────────────────────────────────────────────────────
    model = UNet(in_channels=3, out_channels=1).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📐 U-Net — {total_params:,} paramètres")

    # ── Optimiseur & loss ─────────────────────────────────────────────────────
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5, verbose=True)
    criterion = BCEDiceLoss(bce_weight=0.5)

    from src.data.dataset import build_dataloaders

    train_loader, val_loader = build_dataloaders(
        train_dir=args.data_dir,
        val_split=args.val_split,
        img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        num_workers=4,
    )
    print(f"Train : {len(train_loader.dataset)} samples — Val : {len(val_loader.dataset)} samples")

    # ── Boucle d'entraînement ─────────────────────────────────────────────────
    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        # TODO : implémenter la boucle dans 02_training.ipynb

    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    print(f"\n✅ Checkpoint sera sauvegardé dans : {args.checkpoint}")


if __name__ == "__main__":
    main()
