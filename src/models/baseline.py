"""
baseline.py — SimpleSegNet : encodeur-décodeur naïf sans skip connections

Objectif : servir de baseline dans une ablation study face au U-Net.

Deux différences architecturales avec le U-Net :
  • Skip connections : le U-Net concatène les features de l'encodeur à celles
                       du décodeur ; ici le décodeur ne reçoit QUE la sortie du
                       bottleneck, upsamplée progressivement.
  • Upsampling       : convolution transposée (apprise) dans le U-Net,
                       interpolation bilinéaire (non apprise) ici.

L'écart de score mesure donc les deux effets ensemble. Les skip connections en
sont la cause attendue principale, mais cette expérience ne les isole pas.

Les deux modèles partagent :
  • Le même bloc de base DoubleConv (Conv3×3 → BN → ReLU × 2)
  • Le même encodeur (4 niveaux, MaxPool2d)
  • Le même bottleneck
  • La même profondeur de features [64, 128, 256, 512] par défaut
  • Des comptes de paramètres comparables

Conséquence attendue :
  Le SimpleSegNet reconstruit la structure globale (fond / noyaux) mais
  perd les détails fins (contours, petits noyaux) car le signal spatial
  haute résolution ne remonte jamais jusqu'au décodeur.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.unet import DoubleConv   # réutilise le bloc existant


class SimpleSegNet(nn.Module):
    """Encodeur-décodeur sans skip connections — baseline naïf vs U-Net.

    Args:
        in_channels:  canaux d'entrée (3 pour RGB)
        out_channels: canaux de sortie (1 pour segmentation binaire)
        features:     feature maps à chaque niveau de l'encodeur
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: list[int] = [64, 128, 256, 512],
    ):
        super().__init__()

        # ── Encodeur (identique U-Net) ────────────────────────────────────────
        self.encoder = nn.ModuleList()
        self.pool    = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for f in features:
            self.encoder.append(DoubleConv(ch, f))
            ch = f

        # ── Bottleneck (identique U-Net) ──────────────────────────────────────
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # ── Décodeur SANS skip connections ────────────────────────────────────
        # Upsampling bilinéaire (non appris) + DoubleConv pour réduire les canaux.
        # Entrée de chaque bloc = sortie du bloc précédent UNIQUEMENT.
        # Pas de concat → pas de réinjection d'information locale.
        self.decoder = nn.ModuleList()
        ch = features[-1] * 2                    # sortie bottleneck
        for f in reversed(features):
            self.decoder.append(DoubleConv(ch, f))
            ch = f

        # ── Couche finale ─────────────────────────────────────────────────────
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encodeur : descente avec pooling (on ne stocke PAS les skip connections)
        for enc in self.encoder:
            x = enc(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Décodeur : remontée par upsampling bilinéaire uniquement
        for dec in self.decoder:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
            x = dec(x)

        return self.final_conv(x)


if __name__ == "__main__":
    model = SimpleSegNet(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    print(f"Input : {x.shape} -> Output : {out.shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"Parametres : {total:,}")
