"""
unet.py — Architecture U-Net (Ronneberger et al., MICCAI 2015)
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Bloc : Conv 3×3 → BN → ReLU → Conv 3×3 → BN → ReLU"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """
    U-Net pour segmentation d'instances de noyaux cellulaires.

    Args:
        in_channels:  nombre de canaux d'entrée (1 = grayscale, 3 = RGB)
        out_channels: nombre de classes en sortie (1 pour segmentation binaire)
        features:     liste des feature maps à chaque niveau de l'encodeur
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: list[int] = [64, 128, 256, 512],
    ):
        super().__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ── Encodeur ──────────────────────────────────────────────────────────
        ch = in_channels
        for f in features:
            self.encoder.append(DoubleConv(ch, f))
            ch = f

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # ── Décodeur ──────────────────────────────────────────────────────────
        for f in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
            )
            self.decoder.append(DoubleConv(f * 2, f))

        # ── Couche finale ─────────────────────────────────────────────────────
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []

        # Encodeur
        for enc in self.encoder:
            x = enc(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Décodeur
        for i in range(0, len(self.decoder), 2):
            x = self.decoder[i](x)          # up-conv
            skip = skip_connections[i // 2]

            # Gestion des tailles impaires
            if x.shape != skip.shape:
                x = torch.nn.functional.interpolate(x, size=skip.shape[2:])

            x = torch.cat([skip, x], dim=1)
            x = self.decoder[i + 1](x)      # double conv

        return self.final_conv(x)


if __name__ == "__main__":
    model = UNet(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    print(f"Input : {x.shape} → Output : {out.shape}")
    total = sum(p.numel() for p in model.parameters())
    print(f"Paramètres : {total:,}")
