"""Smooth MLP, RealNVP diffeomorphism, and per-sample ConvNet/ResNet encoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothResidualEncoder(nn.Module):
    """C^infty residual SiLU MLP encoder for exact synthetic Jacobian evaluation."""

    def __init__(
        self,
        in_dim: int,
        emb_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.emb_dim = emb_dim
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.input_proj(x))
        for block in self.blocks:
            h = h + 0.5 * self.act(block(h))
        return self.out_proj(h)


class AffineCoupling4D(nn.Module):
    """Masked 4D affine coupling layer initialized to the identity map."""

    def __init__(self, mask: torch.Tensor, hidden: int = 96) -> None:
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 8),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xm = x * self.mask
        st = self.net(xm)
        s, t = st[:, :4], st[:, 4:]
        s = 8.0 * torch.tanh(s / 8.0) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        y = xm + (1.0 - self.mask) * (x * torch.exp(s) + t)
        return y, s.sum(dim=-1)


class RealNVP4D(nn.Module):
    """Six-layer 4D RealNVP diffeomorphism with learnable global log-scale."""

    def __init__(self) -> None:
        super().__init__()
        self.global_log_scale = nn.Parameter(torch.zeros(4))
        self.global_shift = nn.Parameter(torch.zeros(4))
        masks = [
            torch.tensor([1.0, 1.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0, 1.0]),
            torch.tensor([1.0, 0.0, 1.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0, 1.0]),
            torch.tensor([1.0, 1.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0, 1.0]),
        ]
        self.layers = nn.ModuleList([AffineCoupling4D(m) for m in masks])

    def forward_with_logdet(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ld = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        h = x
        for layer in self.layers:
            h, dld = layer(h)
            ld = ld + dld
        h = h * torch.exp(self.global_log_scale) + self.global_shift
        ld = ld + self.global_log_scale.sum()
        return h, ld


class SmoothConvEncoder(nn.Module):
    """Per-sample 3-layer Conv2d + SiLU encoder for 28x28 grayscale images.

    Omits BatchNorm so `jacrev(vmap(...))` evaluates pure per-sample Jacobians;
    `use_groupnorm=True` enables GroupNorm for the normalization scaling ablation.
    """

    def __init__(
        self,
        in_channels: int = 1,
        emb_dim: int = 32,
        use_groupnorm: bool = False,
        channels: tuple[int, int, int] = (32, 64, 128),
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        c1, c2, c3 = channels
        backbone: list[nn.Module] = [nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1)]
        if use_groupnorm:
            backbone.append(nn.GroupNorm(4, c1))
        backbone.append(nn.SiLU())

        backbone.append(nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1))
        if use_groupnorm:
            backbone.append(nn.GroupNorm(8, c2))
        backbone.append(nn.SiLU())

        backbone.append(nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1))
        if use_groupnorm:
            backbone.append(nn.GroupNorm(8 if c3 % 8 == 0 else 4, c3))
        backbone.append(nn.SiLU())

        backbone.extend(
            [
                nn.Flatten(),
                nn.Linear(c3 * 4 * 4, hidden_dim),
                nn.SiLU(),
            ]
        )
        self.backbone = nn.Sequential(*backbone)
        self.head = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResidualConv6Encoder(nn.Module):
    """Six-Conv2d residual encoder pairing matched unnormalized and Pre-LN topologies."""

    def __init__(
        self,
        in_channels: int = 1,
        emb_dim: int = 32,
        channels: tuple[int, int, int] = (32, 64, 128),
        hidden_dim: int = 256,
        use_preln: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        self.use_preln = use_preln
        c1, c2, c3 = channels
        self.s1 = nn.Sequential(nn.Conv2d(in_channels, c1, 3, stride=2, padding=1), nn.SiLU())
        self.ln1 = nn.GroupNorm(1, c1) if use_preln else nn.Identity()
        self.r1 = nn.Sequential(nn.Conv2d(c1, c1, 3, padding=1), nn.SiLU())

        self.s2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.SiLU())
        self.ln2 = nn.GroupNorm(1, c2) if use_preln else nn.Identity()
        self.r2 = nn.Sequential(nn.Conv2d(c2, c2, 3, padding=1), nn.SiLU())

        self.s3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1), nn.SiLU())
        self.ln3 = nn.GroupNorm(1, c3) if use_preln else nn.Identity()
        self.r3 = nn.Sequential(nn.Conv2d(c3, c3, 3, padding=1), nn.SiLU())

        # Zero-init unnormalized residual branches so initial signal variance matches Pre-LN.
        if not use_preln:
            for rblock in (self.r1, self.r2, self.r3):
                nn.init.zeros_(rblock[0].weight)
                nn.init.zeros_(rblock[0].bias)

        self.flat = nn.Flatten()
        self.fc = nn.Sequential(nn.Linear(c3 * 4 * 4, hidden_dim), nn.SiLU())
        self.head = nn.Linear(hidden_dim, emb_dim)

    def encode_conv(self, x: torch.Tensor) -> torch.Tensor:
        h = self.s1(x)
        h = h + self.r1(self.ln1(h))
        h = self.s2(h)
        h = h + self.r2(self.ln2(h))
        h = self.s3(h)
        h = h + self.r3(self.ln3(h))
        return self.flat(h)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode_conv(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_features(x))


class SmoothResBlock(nn.Module):
    """Per-sample SiLU residual block with optional GroupNorm."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, use_gn: bool = False, res_scale: float = 0.5) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.c1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1)
        self.n1 = nn.GroupNorm(8, out_c) if use_gn else nn.Identity()
        self.c2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1)
        self.n2 = nn.GroupNorm(8, out_c) if use_gn else nn.Identity()
        if not use_gn:
            nn.init.zeros_(self.c2.weight)
            nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(in_c, out_c, 1, stride=stride) if (stride != 1 or in_c != out_c) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(self.skip(x) + self.res_scale * h)


class SmoothCIFARResNet(nn.Module):
    """Three-stage smooth ResNet (64 -> 128 -> 256, 512 -> d) for 32x32 RGB images."""

    def __init__(self, emb_dim: int = 32, use_gn: bool = False) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.GroupNorm(8, 64) if use_gn else nn.Identity(),
            nn.SiLU(),
        )
        self.b1 = SmoothResBlock(64, 64, 1, use_gn)
        self.b2 = SmoothResBlock(64, 128, 2, use_gn)
        self.b3 = SmoothResBlock(128, 256, 2, use_gn)
        self.proj = nn.Sequential(nn.Linear(256, 512), nn.SiLU())
        self.head = nn.Linear(512, emb_dim)

    def encode_backbone(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(self.stem(x))))
        return torch.cat([h.mean(dim=(-2, -1)), F.adaptive_avg_pool2d(h, 2).flatten(1)], dim=1)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(self.stem(x))))
        return self.proj(h.mean(dim=(-2, -1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_features(x))
