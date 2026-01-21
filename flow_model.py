import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import math
from tqdm import tqdm
from torch.optim.lr_scheduler import OneCycleLR

# =====================================================
# Time embedding (continuous t in [0,1])
# =====================================================
def timestep_embedding(t, dim):
    half = dim // 2
    emb = math.log(10000) / (half - 1)
    emb = torch.exp(torch.arange(half, device=t.device) * -emb)
    emb = t[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    return emb

# =====================================================
# UNet components (same as your DDPM version)
# =====================================================
class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        n, c, h, w = x.shape
        x = x.view(n, self.groups, c // self.groups, h, w)
        x = x.transpose(1, 2).contiguous().view(n, -1, h, w)
        return x

class ConvBnSiLu(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.module = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.module(x)


class ResidualBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels // 2, in_channels // 2, 3, 1, 1, groups=in_channels // 2),
            nn.BatchNorm2d(in_channels // 2),
            ConvBnSiLu(in_channels // 2, out_channels // 2, 1)
        )
        self.branch2 = nn.Sequential(
            ConvBnSiLu(in_channels // 2, in_channels // 2, 1),
            nn.Conv2d(in_channels // 2, in_channels // 2, 3, 1, 1, groups=in_channels // 2),
            nn.BatchNorm2d(in_channels // 2),
            ConvBnSiLu(in_channels // 2, out_channels // 2, 1)
        )
        self.shuffle = ChannelShuffle(2)

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        x = torch.cat([self.branch1(x1), self.branch2(x2)], dim=1)
        return self.shuffle(x)


class ResidualDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 2, 1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            ConvBnSiLu(in_channels, out_channels // 2, 1)
        )
        self.branch2 = nn.Sequential(
            ConvBnSiLu(in_channels, out_channels // 2, 1),
            nn.Conv2d(out_channels // 2, out_channels // 2, 3, 2, 1, groups=out_channels // 2),
            nn.BatchNorm2d(out_channels // 2),
            ConvBnSiLu(out_channels // 2, out_channels // 2, 1)
        )
        self.shuffle = ChannelShuffle(2)

    def forward(self, x):
        x = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        return self.shuffle(x)


class TimeMLP(nn.Module):
    def __init__(self, emb_dim, hidden_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        t = self.mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        return self.act(x + t)

class EncoderBlock(nn.Module):
    def __init__(self, in_c, out_c, tdim):
        super().__init__()
        self.conv0 = nn.Sequential(
            *[ResidualBottleneck(in_c, in_c) for _ in range(3)],
            ResidualBottleneck(in_c, out_c // 2)
        )
        self.time = TimeMLP(tdim, out_c, out_c // 2)
        self.down = ResidualDownsample(out_c // 2, out_c)

    def forward(self, x, t):
        x_shortcut = self.conv0(x)
        x = self.time(x_shortcut, t)
        x = self.down(x)
        return x, x_shortcut

class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c, tdim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv0 = nn.Sequential(
            *[ResidualBottleneck(in_c, in_c) for _ in range(3)],
            ResidualBottleneck(in_c, in_c // 2)
        )
        self.time = TimeMLP(tdim, in_c, in_c // 2)
        self.conv1 = ResidualBottleneck(in_c // 2, out_c // 2)

    def forward(self, x, skip, t):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv0(x)
        x = self.time(x, t)
        return self.conv1(x)

class UNet(nn.Module):
    def __init__(self, time_dim=256, base_dim=64, dim_mults=(2, 4)):
        super().__init__()
        dims = [base_dim] + [base_dim * m for m in dim_mults]
        pairs = list(zip(dims[:-1], dims[1:]))

        self.init = ConvBnSiLu(1, base_dim, 3, padding=1)
        self.time_dim = time_dim

        self.encoders = nn.ModuleList([
            EncoderBlock(a, b, time_dim) for a, b in pairs
        ])

        self.mid = nn.Sequential(
            ResidualBottleneck(dims[-1], dims[-1]),
            ResidualBottleneck(dims[-1], dims[-1] // 2)
        )

        self.decoders = nn.ModuleList([
            DecoderBlock(b, a, time_dim) for a, b in reversed(pairs)
        ])

        self.final = nn.Conv2d(dims[0] // 2, 1, 1)

    def forward(self, x, t):
        t_emb = timestep_embedding(t, self.time_dim)
        x = self.init(x)

        skips = []
        for enc in self.encoders:
            x, h = enc(x, t_emb)
            skips.append(h)

        x = self.mid(x)

        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip, t_emb)

        return self.final(x)

# =====================================================
# Flow Matching Model
# =====================================================
class FlowMatching(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = UNet()

    def loss(self, x):
        B = x.size(0)
        device = x.device

        x0 = torch.randn_like(x)  # noise
        x1 = x  # data
        t = torch.rand(B, device=device)

        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * x1
        v_target = x1 - x0

        v_pred = self.model(xt, t)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(self, n, device, steps=100):
        x = torch.randn(n, 1, 28, 28, device=device)
        dt = 1.0 / steps

        for i in range(steps):
            t = torch.full((n,), i / steps, device=device)
            v = self.model(x, t)
            x = x + v * dt

        return (x + 1) / 2

# =====================================================
# Training
# =====================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("flow_models", exist_ok=True)

    model = FlowMatching().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    epochs = 100
    scheduler = OneCycleLR(
        optimizer, max_lr=1e-3,
        total_steps=epochs * len(loader)
    )

    for epoch in range(epochs):
        model.train()
        for x, _ in loader:
            x = x.to(device)
            loss = model.loss(x)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        print(f"Epoch {epoch} | Loss {loss.item():.4f}")

        # Save model
        torch.save(model.state_dict(), f"flow_models/flow_model_epoch_{epoch}.pth")

        model.eval()
        with torch.no_grad():
            samples = model.sample(25, device)
            fig, axes = plt.subplots(5, 5, figsize=(8, 8))
            for i in range(25):
                axes[i // 5, i % 5].imshow(samples[i, 0].cpu(), cmap="gray")
                axes[i // 5, i % 5].axis("off")
            plt.tight_layout()
            plt.savefig(f"flow_images/epoch_{epoch}.png")
            plt.close()


if __name__ == "__main__":
    main()

    # Load the trained model and sample with more steps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlowMatching().to(device)
    model.load_state_dict(torch.load("flow_models/flow_model_epoch_99.pth"))
    model.eval()
    with torch.no_grad():
        samples = model.sample(25, device, steps=200)  # Increase steps to 200
        fig, axes = plt.subplots(5, 5, figsize=(8, 8))
        for i in range(25):
            axes[i // 5, i % 5].imshow(samples[i, 0].cpu(), cmap="gray")
            axes[i // 5, i % 5].axis("off")
        plt.tight_layout()
        plt.savefig("flow_images/final_sample.png")
        plt.close()
