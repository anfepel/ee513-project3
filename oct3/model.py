"""
U-Net for single B-scans.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=32, depth=3):
        super().__init__()
        chs = [ch * 2 ** i for i in range(depth + 1)]
        self.depth = depth
        self.enc = nn.ModuleList([block(1, chs[0])] + [block(chs[i], chs[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.Conv2d(chs[i + 1], chs[i], 1) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x):
        skips, h = [], x
        for i, e in enumerate(self.enc):
            h = e(h)
            if i < self.depth:
                skips.append(h)
                h = F.max_pool2d(h, 2)
        for up, dec in zip(self.up, self.dec):
            h = up(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
            h = dec(torch.cat([h, skips.pop()], 1))
        return x + self.out(h)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def pad_to(x, m=8):
    h, w = x.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    return F.pad(x, (0, pw, 0, ph), mode="reflect"), (h, w)


@torch.no_grad()
def denoise(model, img, device="cpu"):
    x = torch.from_numpy(img[None, None].astype("float32")).to(device)
    x, (h, w) = pad_to(x, 2 ** model.depth)
    return model(x)[0, 0, :h, :w].cpu().numpy()
