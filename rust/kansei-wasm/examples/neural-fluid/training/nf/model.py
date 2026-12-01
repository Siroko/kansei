"""The network: a five-level U-Net from the packed inputs to log radiance, built only from what
the WGSL engine (`src/unet.rs`) runs exactly:

- 3 × 3 convolutions, zero padding 1, stride 1 or 2 (stride 2 halves the size, rounding up), ReLU;
- up the decoder: bilinear upsampling to the skip's size (`align_corners=False`), concatenated
  before the skip, then two convolutions;
- a 1 × 1 head to RGB.

The inputs are normalised by fixed per-channel statistics stored in the model (the WGSL packing
pass applies the same before anything reads them). Widths are multiples of 4 (the engine works
on vec4 channel groups).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CHANNELS


class UNet(nn.Module):
    def __init__(self, cin=CHANNELS, widths=(24, 32, 48, 64, 96), cout=3):
        super().__init__()
        assert cin % 4 == 0 and all(w % 4 == 0 for w in widths)
        self.widths = tuple(widths)
        self.register_buffer('in_mean', torch.zeros(cin))
        self.register_buffer('in_std', torch.ones(cin))
        self.enc = nn.ModuleList()
        prev = cin
        for i, w in enumerate(widths):
            self.enc.append(nn.ModuleList([nn.Conv2d(prev, w, 3, stride=1 if i == 0 else 2, padding=1), nn.Conv2d(w, w, 3, padding=1)]))
            prev = w
        self.dec = nn.ModuleList()
        for i in range(len(widths) - 2, -1, -1):
            self.dec.append(nn.ModuleList([nn.Conv2d(widths[i + 1] + widths[i], widths[i], 3, padding=1), nn.Conv2d(widths[i], widths[i], 3, padding=1)]))
        self.head = nn.Conv2d(widths[0], cout, 1)

    def normalise(self, x):
        return (x - self.in_mean[None, :, None, None]) / self.in_std[None, :, None, None]

    def forward(self, x, normalised=False):
        if not normalised:
            x = self.normalise(x)
        skips = []
        for a, b in self.enc:
            x = F.relu(b(F.relu(a(x))))
            skips.append(x)
        for (a, b), skip in zip(self.dec, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], 1)
            x = F.relu(b(F.relu(a(x))))
        return self.head(x)


def parameter_count(m):
    return sum(p.numel() for p in m.parameters())


def macs(m, h, w):
    """Multiply-accumulates of one forward pass at h × w (convolutions only)."""
    total, hh, ww, shapes = 0, h, w, []
    for i, (a, b) in enumerate(m.enc):
        if i > 0:
            hh, ww = (hh + 1) // 2, (ww + 1) // 2
        shapes.append((hh, ww))
        total += hh * ww * 9 * (a.in_channels * a.out_channels + b.in_channels * b.out_channels)
    for (a, b), (hh, ww) in zip(m.dec, reversed(shapes[:-1])):
        total += hh * ww * 9 * (a.in_channels * a.out_channels + b.in_channels * b.out_channels)
    return total + h * w * m.head.in_channels * m.head.out_channels
