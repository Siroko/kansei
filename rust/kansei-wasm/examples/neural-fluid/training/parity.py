"""Check the engine's network against PyTorch's on the same weights and inputs.

    python training/parity.py make --data <dump> --out <file.nfw>     # a random network (seeded)
    native --eval <dump> --weights <file.nfw> --out <dir>             # the engine runs it
    python training/parity.py compare --data <dump> --nfw <file.nfw> --wgsl <dir>

`make` writes a randomly initialised U-Net (input statistics from the dump, the head's bias
raised so most outputs are lit) as a weights file; `compare` reads that file back into PyTorch
(the same half-float weights), runs it on the dumped inputs and reports the largest difference
from the engine's radiance. The engine re-renders each frame's inputs from the restored scene, so
this checks the whole runtime path: the scene's restore, the two layers, the packing and
normalisation, and every kernel.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export import export, layers  # noqa: E402
from nf import data as D  # noqa: E402
from nf.model import UNet  # noqa: E402


def load_nfw(path):
    """A UNet with the weights of a `.nfw` file (as half floats, like the engine's)."""
    raw = open(path, 'rb').read()
    assert raw[:4] == b'NFW1'
    n = struct.unpack('<I', raw[4:8])[0]
    h = json.loads(raw[8:8 + n])
    blob = np.frombuffer(raw[(8 + n + 3) // 4 * 4:], np.float16).astype(np.float32)
    model = UNet(widths=h['widths'])
    model.in_mean.copy_(torch.tensor(h['mean']))
    model.in_std.copy_(torch.tensor(h['std']))
    for (name, conv, _), info in zip(layers(model), h['layers']):
        assert name == info['name']
        w = conv.weight
        conv.weight.data.copy_(torch.from_numpy(blob[info['w']:info['w'] + w.numel()].reshape(w.shape)))
        conv.bias.data.copy_(torch.from_numpy(blob[info['b']:info['b'] + conv.bias.numel()]))
    return model.eval()


def make(a):
    torch.manual_seed(1)
    model = UNet()
    names = D.frame_names(a.data)
    mean, std = D.channel_stats(a.data, names, count=len(names))
    model.in_mean.copy_(torch.from_numpy(mean))
    model.in_std.copy_(torch.from_numpy(std))
    with torch.no_grad():
        model.head.bias.fill_(1.0)
    print(a.out, export(model, a.out), 'bytes')


@torch.no_grad()
def compare(a):
    model = load_nfw(a.nfw).double()
    worst = 0.0
    for n in D.frame_names(a.data):
        p = os.path.join(a.wgsl, n + '.rad.f16')
        if not os.path.exists(p):
            continue
        x = torch.from_numpy(D.read_inputs(a.data, n).astype(np.float64))[None]
        ref = D.radiance_from_target(model(x))[0].numpy()
        got = np.fromfile(p, np.float16).astype(np.float64).reshape(ref.shape)
        err = np.abs(ref - got)
        rel = err / np.maximum(np.abs(ref), 1e-3)
        worst = max(worst, float(err.max()))
        print(f'{n}: radiance mean {ref.mean():.4f}, max abs error {err.max():.2e}, p99.9 relative {np.percentile(rel, 99.9):.2e}, pixels off by >1% {(rel > 0.01).mean() * 100:.3f}%')
    print('worst max abs error', worst)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('make')
    m.add_argument('--data', required=True)
    m.add_argument('--out', required=True)
    c = sub.add_parser('compare')
    c.add_argument('--data', required=True)
    c.add_argument('--nfw', required=True)
    c.add_argument('--wgsl', required=True)
    a = ap.parse_args()
    make(a) if a.cmd == 'make' else compare(a)


if __name__ == '__main__':
    main()
