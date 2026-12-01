"""Write a trained checkpoint as the example's weights file (`.nfw`, read by `src/unet.rs`).

    python training/export.py --run <run dir> [--checkpoint best.pt] --out <file.nfw>

Layout: `NFW1`, a little-endian u32 header length, the JSON header, zero padding to 4 bytes, then
half floats: each layer's weights in PyTorch's `[out][in][ky][kx]` order followed by its biases,
at the offsets (in half floats) the header gives. Layers are listed encoder first (two
convolutions a level, top down), then the decoder (two a level, bottom up), then the 1 × 1 head.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nf import constants as K  # noqa: E402
from nf.model import UNet  # noqa: E402


def layers(model):
    out = []
    for i, (a, b) in enumerate(model.enc):
        out += [(f'enc{i}a', a, True), (f'enc{i}b', b, True)]
    n = len(model.widths)
    for j, (a, b) in enumerate(model.dec):
        level = n - 2 - j
        out += [(f'dec{level}a', a, True), (f'dec{level}b', b, True)]
    out.append(('head', model.head, False))
    return out


def load(run, checkpoint='best.pt'):
    ck = torch.load(os.path.join(run, checkpoint), map_location='cpu')
    model = UNet(widths=ck['widths'])
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck.get('iter', 0)


def export(model, path, iterations=0):
    data, infos = [], []
    offset = 0
    for name, conv, relu in layers(model):
        w = conv.weight.detach().float().numpy()
        b = conv.bias.detach().float().numpy()
        infos.append({'name': name, 'cin': w.shape[1], 'cout': w.shape[0], 'k': w.shape[2], 'stride': conv.stride[0], 'relu': relu, 'w': offset, 'b': offset + w.size})
        data += [w.ravel(), b.ravel()]
        offset += w.size + b.size
    header = {
        'widths': list(model.widths),
        'cin': model.enc[0][0].in_channels,
        'cout': model.head.out_channels,
        'mean': model.in_mean.tolist(),
        'std': model.in_std.tolist(),
        'layers': infos,
        'target_scale': K.TARGET_SCALE,
        'iterations': iterations,
    }
    hj = json.dumps(header).encode()
    blob = np.concatenate(data).astype(np.float16)
    with open(path, 'wb') as f:
        f.write(b'NFW1')
        f.write(struct.pack('<I', len(hj)))
        f.write(hj)
        f.write(b'\0' * ((-(8 + len(hj))) % 4))
        f.write(blob.tobytes())
    return os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', default='best.pt')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    model, it = load(a.run, a.checkpoint)
    size = export(model, a.out, it)
    print(f'{a.out}: {size / 1e6:.2f} MB, iteration {it}')


if __name__ == '__main__':
    main()
