"""Comparison images of the held-out sequence: the unlit inputs (as the page's unlit view draws
them), the engine's network, Cycles, and FLIP's error map, side by side and labelled.

    python training/figures.py --data <seq dump> --refs <seq refs> --wgsl <eval dir> --out <dir> --names s0005,s0020 [--flip]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nf import data as D  # noqa: E402
from nf.display import display, srgb  # noqa: E402


def unlit(x):
    """The page's unlit view (src/view.rs): albedo (the sky dark), the water's normals over it."""
    geo = x[8:13].sum(0) > 0.5
    base = np.where(geo[..., None], x[13:16].transpose(1, 2, 0), np.array([0.03, 0.035, 0.045]))
    water = x[16] > 0.5
    n = x[17:20].transpose(1, 2, 0)
    tint = 0.5 + np.stack([n[..., 0], np.zeros_like(n[..., 0]), n[..., 2]], -1) * 6.0
    base = np.where(water[..., None], base * 0.65 + tint * 0.35, base)
    return srgb(np.clip(base, 0, 1))


def label(img, text):
    im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(im).astype(np.float32) / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--refs', required=True)
    ap.add_argument('--wgsl', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--names', required=True)
    ap.add_argument('--flip', action='store_true')
    ap.add_argument('--strip', default='', help='frames for one image: neural over Cycles, a column each')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h, w = 288, 512

    def pred(n):
        return np.fromfile(os.path.join(a.wgsl, n + '.rad.f16'), np.float16).astype(np.float32).reshape(3, h, w).transpose(1, 2, 0)

    for n in a.names.split(','):
        x = D.read_inputs(a.data, n, h, w).astype(np.float32)
        ref = display(D.read_exr(os.path.join(a.refs, n + '.exr')))
        neural = display(pred(n))
        tiles = [label(unlit(x), 'unlit input (Kansei)'), label(neural, 'neural (WGSL U-Net)'), label(ref, 'Cycles reference')]
        if a.flip:
            import flip_evaluator as fl
            err, mean, _ = fl.evaluate(ref, neural, 'LDR')
            tiles.append(label(np.repeat(err[..., None], 3, -1) if err.ndim == 2 else err, f'FLIP {mean:.3f}'))
        img = (np.concatenate(tiles, 1) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(a.out, f'{n}.jpg'), quality=88)
    if a.strip:
        names = a.strip.split(',')
        top = np.concatenate([label(display(pred(n)), f'neural {n}') for n in names], 1)
        bottom = np.concatenate([label(display(D.read_exr(os.path.join(a.refs, n + '.exr'))), f'Cycles {n}') for n in names], 1)
        img = (np.concatenate([top, bottom], 0) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2), Image.LANCZOS).save(os.path.join(a.out, 'sequence.jpg'), quality=88)


if __name__ == '__main__':
    main()
