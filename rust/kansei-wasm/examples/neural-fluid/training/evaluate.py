"""Score the network against Cycles on the held-out sequence (or any dump with references).

    python training/evaluate.py --data <seq dump> --refs <seq refs> --out <dir>
        [--run <run dir>]          # PyTorch's predictions from the run's best checkpoint
        [--wgsl <dir>]             # the engine's (`native --eval` writes <name>.rad.f16)
        [--images s0000,s0030]     # comparison images for these frames

Everything is compared as the example shows it: radiance times the exposure, the fitted ACES
curve, sRGB (`nf/display.py`, the same as `src/view.rs`). PSNR over the frame, FLIP (LDR,
NVIDIA's flip-evaluator) over the frame and over regions: the water, metal and glass bodies.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nf import data as D  # noqa: E402
from nf.display import display  # noqa: E402


def psnr(a, b, mask=None):
    d = (a - b) ** 2
    if mask is not None:
        if mask.sum() < 16:
            return float('nan')
        d = d[mask]
    return float(10 * np.log10(1.0 / max(d.mean(), 1e-12)))


def flip(ref, test):
    import flip_evaluator as fl
    err, mean, _ = fl.evaluate(ref.astype(np.float32), test.astype(np.float32), 'LDR')
    return err, float(mean)


def regions(x):
    """Masks from the packed inputs: water seen, metal, glass."""
    return {'water': x[16] > 0.5, 'metal': x[11] > 0.5, 'glass': x[12] > 0.5}


@torch.no_grad()
def torch_predictions(run, data, names, checkpoint='best.pt'):
    from export import load
    model, _ = load(run, checkpoint)
    # the weights as the engine has them: rounded to half floats
    for p in model.parameters():
        p.copy_(p.half().float())
    model = model.cuda() if torch.cuda.is_available() else model
    out = {}
    for n in names:
        x = torch.from_numpy(D.read_inputs(data, n).astype(np.float32))[None].to(next(model.parameters()).device)
        y = model(x)
        out[n] = D.radiance_from_target(y)[0].permute(1, 2, 0).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--refs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run')
    ap.add_argument('--checkpoint', default='best.pt')
    ap.add_argument('--wgsl')
    ap.add_argument('--images', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = [n for n in D.frame_names(a.data) if os.path.exists(os.path.join(a.refs, n + '.exr'))]
    methods = {}
    if a.run:
        methods['torch'] = torch_predictions(a.run, a.data, names, a.checkpoint)
    if a.wgsl:
        rec = D.read_json(a.data, names[0])
        h, w = rec['height'], rec['width']
        methods['wgsl'] = {n: np.fromfile(os.path.join(a.wgsl, n + '.rad.f16'), np.float16).astype(np.float32).reshape(3, h, w).transpose(1, 2, 0) for n in names if os.path.exists(os.path.join(a.wgsl, n + '.rad.f16'))}
    results = {m: [] for m in methods}
    parity = []
    for n in names:
        ref = display(D.read_exr(os.path.join(a.refs, n + '.exr')))
        x = D.read_inputs(a.data, n)
        masks = regions(x)
        for m, preds in methods.items():
            if n not in preds:
                continue
            img = display(preds[n])
            err, mean = flip(ref, img)
            row = {'name': n, 'psnr': psnr(ref, img), 'flip': mean}
            for k, mask in masks.items():
                row[f'flip_{k}'] = float(err[mask].mean()) if mask.sum() >= 16 else float('nan')
                row[f'psnr_{k}'] = psnr(ref, img, mask)
            results[m].append(row)
        if 'torch' in methods and 'wgsl' in methods and n in methods['wgsl']:
            parity.append(float(np.abs(methods['torch'][n] - methods['wgsl'][n]).max()))
    summary = {}
    for m, rows in results.items():
        keys = [k for k in rows[0] if k != 'name'] if rows else []
        summary[m] = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
        summary[m]['frames'] = len(rows)
    if parity:
        summary['torch_vs_wgsl_max_abs_radiance'] = max(parity)
    json.dump({'summary': summary, 'frames': results}, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))

    from PIL import Image
    for n in [s for s in a.images.split(',') if s]:
        ref = display(D.read_exr(os.path.join(a.refs, n + '.exr')))
        tiles = [ref]
        for m, preds in methods.items():
            if n in preds:
                img = display(preds[n])
                err, _ = flip(ref, img)
                tiles += [img, np.repeat(err[..., None], 3, -1) if err.ndim == 2 else err]
        Image.fromarray((np.clip(np.concatenate(tiles, 1), 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.out, f'{n}.png'))


if __name__ == '__main__':
    main()
