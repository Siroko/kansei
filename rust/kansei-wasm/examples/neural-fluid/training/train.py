"""Train the U-Net on the dumped frames and their Cycles references (on the PC's GPU).

    python training/train.py prepare --data <dump> --refs <refs>       # EXRs -> .t.f16 targets
    python training/train.py train --data <dump> --out <run> [--iters 100000] [--batch 8]

Loss (the neural light experiment's arm B recipe): L1 on log(1 + radiance) over every pixel, plus
half that on its image gradients, which keeps caustic lines, contact shadows and edges sharp;
pixels of water, metal and glass weigh `1 + --focus` (2.5 by default).
AdamW with a one-cycle schedule, bf16 autocast. Validation is on the last 50 episodes, never on
the held-out sequence (the example's own scene).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nf import data as D  # noqa: E402
from nf.model import UNet, macs, parameter_count  # noqa: E402


def l1(a, b, w=None):
    d = (a - b).abs()
    return d.mean() if w is None else (d * w).sum() / (w.sum() * d.shape[1]).clamp(min=1)


def gradient_l1(a, b, w=None):
    wx = None if w is None else torch.maximum(w[..., :, 1:], w[..., :, :-1])
    wy = None if w is None else torch.maximum(w[..., 1:, :], w[..., :-1, :])
    return l1(a[..., :, 1:] - a[..., :, :-1], b[..., :, 1:] - b[..., :, :-1], wx) + l1(a[..., 1:, :] - a[..., :-1, :], b[..., 1:, :] - b[..., :-1, :], wy)


def weights(x, focus):
    """Per-pixel loss weights: 1, plus `focus` where the water, a metal or a glass body is (the
    caustics, reflections and refractions, a small share of the frame's pixels)."""
    if focus <= 0:
        return None
    water, metal, glass = x[:, 16:17], x[:, 11:12], x[:, 12:13]
    return 1.0 + focus * torch.clamp(water + metal + glass, 0.0, 1.0)


def loss_fn(pred, y, w=None):
    return l1(pred, y, w) + 0.5 * gradient_l1(pred, y, w)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for x, t in loader:
        x, t = x.to(device).float(), t.to(device).float()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            p = model(x)
        tot += l1(p.float(), D.target_from_radiance(t)).item() * x.shape[0]
        n += x.shape[0]
    model.train()
    return tot / max(n, 1)


def train(a):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(a.out, exist_ok=True)
    names = D.ready_names(a.data)
    train_names, val_names = D.split(names)
    print(f'{len(train_names)} training frames, {len(val_names)} validation frames', flush=True)
    model = UNet(widths=a.widths).to(device)
    stats_path = os.path.join(a.out, 'stats.json')
    if os.path.exists(stats_path):
        st = json.load(open(stats_path))
        mean, std = np.array(st['mean'], np.float32), np.array(st['std'], np.float32)
    else:
        mean, std = D.channel_stats(a.data, train_names)
        json.dump({'mean': mean.tolist(), 'std': std.tolist()}, open(stats_path, 'w'), indent=1)
    model.in_mean.copy_(torch.from_numpy(mean))
    model.in_std.copy_(torch.from_numpy(std))
    print(f'parameters {parameter_count(model)}, MACs at 512x288 {macs(model, 288, 512) / 1e9:.2f} G', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.03)
    start = 0
    ckpt = os.path.join(a.out, 'last.pt')
    if a.resume and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=device)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start = ck['iter']
    tl = DataLoader(D.Frames(a.data, train_names), batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    vl = DataLoader(D.Frames(a.data, val_names), batch_size=a.batch, num_workers=min(4, a.workers))
    json.dump({'widths': a.widths, 'iters': a.iters, 'batch': a.batch, 'lr': a.lr, 'focus': a.focus, 'train_frames': len(train_names), 'val_frames': len(val_names)}, open(os.path.join(a.out, 'config.json'), 'w'), indent=2)
    log = open(os.path.join(a.out, 'train_log.jsonl'), 'a')
    it, best, t0 = start, float('inf'), time.time()
    model.train()
    while it < a.iters:
        for x, t in tl:
            x = x.to(device, non_blocking=True).float()
            y = D.target_from_radiance(t.to(device, non_blocking=True).float())
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                p = model(x)
            loss = loss_fn(p.float(), y, weights(x, a.focus))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            it += 1
            if it % 100 == 0:
                rec = {'iter': it, 'loss': loss.item(), 'lr': sched.get_last_lr()[0], 'elapsed_s': round(time.time() - t0, 1)}
                if it % 2000 == 0 or it == a.iters:
                    rec['val_l1_log'] = validate(model, vl, device)
                    torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'iter': it, 'widths': a.widths}, ckpt)
                    if rec['val_l1_log'] < best:
                        best = rec['val_l1_log']
                        torch.save({'model': model.state_dict(), 'iter': it, 'widths': a.widths}, os.path.join(a.out, 'best.pt'))
                log.write(json.dumps(rec) + '\n')
                log.flush()
                print(rec, flush=True)
            if it >= a.iters:
                break
    print('done; best validation L1(log)', best, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--data', required=True)
    p.add_argument('--refs', required=True)
    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--iters', type=int, default=100000)
    t.add_argument('--batch', type=int, default=8)
    t.add_argument('--lr', type=float, default=2e-3)
    t.add_argument('--widths', type=int, nargs='+', default=[24, 32, 48, 64, 96])
    t.add_argument('--workers', type=int, default=8)
    t.add_argument('--focus', type=float, default=1.5, help='extra loss weight on water, metal and glass pixels')
    t.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print('ready:', D.prepare(a.data, a.refs), flush=True)
    else:
        train(a)


if __name__ == '__main__':
    main()
