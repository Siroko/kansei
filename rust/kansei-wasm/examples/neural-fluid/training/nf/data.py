"""The dumped frames and their Cycles references.

A dump folder holds `frames/<name>.in.f16` (the packed inputs, `[channel][y][x]` half floats,
written by `native --dump`), `<name>.json` and `<name>.h.f32`; a references folder holds
`<name>.exr` (linear radiance). `prepare` turns each EXR into `<name>.t.f16` (`[3][y][x]` half
floats) beside the inputs, so training reads raw arrays only.
"""
import glob
import json
import os
import time

import numpy as np

try:  # the stills and the figures need only numpy
    import torch
    _Dataset = torch.utils.data.Dataset
except ImportError:
    torch = None
    _Dataset = object

from . import constants as K

CHANNELS = 40
# radiance is clamped here for the targets (reflections of the light itself reach thousands)
MAX_RADIANCE = 64.0


def frame_names(data_dir):
    return sorted(os.path.basename(p)[:-len('.in.f16')] for p in glob.glob(os.path.join(data_dir, 'frames', '*.in.f16')))


def read_json(data_dir, name):
    with open(os.path.join(data_dir, 'frames', name + '.json')) as f:
        return json.load(f)


def read_inputs(data_dir, name, h=None, w=None):
    rec = read_json(data_dir, name) if h is None else None
    if rec is not None:
        h, w = rec['height'], rec['width']
    return np.fromfile(os.path.join(data_dir, 'frames', name + '.in.f16'), np.float16).reshape(CHANNELS, h, w)


def read_exr(path):
    """Linear RGB (h, w, 3) float32 from a Cycles EXR (single or multilayer)."""
    import OpenEXR
    f = OpenEXR.File(path)
    ch = {}
    for p in f.parts:
        ch.update(p.channels)
    for key in ('RGB', 'RGBA', 'ViewLayer.Combined', 'Combined'):
        if key in ch:
            return np.asarray(ch[key].pixels, np.float32)[..., :3]
    r, g, b = (ch[k].pixels for k in ('R', 'G', 'B'))
    return np.stack([r, g, b], -1).astype(np.float32)


def read_position(path):
    """The Position pass (Kansei's world: x, y, z) of a multilayer EXR, or None."""
    import OpenEXR
    f = OpenEXR.File(path)
    ch = {}
    for p in f.parts:
        ch.update(p.channels)
    keys = [k for k in ch if k.endswith('Position.X')]
    if not keys:
        return None
    base = keys[0][:-1]
    bx, by, bz = (np.asarray(ch[base + c].pixels, np.float32) for c in 'XYZ')
    return np.stack([bx, bz, -by], -1)


# Frames darker than this (their mean displayed value, 0 to 1) are left out of training: a sun
# the scene blocks leaves a frame near black, which teaches the network nothing about light.
MIN_BRIGHTNESS = 0.12


def prepare(data_dir, refs_dir, min_brightness=MIN_BRIGHTNESS):
    """Write `<name>.t.f16` for every frame whose EXR exists and is bright enough; returns how
    many are ready and lists the frames left out in `rejected.txt`."""
    from .display import display
    ready = 0
    rejected_path = os.path.join(data_dir, 'rejected.txt')
    rejected = set(open(rejected_path).read().split()) if os.path.exists(rejected_path) else set()
    for name in frame_names(data_dir):
        out = os.path.join(data_dir, 'frames', name + '.t.f16')
        exr = os.path.join(refs_dir, name + '.exr')
        if os.path.exists(out):
            ready += 1
            continue
        if name in rejected or not os.path.exists(exr):
            continue
        if time.time() - os.path.getmtime(exr) < 30:
            continue  # still being written by a render that runs alongside
        rgb = read_exr(exr)
        if display(rgb).mean() < min_brightness:
            rejected.add(name)
            continue
        np.clip(rgb, 0.0, 65000.0).transpose(2, 0, 1).astype(np.float16).tofile(out)
        ready += 1
    with open(rejected_path, 'w') as f:
        f.write('\n'.join(sorted(rejected)))
    print(f'{len(rejected)} frames left out as too dark (mean display value under {min_brightness})', flush=True)
    return ready


def target_from_radiance(rgb):
    """The network's target: log(1 + radiance), radiance clamped."""
    return torch.log1p(torch.clamp(rgb * K.TARGET_SCALE, 0.0, MAX_RADIANCE))


def radiance_from_target(y):
    return torch.expm1(torch.clamp(y, 0.0, 12.0)) / K.TARGET_SCALE


class Frames(_Dataset):
    """(inputs, target) pairs as half-float tensors: (40, h, w) and (3, h, w) radiance."""

    def __init__(self, data_dir, names, h=288, w=512):
        self.data_dir, self.names, self.h, self.w = data_dir, names, h, w

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        base = os.path.join(self.data_dir, 'frames', n)
        x = np.fromfile(base + '.in.f16', np.float16).reshape(CHANNELS, self.h, self.w)
        t = np.fromfile(base + '.t.f16', np.float16).reshape(3, self.h, self.w)
        return torch.from_numpy(x), torch.from_numpy(t)


def ready_names(data_dir):
    return [n for n in frame_names(data_dir) if os.path.exists(os.path.join(data_dir, 'frames', n + '.t.f16'))]


def split(names, val_episodes=50):
    """Validation: the last `val_episodes` episodes (by number)."""
    episodes = sorted({n.split('_')[0] for n in names})
    val = set(episodes[-val_episodes:])
    return [n for n in names if n.split('_')[0] not in val], [n for n in names if n.split('_')[0] in val]


def channel_stats(data_dir, names, count=400):
    """Per-channel mean and std over `count` frames."""
    rng = np.random.default_rng(0)
    pick = rng.choice(len(names), size=min(count, len(names)), replace=False)
    s = np.zeros(CHANNELS)
    s2 = np.zeros(CHANNELS)
    n = 0
    for i in pick:
        x = read_inputs(data_dir, names[i], 288, 512).astype(np.float64).reshape(CHANNELS, -1)
        s += x.sum(1)
        s2 += (x * x).sum(1)
        n += x.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean * mean, 1e-8))
    # channels that never vary (a constant) are left alone
    std[std < 1e-4] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)
