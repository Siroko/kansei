"""Copy frames of the held-out sequence into the page's stills (`www/stills/`): each frame's JSON
and water heights, its Cycles render through the display transform as a PNG, and `stills.json`
listing them. The page restores a still exactly and toggles between the network and Cycles.

    python training/stills.py --data <sequence dump> --refs <sequence refs> --out www/stills --names s0005,s0020,s0035,s0050
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nf import data as D  # noqa: E402
from nf.display import display  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--refs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--names', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = a.names.split(',')
    for n in names:
        rec = D.read_json(a.data, n)
        keep = {k: rec[k] for k in ('name', 'width', 'height', 'channels', 'fov_y', 'near', 'far', 'camera_matrix', 'grid', 'pool_half', 'frame', 'drops')}
        with open(os.path.join(a.out, n + '.json'), 'w') as f:
            json.dump(keep, f, separators=(',', ':'))
        shutil.copyfile(os.path.join(a.data, 'frames', n + '.h.f32'), os.path.join(a.out, n + '.h.bin'))
        img = display(D.read_exr(os.path.join(a.refs, n + '.exr')))
        Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(a.out, n + '.png'), optimize=True)
    with open(os.path.join(a.out, 'stills.json'), 'w') as f:
        json.dump(names, f)
    print('stills:', names)


if __name__ == '__main__':
    main()
