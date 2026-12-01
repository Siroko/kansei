"""The dragon: the low-poly the example draws, and the high-poly scan Cycles renders, aligned.

    python training/dragon.py --glb stanford_dragon_pbr.glb --ply dragon_recon/dragon_vrip.ply \
        --low assets/dragon_low.bin --high <dump>/meshes/dragon_high.bin

- The low-poly is the Sketchfab "Stanford Dragon PBR" by hackmans (CC BY 4.0, 19,332 triangles,
  the mesh Kansei's other examples load from `stanford_dragon_pbr.glb`): its geometry and normals
  in the glTF scene's frame, then centred on its bounding box and scaled so it is 2 long (x from
  -1 to 1): the example's unit dragon (`Shape::Dragon`), written to `--low` (it ships with the
  example).
- The high-poly is the Stanford 3D Scanning Repository's scan (`dragon_vrip.ply`, 871k triangles,
  Stanford Computer Graphics Laboratory; free for research, not for commercial use without their
  permission), which the low-poly was made from. It is fitted to the low-poly by a similarity
  transform: axes and scale from the bounding boxes, then iterative closest points (rotation,
  uniform scale, translation). Its area-weighted vertex normals, in the unit frame, go to
  `--high` for the reference renders only: it never ships.

Both files are `world.rs`'s mesh format (`NFM1`, counts, positions, normals, indices). The fit's
residual (the low-poly's vertices to the scan's surface, in the unit frame and as a share of the
dragon's length) is printed: how far the G-buffer's silhouette is from what Cycles renders.
"""
import argparse
import itertools
import json
import struct

import numpy as np
from scipy.spatial import cKDTree


def read_glb(path):
    """Positions and normals of the glb's mesh with every node's matrix applied, and indices."""
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    binary = b[20 + n + 8:]
    def accessor(i):
        a = j['accessors'][i]
        v = j['bufferViews'][a['bufferView']]
        comps = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a['componentType']]
        start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = v.get('byteStride', 0)
        count = a['count']
        item = np.dtype(dtype).itemsize * comps
        if stride and stride != item:
            raw = np.frombuffer(binary, np.uint8, count=stride * count, offset=start).reshape(count, stride)[:, :item]
            return raw.copy().view(dtype).reshape(count, comps)
        return np.frombuffer(binary, dtype, count=count * comps, offset=start).reshape(count, comps).copy()
    # the node chain down to the mesh
    m = np.eye(4)
    node = j['nodes'][j['scenes'][j['scene']]['nodes'][0]]
    while True:
        if 'matrix' in node:
            m = m @ np.array(node['matrix']).reshape(4, 4).T
        if 'mesh' in node:
            break
        node = j['nodes'][node['children'][0]]
    prim = j['meshes'][node['mesh']]['primitives'][0]
    pos = accessor(prim['attributes']['POSITION']).astype(np.float64)
    nor = accessor(prim['attributes']['NORMAL']).astype(np.float64)
    idx = accessor(prim['indices']).astype(np.uint32).reshape(-1, 3)
    pos = pos @ m[:3, :3].T + m[:3, 3]
    nor = nor @ np.linalg.inv(m[:3, :3])
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    return pos, nor, idx


def read_ply(path):
    """Vertices and triangles of an ASCII or binary little-endian PLY."""
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode('ascii').strip()
            header.append(line)
            if line == 'end_header':
                break
        nv = int(next(l for l in header if l.startswith('element vertex')).split()[-1])
        nf = int(next(l for l in header if l.startswith('element face')).split()[-1])
        if 'ascii' in header[1]:
            rest = f.read().decode('ascii').split('\n')
            verts = np.array([r.split()[:3] for r in rest[:nv]], np.float64)
            faces = np.array([r.split()[1:4] for r in rest[nv:nv + nf]], np.int64)
        else:
            raise SystemExit('binary PLY not handled')
    return verts, faces


def unit_frame(pos):
    """Centre on the bounding box and scale so x spans 2."""
    lo, hi = pos.min(0), pos.max(0)
    c = (lo + hi) / 2
    s = 2.0 / (hi[0] - lo[0])
    return c, s


def vertex_normals(pos, tris):
    n = np.zeros_like(pos)
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def write_mesh(path, pos, nor, tris):
    with open(path, 'wb') as f:
        f.write(b'NFM1')
        f.write(struct.pack('<II', len(pos), tris.size))
        f.write(pos.astype(np.float32).tobytes())
        f.write(nor.astype(np.float32).tobytes())
        f.write(tris.astype(np.uint32).tobytes())


def similarity(src, dst):
    """Rotation, scale, translation minimising |s R src + t - dst| (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    sign = np.eye(3)
    sign[2, 2] = np.sign(np.linalg.det(u @ vt))
    r = u @ sign @ vt
    s = np.trace(np.diag(d) @ sign) / (a ** 2).sum(1).mean()
    return r, s, md - s * r @ ms


def surface_samples(pos, tris, per=24, seed=0):
    """Points spread over the triangles (a dense stand-in for the surface)."""
    rng = np.random.default_rng(seed)
    u, v = rng.random((2, len(tris), per))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    a, b, c = (pos[tris[:, k]][:, None, :] for k in range(3))
    return (a + u[..., None] * (b - a) + v[..., None] * (c - a)).reshape(-1, 3)


def fit(high, low):
    """The similarity taking the scan onto the low-poly: the best of the bounding boxes' axis
    pairings and flips, refined by closest points."""
    hl, hh = high.min(0), high.max(0)
    ll, lh = low.min(0), low.max(0)
    sub = high[np.random.default_rng(0).choice(len(high), min(len(high), 60000), replace=False)]
    tree_low = cKDTree(low)
    best = None
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((1, -1), repeat=3):
            r = np.zeros((3, 3))
            for i, p in enumerate(perm):
                r[i, p] = flips[i]
            if np.linalg.det(r) < 0:
                continue
            s = np.mean((lh - ll) / np.maximum(np.abs(r @ (hh - hl)), 1e-9))
            t = (ll + lh) / 2 - s * r @ ((hl + hh) / 2)
            err = tree_low.query(s * sub @ r.T + t)[0].mean()
            if best is None or err < best[0]:
                best = (err, r, s, t)
    _, r, s, t = best
    for _ in range(40):
        moved = s * sub @ r.T + t
        _, i = tree_low.query(moved)
        r2, s2, t2 = similarity(moved, low[i])
        r, s, t = r2 @ r, s2 * s, s2 * r2 @ t + t2
    return r, s, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glb', required=True)
    ap.add_argument('--ply', required=True)
    ap.add_argument('--low', required=True)
    ap.add_argument('--high')
    a = ap.parse_args()
    lp, ln, lt = read_glb(a.glb)
    c, s = unit_frame(lp)
    lu = (lp - c) * s
    write_mesh(a.low, lu, ln, lt)
    print(f'low: {len(lu)} vertices, {len(lt)} triangles, extent {lu.min(0).round(3)} to {lu.max(0).round(3)}')
    if not a.high:
        return
    hp, ht = read_ply(a.ply)
    dense_low = surface_samples(lp, lt)
    r, k, t = fit(hp, dense_low)
    hu = ((k * hp @ r.T + t) - c) * s
    hn = vertex_normals(hu, ht)
    write_mesh(a.high, hu, hn, ht)
    # the residual both ways: the low-poly's surface to the scan's (its 437k vertices are dense),
    # and the scan's vertices to the low-poly's surface
    d_low = cKDTree(hu).query(surface_samples(lu, lt, 4))[0]
    d_high = cKDTree(surface_samples(lu, lt)).query(hu)[0]
    print(f'high: {len(hu)} vertices, {len(ht)} triangles, extent {hu.min(0).round(3)} to {hu.max(0).round(3)}')
    print(f'fit (unit frame, dragon 2 long): low->scan mean {d_low.mean():.4f} p99 {np.percentile(d_low, 99):.4f} max {d_low.max():.4f}; '
          f'scan->low mean {d_high.mean():.4f} p99 {np.percentile(d_high, 99):.4f} max {d_high.max():.4f}')


if __name__ == '__main__':
    main()
