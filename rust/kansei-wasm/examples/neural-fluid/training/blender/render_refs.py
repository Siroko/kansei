"""Reference renders of dumped frames in Blender Cycles (the network's targets).

Builds each frame from its JSON (written by `native --dump` or `native --sequence`) and the
meshes the dump exported, so Cycles sees exactly Kansei's triangles, camera and light:

- the pool's tiles (the same procedural grout as the input shader), the deck, clay: diffuse;
- metal: Principled, metallic 1, its colour as F0, its roughness;
- glass: Glass BSDF, index 1.5, its tint; the water: Glass BSDF, index 1.333, its surface the
  frame's height field with Kansei's normals; the water's triangles inside a glass body are cut
  away (water does not fill a solid glass ball);
- the light: a sphere light of the frame's radius (not seen directly by the camera);
- the sky: a fixed gradient (zenith, horizon, ground).

Caustics: refractive casters (water, glass) cast shadow caustics by manifold next event
estimation (MNEE) onto every diffuse receiver; reflective and refractive caustics are also path
traced. Each frame is written as a half-float EXR (linear radiance, Cycles' units), denoised with
OIDN on the albedo and normal passes, plus the Position pass with `--position`.

blender -b --factory-startup -P render_refs.py -- --data <dump dir> --out <dir>
    [--shard K --shards N] [--samples 1024] [--names a,b,...] [--position] [--limit N]
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from nf import constants as K  # noqa: E402


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='dump folder (frames/, meshes/)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--samples', type=int, default=1024)
    ap.add_argument('--threshold', type=float, default=0.004)
    ap.add_argument('--names', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--position', action='store_true', help='also write the Position pass (registration check)')
    ap.add_argument('--no-mnee', action='store_true')
    return ap.parse_args(argv)


def read_mesh(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'NFM1'
        nv, ni = np.frombuffer(f.read(8), np.uint32)
        pos = np.frombuffer(f.read(int(nv) * 12), np.float32).reshape(-1, 3)
        nor = np.frombuffer(f.read(int(nv) * 12), np.float32).reshape(-1, 3)
        idx = np.frombuffer(f.read(int(ni) * 4), np.uint32).reshape(-1, 3)
    return pos.copy(), nor.copy(), idx.copy()


def make_mesh(name, pos, nor, tris):
    """A Blender mesh of triangles with per-vertex custom normals (smooth shading)."""
    me = bpy.data.meshes.new(name)
    nv, nt = len(pos), len(tris)
    me.vertices.add(nv)
    me.vertices.foreach_set('co', pos.astype(np.float32).ravel())
    me.loops.add(nt * 3)
    me.loops.foreach_set('vertex_index', tris.astype(np.int32).ravel())
    me.polygons.add(nt)
    me.polygons.foreach_set('loop_start', np.arange(0, nt * 3, 3, dtype=np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(nt, dtype=bool))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    n = nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-8)
    me.normals_split_custom_set_from_vertices([tuple(v) for v in n])
    return me


def link(name, me, root, matrix=None):
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = root
    if matrix is not None:
        ob.matrix_parent_inverse.identity()
        ob.matrix_basis = matrix
    return ob


def mat4(cols):
    """A Blender Matrix from a column-major 4x4 (glam's to_cols_array)."""
    from mathutils import Matrix
    m = np.array(cols, dtype=np.float64).reshape(4, 4).T
    return Matrix([list(r) for r in m])


def caustics(ob, caster=False, receiver=False):
    for target in (ob, getattr(ob, 'cycles', None)):
        if target is None:
            continue
        if hasattr(target, 'is_caustics_caster'):
            target.is_caustics_caster = caster
        if hasattr(target, 'is_caustics_receiver'):
            target.is_caustics_receiver = receiver


def diffuse_material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    d = nt.nodes.new('ShaderNodeBsdfDiffuse')
    d.inputs['Color'].default_value = (*color, 1.0)
    nt.links.new(d.outputs[0], out.inputs['Surface'])
    return m


def tile_material():
    """The pool's tiles: grout every TILE m on the face's plane, from object (Kansei world)
    coordinates, as the input shader's `tiles` draws them."""
    m = bpy.data.materials.new('Tiles')
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new('ShaderNodeOutputMaterial')
    bsdf = N.new('ShaderNodeBsdfDiffuse')
    L.new(bsdf.outputs[0], out.inputs['Surface'])
    tc = N.new('ShaderNodeTexCoord')
    geo = N.new('ShaderNodeNewGeometry')
    vt = N.new('ShaderNodeVectorTransform')
    vt.vector_type = 'NORMAL'
    vt.convert_from = 'WORLD'
    vt.convert_to = 'OBJECT'
    L.new(geo.outputs['Normal'], vt.inputs[0])
    p = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Object'], p.inputs[0])
    n = N.new('ShaderNodeSeparateXYZ')
    L.new(vt.outputs[0], n.inputs[0])

    def math(op, a, b=None, c=None):
        node = N.new('ShaderNodeMath')
        node.operation = op
        for k, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                node.inputs[k].default_value = v
            else:
                L.new(v, node.inputs[k])
        return node.outputs[0]

    ax, ay, az = (math('ABSOLUTE', n.outputs[k]) for k in range(3))
    # which plane: x-wall (ax > ay and ax >= az), z-wall (az > ay and az > ax), else floor
    xwall = math('MULTIPLY', math('GREATER_THAN', ax, ay), math('SUBTRACT', 1.0, math('LESS_THAN', ax, az)))
    zwall = math('MULTIPLY', math('MULTIPLY', math('GREATER_THAN', az, ay), math('GREATER_THAN', az, ax)), math('SUBTRACT', 1.0, xwall))
    floor = math('SUBTRACT', math('SUBTRACT', 1.0, xwall), zwall)
    px, py, pz = p.outputs[0], p.outputs[1], p.outputs[2]
    # u: x on the floor and z-walls, z on x-walls; v: z on the floor, y on the walls
    u = math('ADD', math('MULTIPLY', px, math('ADD', floor, zwall)), math('MULTIPLY', pz, xwall))
    v = math('ADD', math('MULTIPLY', pz, floor), math('MULTIPLY', py, math('ADD', xwall, zwall)))

    def grout(c):
        q = math('ADD', math('DIVIDE', c, K.TILE), 0.5)
        f = math('SUBTRACT', q, math('FLOOR', q))
        d = math('MULTIPLY', math('ABSOLUTE', math('SUBTRACT', f, 0.5)), K.TILE)
        return math('LESS_THAN', d, K.GROUT)

    line = math('MAXIMUM', grout(u), grout(v))
    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    L.new(line, mix.inputs['Factor'])
    mix.inputs['A'].default_value = (*K.TILE_COLOR, 1.0)
    mix.inputs['B'].default_value = (*K.GROUT_COLOR, 1.0)
    L.new(mix.outputs['Result'], bsdf.inputs['Color'])
    return m


def metal_material(name, color, roughness):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Metallic'].default_value = 1.0
    b.inputs['Roughness'].default_value = roughness
    return m


def glass_material(name, color, ior):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    g = nt.nodes.new('ShaderNodeBsdfGlass')
    g.inputs['Color'].default_value = (*color, 1.0)
    g.inputs['Roughness'].default_value = 0.0
    g.inputs['IOR'].default_value = ior
    nt.links.new(g.outputs[0], out.inputs['Surface'])
    return m


def sky_world():
    w = bpy.data.worlds.new('Sky')
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new('ShaderNodeOutputWorld')
    bg = N.new('ShaderNodeBackground')
    L.new(bg.outputs[0], out.inputs['Surface'])
    tc = N.new('ShaderNodeTexCoord')
    sep = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Generated'], sep.inputs[0])
    ramp = N.new('ShaderNodeValToRGB')
    # elevation (Blender z) from -1 to 1 onto the ramp's 0..1
    mr = N.new('ShaderNodeMapRange')
    mr.inputs['From Min'].default_value = -1.0
    mr.inputs['From Max'].default_value = 1.0
    L.new(sep.outputs[2], mr.inputs['Value'])
    L.new(mr.outputs['Result'], ramp.inputs['Fac'])
    els = ramp.color_ramp.elements
    els[0].position = 0.0
    els[0].color = (*K.SKY_GROUND, 1.0)
    els[1].position = 1.0
    els[1].color = (*K.SKY_ZENITH, 1.0)
    e = els.new(0.5)
    e.color = (*K.SKY_HORIZON, 1.0)
    e2 = els.new(0.47)
    e2.color = (*K.SKY_GROUND, 1.0)
    L.new(ramp.outputs['Color'], bg.inputs['Color'])
    bg.inputs['Strength'].default_value = 1.0
    try:
        w.cycles.is_caustics_light = False
    except AttributeError:
        pass
    return w


def setup(a, first):
    sc = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for kind in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                break
        except TypeError:
            continue
    cy = sc.cycles
    cy.device = 'GPU'
    cy.samples = a.samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = a.threshold
    cy.adaptive_min_samples = 64
    cy.use_denoising = True
    cy.denoiser = 'OPENIMAGEDENOISE'
    cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    cy.denoising_prefilter = 'ACCURATE'
    try:
        cy.denoising_use_gpu = True
    except AttributeError:
        pass
    cy.max_bounces = 24
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 8
    cy.transmission_bounces = 16
    cy.transparent_max_bounces = 8
    cy.caustics_reflective = True
    cy.caustics_refractive = True
    cy.blur_glossy = 0.0
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 40.0
    cy.seed = 0
    sc.render.resolution_x = first['width']
    sc.render.resolution_y = first['height']
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.filter_size = 1.0
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    fmt = sc.render.image_settings
    if a.position:
        # Blender 5 picks a multilayer EXR by its media type
        if hasattr(fmt, 'media_type'):
            fmt.media_type = 'MULTI_LAYER_IMAGE'
        fmt.file_format = 'OPEN_EXR_MULTILAYER'
    else:
        if hasattr(fmt, 'media_type'):
            fmt.media_type = 'IMAGE'
        fmt.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.image_settings.color_depth = '16' if not a.position else '32'
    sc.render.image_settings.exr_codec = 'ZIP'
    vl = sc.view_layers[0]
    vl.use_pass_position = a.position
    sc.world = sky_world()

    # Kansei's world (y up) under a root turned onto Blender's (z up)
    root = bpy.data.objects.new('Kansei', None)
    sc.collection.objects.link(root)
    root.rotation_euler = (math.pi / 2, 0.0, 0.0)
    meshes = {}
    for name in ('pool', 'deck', 'sphere', 'box', 'torus', 'cylinder', 'water'):
        meshes[name] = read_mesh(os.path.join(a.data, 'meshes', f'{name}.bin'))
    pool = link('Pool', make_mesh('pool', *meshes['pool']), root)
    pool.data.materials.append(tile_material())
    deck = link('Deck', make_mesh('deck', *meshes['deck']), root)
    deck.data.materials.append(diffuse_material('Deck', K.DECK_COLOR))
    for ob in (pool, deck):
        caustics(ob, receiver=not a.no_mnee)
    shapes = {s: make_mesh(s, *meshes[s]) for s in ('sphere', 'box', 'torus', 'cylinder')}
    for me in shapes.values():
        me.materials.append(None)
    cam_data = bpy.data.cameras.new('Camera')
    cam = bpy.data.objects.new('Camera', cam_data)
    sc.collection.objects.link(cam)
    cam.parent = root
    sc.camera = cam
    light_data = bpy.data.lights.new('Light', 'POINT')
    light_data.energy = K.LIGHT_POWER
    light_data.color = (1.0, 1.0, 1.0)
    try:
        light_data.cycles.is_caustics_light = not a.no_mnee
    except AttributeError:
        pass
    light = bpy.data.objects.new('Light', light_data)
    sc.collection.objects.link(light)
    light.parent = root
    light.visible_camera = False
    water_mat = glass_material('Water', K.WATER_TINT, K.WATER_IOR)
    return dict(root=root, shapes=shapes, cam=cam, light=light, water_mat=water_mat, water_tris=meshes['water'][2])


def inside(shape, local):
    """Points (n, 3) in a unit shape's local space: inside it?"""
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    if shape == 'sphere':
        return x * x + y * y + z * z < 1.0
    if shape == 'box':
        return (np.abs(x) < 0.5) & (np.abs(y) < 0.5) & (np.abs(z) < 0.5)
    if shape == 'cylinder':
        return (x * x + z * z < 1.0) & (np.abs(y) < 0.5)
    if shape == 'torus':
        r = np.sqrt(x * x + z * z) - 1.0
        return r * r + y * y < K.TORUS_TUBE ** 2
    return np.zeros(len(local), bool)


def water_surface(rec, heights, tris, bodies):
    nx, nz = rec['grid']
    hx, hz = rec['pool_half']
    h = heights.reshape(nz, nx)
    xs = np.linspace(-hx, hx, nx, dtype=np.float32)
    zs = np.linspace(-hz, hz, nz, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    pos = np.stack([X, h, Z], -1).reshape(-1, 3)
    cell = 2 * hx / (nx - 1)
    # the normals as the GPU writes them: central differences, one-sided at the walls
    hp = np.pad(h, 1, mode='edge')
    ii = np.arange(nx)
    jj = np.arange(nz)
    wx = (np.minimum(ii + 1, nx - 1) - np.maximum(ii - 1, 0)).astype(np.float32) * cell
    wz = (np.minimum(jj + 1, nz - 1) - np.maximum(jj - 1, 0)).astype(np.float32) * cell
    dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / wx[None, :]
    dz = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / wz[:, None]
    nor = np.stack([-dx, np.ones_like(dx), -dz], -1).reshape(-1, 3)
    keep = np.ones(len(tris), bool)
    for b in bodies:
        if b['finish'] != 'glass':
            continue
        m = np.array(b['matrix']).reshape(4, 4).T
        inv = np.linalg.inv(m)
        local = (inv[:3, :3] @ pos.T).T + inv[:3, 3]
        ins = inside(b['shape'], local)
        keep &= ~ins[tris].any(1)
    return pos, nor, tris[keep]


def render_frame(a, ctx, rec, frames_dir, out_path):
    from mathutils import Matrix
    sc = bpy.context.scene
    # bodies and the water: made for this frame, removed after
    made_obs, made_mats, made_meshes = [], [], []
    body_matrices = []
    for k, b in enumerate(rec['frame']['bodies']):
        from_scene = body_matrix(b)
        ob = link(f'Body{k}', ctx['shapes'][b['shape']], ctx['root'], mat4(from_scene.T.ravel()))
        if b['finish'] == 'clay':
            mat = diffuse_material(f'Clay{k}', b['color'])
            caustics(ob, receiver=not a.no_mnee)
        elif b['finish'] == 'metal':
            mat = metal_material(f'Metal{k}', b['color'], max(b['roughness'], 0.0))
            caustics(ob, receiver=False)
        else:
            mat = glass_material(f'Glass{k}', b['color'], K.GLASS_IOR)
            caustics(ob, caster=not a.no_mnee)
        # the shape's mesh is shared: the material goes on the object's slot
        ob.material_slots[0].link = 'OBJECT'
        ob.material_slots[0].material = mat
        made_obs.append(ob)
        made_mats.append(mat)
        body_matrices.append(dict(shape=b['shape'], finish=b['finish'], matrix=from_scene.T.ravel().tolist()))
    heights = np.fromfile(os.path.join(frames_dir, rec['name'] + '.h.f32'), np.float32)
    pos, nor, tris = water_surface(rec, heights, ctx['water_tris'], body_matrices)
    wme = make_mesh('water', pos, nor, tris)
    wme.materials.append(ctx['water_mat'])
    water = link('Water', wme, ctx['root'])
    caustics(water, caster=not a.no_mnee)
    made_obs.append(water)
    made_meshes.append(wme)

    cam = ctx['cam']
    cam.matrix_parent_inverse.identity()
    cam.matrix_basis = mat4(rec['camera_matrix'])
    cam.data.sensor_fit = 'VERTICAL'
    cam.data.angle_y = math.radians(rec['fov_y'])
    cam.data.clip_start = rec['near']
    cam.data.clip_end = rec['far']
    L = rec['frame']['light']
    ctx['light'].matrix_parent_inverse.identity()
    ctx['light'].matrix_basis = Matrix.Translation(L['position'])
    ctx['light'].data.shadow_soft_size = L['radius']

    sc.render.filepath = out_path
    bpy.ops.render.render(write_still=True)

    for ob in made_obs:
        bpy.data.objects.remove(ob, do_unlink=True)
    for m in made_mats:
        bpy.data.materials.remove(m)
    for me in made_meshes:
        bpy.data.meshes.remove(me)


def body_matrix(b):
    """World from local as Kansei's Object3D builds it: T · Rz · Ry · Rx · S (row-major numpy)."""
    px, py, pz = b['position']
    rx, ry, rz = b['rotation']
    sx, sy, sz = b['scale']
    T = np.eye(4)
    T[:3, 3] = (px, py, pz)
    cx, sxn = math.cos(rx), math.sin(rx)
    cyy, syn = math.cos(ry), math.sin(ry)
    cz, szn = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0, 0], [0, cx, -sxn, 0], [0, sxn, cx, 0], [0, 0, 0, 1]])
    Ry = np.array([[cyy, 0, syn, 0], [0, 1, 0, 0], [-syn, 0, cyy, 0], [0, 0, 0, 1]])
    Rz = np.array([[cz, -szn, 0, 0], [szn, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    S = np.diag([sx, sy, sz, 1.0])
    return T @ Rz @ Ry @ Rx @ S


def main():
    a = args()
    # absolute: Blender reads a relative output path against the blend file's folder
    a.data, a.out = os.path.abspath(a.data), os.path.abspath(a.out)
    frames_dir = os.path.join(a.data, 'frames')
    names = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(frames_dir, '*.json')))
    if a.names:
        wanted = set(a.names.split(','))
        names = [n for n in names if n in wanted]
    names = [n for i, n in enumerate(names) if i % a.shards == a.shard]
    os.makedirs(a.out, exist_ok=True)
    todo = [n for n in names if not os.path.exists(os.path.join(a.out, n + '.exr'))]
    if a.limit:
        todo = todo[:a.limit]
    print(f'shard {a.shard}/{a.shards}: {len(todo)} of {len(names)} frames to render', flush=True)
    if not todo:
        return
    first = json.load(open(os.path.join(frames_dir, todo[0] + '.json')))
    ctx = setup(a, first)
    t0 = time.time()
    for i, n in enumerate(todo):
        rec = json.load(open(os.path.join(frames_dir, n + '.json')))
        tmp = os.path.join(a.out, n + '.tmp.exr')
        t = time.time()
        render_frame(a, ctx, rec, frames_dir, tmp)
        os.replace(tmp, os.path.join(a.out, n + '.exr'))
        print(f'{n} {time.time() - t:.1f}s ({i + 1}/{len(todo)}, {(time.time() - t0) / (i + 1):.1f}s avg)', flush=True)


if __name__ == '__main__':
    main()
