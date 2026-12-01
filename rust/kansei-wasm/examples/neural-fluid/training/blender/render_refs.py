"""Reference renders of dumped frames in Blender Cycles (the network's targets).

Builds each frame from its JSON (written by `native --dump` or `native --sequence`) and the
meshes the dump exported, so Cycles sees exactly Kansei's triangles, camera and light:

- the pool's mosaic (a node group drawing the input shader's pattern), the basin's rim, clay and
  stone: diffuse; Sponza (its parts as Kansei loaded them): diffuse, its base colour textures,
  the plants' alpha masks cut out;
- metal: Principled, metallic 1, its colour as F0, its roughness;
- glass and ice: Glass BSDF of the body's index, tint and roughness (frosted above 0); the water:
  Glass BSDF, index 1.333, its surface the frame's height field with Kansei's normals; the
  water's triangles inside a glass body are cut away (water does not fill a solid glass ball);
- the key light: a warm sphere light of the frame's radius (not seen directly by the camera),
  its power growing with the square of its distance so the scene's irradiance stays the same;
- the environment: a sunset sky (an HDR image, `nf/constants.py`) lighting the scene and seen in
  reflections; camera rays see it averaged round the horizon (each elevation's mean colour), a
  smooth sky the network can draw.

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

SHAPES = ('sphere', 'box', 'torus', 'cylinder', 'capsule', 'crystal', 'cluster', 'gem', 'chunk', 'knot', 'dragon')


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
    ap.add_argument('--scale', type=float, default=1.0, help='render at this multiple of the frame\'s size (stills)')
    ap.add_argument('--assets', default='', help='folder with the HDR image (default: <data>/../../assets)')
    ap.add_argument('--sponza', default='', help="Sponza's textures' folder (default: the dump's sponza.json)")
    ap.add_argument('--skip-sponza', action='store_true', help='leave Sponza out (a check)')
    ap.add_argument('--skip', default='', help='checks: leave out "bodies" and/or "water" (comma separated)')
    return ap.parse_args(argv)


def read_mesh(path, uvs=False):
    """A mesh written by `world::export_meshes` (`NFM1`, or `NFM2` with uvs)."""
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic in (b'NFM1', b'NFM2')
        nv, ni = (int(v) for v in np.frombuffer(f.read(8), np.uint32))
        pos = np.frombuffer(f.read(nv * 12), np.float32).reshape(-1, 3)
        nor = np.frombuffer(f.read(nv * 12), np.float32).reshape(-1, 3)
        uv = np.frombuffer(f.read(nv * 8), np.float32).reshape(-1, 2) if magic == b'NFM2' else None
        idx = np.frombuffer(f.read(ni * 4), np.uint32).reshape(-1, 3)
    if uvs:
        return pos.copy(), nor.copy(), idx.copy(), None if uv is None else uv.copy()
    return pos.copy(), nor.copy(), idx.copy()


def make_mesh(name, pos, nor, tris, uv=None):
    """A Blender mesh of triangles with per-vertex custom normals (smooth shading) and, given
    them, uvs (glTF's, top-left origin: flipped to Blender's)."""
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
    if uv is not None:
        layer = me.uv_layers.new(name='UVMap')
        per_loop = uv[tris.ravel()].copy()
        per_loop[:, 1] = 1.0 - per_loop[:, 1]
        layer.data.foreach_set('uv', per_loop.astype(np.float32).ravel())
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


class Nodes:
    """Helpers for building shader math out of nodes."""

    def __init__(self, tree):
        self.N, self.L = tree.nodes, tree.links

    def math(self, op, a, b=None, c=None):
        node = self.N.new('ShaderNodeMath')
        node.operation = op
        for k, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                node.inputs[k].default_value = v
            else:
                self.L.new(v, node.inputs[k])
        return node.outputs[0]

    def fract(self, x):
        return self.math('SUBTRACT', x, self.math('FLOOR', x))

    def mix_color(self, factor, a, b):
        mix = self.N.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        self.L.new(factor, mix.inputs['Factor'])
        for name, v in (('A', a), ('B', b)):
            if isinstance(v, tuple):
                mix.inputs[name].default_value = (*v, 1.0)
            else:
                self.L.new(v, mix.inputs[name])
        return mix.outputs['Result']

    def scale_color(self, color, k):
        """A constant colour times a scalar socket, as a colour socket."""
        comb = self.N.new('ShaderNodeCombineXYZ')
        for i in range(3):
            self.L.new(self.math('MULTIPLY', k, color[i]), comb.inputs[i])
        return comb.outputs[0]


def object_coordinates(n):
    """Object (Kansei world, for the set pieces) position and normal, split into x, y, z."""
    tc = n.N.new('ShaderNodeTexCoord')
    geo = n.N.new('ShaderNodeNewGeometry')
    vt = n.N.new('ShaderNodeVectorTransform')
    vt.vector_type = 'NORMAL'
    vt.convert_from = 'WORLD'
    vt.convert_to = 'OBJECT'
    n.L.new(geo.outputs['Normal'], vt.inputs[0])
    p = n.N.new('ShaderNodeSeparateXYZ')
    n.L.new(tc.outputs['Object'], p.inputs[0])
    nn = n.N.new('ShaderNodeSeparateXYZ')
    n.L.new(vt.outputs[0], nn.inputs[0])
    return p.outputs, nn.outputs


def diffuse_from(tree, color_socket):
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    bsdf = tree.nodes.new('ShaderNodeBsdfDiffuse')
    tree.links.new(color_socket, bsdf.inputs['Color'])
    tree.links.new(bsdf.outputs[0], out.inputs['Surface'])


def stone_material():
    """The basin's stone, as `world.rs`'s `stone` draws it: blocks in a running bond on the face's
    plane, every other course shifted half a block, each block's shade varied by its course and
    place in it."""
    m = bpy.data.materials.new('Stone')
    m.use_nodes = True
    m.node_tree.nodes.clear()
    n = Nodes(m.node_tree)
    p, nn = object_coordinates(n)
    ax, ay, az = (n.math('ABSOLUTE', nn[k]) for k in range(3))
    xwall = n.math('MULTIPLY', n.math('GREATER_THAN', ax, ay), n.math('SUBTRACT', 1.0, n.math('LESS_THAN', ax, az)))
    zwall = n.math('MULTIPLY', n.math('MULTIPLY', n.math('GREATER_THAN', az, ay), n.math('GREATER_THAN', az, ax)), n.math('SUBTRACT', 1.0, xwall))
    floor = n.math('SUBTRACT', n.math('SUBTRACT', 1.0, xwall), zwall)
    px, py, pz = p[0], p[1], p[2]
    u = n.math('ADD', n.math('MULTIPLY', px, n.math('ADD', floor, zwall)), n.math('MULTIPLY', pz, xwall))
    v = n.math('ADD', n.math('MULTIPLY', pz, floor), n.math('MULTIPLY', py, n.math('ADD', xwall, zwall)))
    w, h = K.STONE
    row = n.math('FLOOR', n.math('DIVIDE', v, h))
    odd = n.math('SUBTRACT', row, n.math('MULTIPLY', 2.0, n.math('FLOOR', n.math('MULTIPLY', row, 0.5))))
    x = n.math('ADD', u, n.math('MULTIPLY', odd, 0.5 * w))
    col = n.math('FLOOR', n.math('DIVIDE', x, w))
    dx = n.math('MULTIPLY', n.math('ABSOLUTE', n.math('SUBTRACT', n.fract(n.math('ADD', n.math('DIVIDE', x, w), 0.5)), 0.5)), w)
    dz = n.math('MULTIPLY', n.math('ABSOLUTE', n.math('SUBTRACT', n.fract(n.math('ADD', n.math('DIVIDE', v, h), 0.5)), 0.5)), h)
    joint = n.math('MAXIMUM', n.math('LESS_THAN', dx, K.STONE_JOINT), n.math('LESS_THAN', dz, K.STONE_JOINT))
    wave = n.math('MULTIPLY', n.math('SINE', n.math('ADD', n.math('MULTIPLY', col, 1.7), n.math('MULTIPLY', row, 2.9))),
                  n.math('COSINE', n.math('SUBTRACT', n.math('MULTIPLY', col, 0.9), n.math('MULTIPLY', row, 1.3))))
    shade = n.math('ADD', 1.0, n.math('MULTIPLY', wave, K.STONE_VARIATION))
    color = n.mix_color(joint, n.scale_color(K.STONE_COLOR, shade), K.JOINT_COLOR)
    diffuse_from(m.node_tree, color)
    return m


def textured_material(name, image_path, base_color, alpha_cutoff):
    """Sponza's surfaces, as the input material draws them: diffuse, albedo the base colour times
    the texture; an alpha-masked texture is a hole where its alpha is under the cut-off."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new('ShaderNodeOutputMaterial')
    diffuse = N.new('ShaderNodeBsdfDiffuse')
    tex = N.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(image_path, check_existing=True)
    tex.interpolation = 'Linear'
    mul = N.new('ShaderNodeMix')
    mul.data_type = 'RGBA'
    mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    L.new(tex.outputs['Color'], mul.inputs['A'])
    mul.inputs['B'].default_value = (*base_color[:3], 1.0)
    L.new(mul.outputs['Result'], diffuse.inputs['Color'])
    if alpha_cutoff is not None:
        n = Nodes(nt)
        opaque = n.math('GREATER_THAN', tex.outputs['Alpha'], alpha_cutoff - 1e-6)
        hole = N.new('ShaderNodeBsdfTransparent')
        mix = N.new('ShaderNodeMixShader')
        L.new(opaque, mix.inputs['Fac'])
        L.new(hole.outputs[0], mix.inputs[1])
        L.new(diffuse.outputs[0], mix.inputs[2])
        L.new(mix.outputs[0], out.inputs['Surface'])
    else:
        L.new(diffuse.outputs[0], out.inputs['Surface'])
    return m


def mosaic_material():
    """The pool's mosaic, as `world.rs`'s `mosaic` draws it: grout every MOSAIC m on the face's
    plane, each tile's shade varied by its cell."""
    m = bpy.data.materials.new('Mosaic')
    m.use_nodes = True
    m.node_tree.nodes.clear()
    n = Nodes(m.node_tree)
    p, nn = object_coordinates(n)
    ax, ay, az = (n.math('ABSOLUTE', nn[k]) for k in range(3))
    xwall = n.math('MULTIPLY', n.math('GREATER_THAN', ax, ay), n.math('SUBTRACT', 1.0, n.math('LESS_THAN', ax, az)))
    zwall = n.math('MULTIPLY', n.math('MULTIPLY', n.math('GREATER_THAN', az, ay), n.math('GREATER_THAN', az, ax)), n.math('SUBTRACT', 1.0, xwall))
    floor = n.math('SUBTRACT', n.math('SUBTRACT', 1.0, xwall), zwall)
    px, py, pz = p[0], p[1], p[2]
    u = n.math('ADD', n.math('MULTIPLY', px, n.math('ADD', floor, zwall)), n.math('MULTIPLY', pz, xwall))
    v = n.math('ADD', n.math('MULTIPLY', pz, floor), n.math('MULTIPLY', py, n.math('ADD', xwall, zwall)))
    qu, qv = n.math('DIVIDE', u, K.MOSAIC), n.math('DIVIDE', v, K.MOSAIC)

    def grout(q):
        d = n.math('MULTIPLY', n.math('ABSOLUTE', n.math('SUBTRACT', n.fract(n.math('ADD', q, 0.5)), 0.5)), K.MOSAIC)
        return n.math('LESS_THAN', d, K.MOSAIC_GROUT)

    cu, cv = n.math('FLOOR', qu), n.math('FLOOR', qv)
    wave = n.math('MULTIPLY', n.math('SINE', n.math('ADD', n.math('MULTIPLY', cu, 2.1), n.math('MULTIPLY', cv, 1.3))),
                  n.math('COSINE', n.math('SUBTRACT', n.math('MULTIPLY', cu, 0.7), n.math('MULTIPLY', cv, 1.9))))
    shade = n.math('ADD', 1.0, n.math('MULTIPLY', wave, K.TILE_VARIATION))
    color = n.mix_color(n.math('MAXIMUM', grout(qu), grout(qv)), n.scale_color(K.TILE_COLOR, shade), K.GROUT_COLOR)
    diffuse_from(m.node_tree, color)
    return m


def metal_material(name, color, roughness):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*color, 1.0)
    b.inputs['Metallic'].default_value = 1.0
    b.inputs['Roughness'].default_value = roughness
    return m


def glass_material(name, color, ior, roughness=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    g = nt.nodes.new('ShaderNodeBsdfGlass')
    if roughness > 0.0:
        g.distribution = 'MULTI_GGX'
    g.inputs['Color'].default_value = (*color, 1.0)
    g.inputs['Roughness'].default_value = roughness
    g.inputs['IOR'].default_value = ior
    nt.links.new(g.outputs[0], out.inputs['Surface'])
    return m


def hdri_world(path):
    """The HDR environment lighting the scene and seen in reflections; camera rays see each
    elevation's mean colour of it instead (a smooth sky)."""
    w = bpy.data.worlds.new('Sky')
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new('ShaderNodeOutputWorld')
    env = N.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(path)
    img = env.image
    wpx, hpx = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(hpx, wpx, 4)
    rows = px[..., :3].mean(1)                         # bottom row first, as Blender stores it
    grad = bpy.data.images.new('SkyGradient', 2, hpx, alpha=False, float_buffer=True)
    g = np.ones((hpx, 2, 4), np.float32)
    g[:, :, :3] = rows[:, None, :]
    grad.pixels[:] = g.ravel()
    grad.pack()
    tc = N.new('ShaderNodeTexCoord')
    sep = N.new('ShaderNodeSeparateXYZ')
    L.new(tc.outputs['Generated'], sep.inputs[0])
    n = Nodes(nt)
    # elevation of the direction onto the gradient's rows: asin(z) / pi + 0.5
    v = n.math('ADD', n.math('DIVIDE', n.math('ARCSINE', n.math('MINIMUM', n.math('MAXIMUM', sep.outputs[2], -1.0), 1.0)), math.pi), 0.5)
    uv = N.new('ShaderNodeCombineXYZ')
    uv.inputs[0].default_value = 0.5
    L.new(v, uv.inputs[1])
    gtex = N.new('ShaderNodeTexImage')
    gtex.image = grad
    gtex.extension = 'EXTEND'
    gtex.interpolation = 'Linear'
    L.new(uv.outputs[0], gtex.inputs['Vector'])
    lp = N.new('ShaderNodeLightPath')
    mix = N.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    L.new(lp.outputs['Is Camera Ray'], mix.inputs['Factor'])
    L.new(env.outputs['Color'], mix.inputs['A'])
    L.new(gtex.outputs['Color'], mix.inputs['B'])
    bg = N.new('ShaderNodeBackground')
    bg.inputs['Strength'].default_value = K.HDRI_STRENGTH
    L.new(mix.outputs['Result'], bg.inputs['Color'])
    L.new(bg.outputs[0], out.inputs['Surface'])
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
    cy.max_bounces = 32
    cy.diffuse_bounces = 8
    cy.glossy_bounces = 8
    cy.transmission_bounces = 16
    cy.transparent_max_bounces = 8
    # (the bounce limits are high so the sunlit floor and drapes light the arcades visibly)
    cy.caustics_reflective = True
    cy.caustics_refractive = True
    cy.blur_glossy = 0.0
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 40.0
    cy.seed = 0
    sc.render.resolution_x = int(round(first['width'] * a.scale))
    sc.render.resolution_y = int(round(first['height'] * a.scale))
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
    vl.use_pass_normal = a.position
    assets = a.assets or os.path.join(os.path.dirname(os.path.dirname(a.data)), 'assets')
    sc.world = hdri_world(os.path.join(assets, K.HDRI))

    # Kansei's world (y up) under a root turned onto Blender's (z up)
    root = bpy.data.objects.new('Kansei', None)
    sc.collection.objects.link(root)
    root.rotation_euler = (math.pi / 2, 0.0, 0.0)
    pieces = (('pool', mosaic_material()), ('coping', stone_material()))
    meshes = {name: read_mesh(os.path.join(a.data, 'meshes', f'{name}.bin')) for name in SHAPES + ('water',) + tuple(p[0] for p in pieces)}
    for name, material in pieces:
        ob = link(name.title(), make_mesh(name, *meshes[name]), root)
        ob.data.materials.append(material)
        caustics(ob, receiver=not a.no_mnee)
    # Sponza, part by part as Kansei loaded it, or the plain floor without it
    sponza_json = os.path.join(a.data, 'meshes', 'sponza.json')
    if os.path.exists(sponza_json) and not a.skip_sponza:
        sp = json.load(open(sponza_json))
        texture_dir = a.sponza or sp['texture_dir']
        for k, part in enumerate(sp['parts']):
            pos, nor, tris, uv = read_mesh(os.path.join(a.data, 'meshes', part['file']), uvs=True)
            ob = link(f'Sponza{k}', make_mesh(f'sponza{k}', pos, nor, tris, uv), root)
            if part['texture']:
                mat = textured_material(f'Sponza{k}', os.path.join(texture_dir, part['texture']), part['base_color'], part['alpha_cutoff'])
            else:
                mat = diffuse_material(f'Sponza{k}', part['base_color'][:3])
            ob.data.materials.append(mat)
            caustics(ob, receiver=not a.no_mnee)
    elif os.path.exists(os.path.join(a.data, 'meshes', 'floor.bin')):
        ob = link('Floor', make_mesh('floor', *read_mesh(os.path.join(a.data, 'meshes', 'floor.bin'))), root)
        ob.data.materials.append(diffuse_material('Floor', K.COPING_COLOR))
        caustics(ob, receiver=not a.no_mnee)
    # the dragon: Kansei draws the low-poly, Cycles the scan it was made from (training/dragon.py)
    low_dragon = meshes['dragon']
    high = os.path.join(assets, 'dragon_high.bin')
    if os.path.exists(high):
        meshes['dragon'] = read_mesh(high)
    else:
        print('no dragon_high.bin: rendering the low-poly dragon', flush=True)
    shapes = {s: make_mesh(s, *meshes[s]) for s in SHAPES}
    for me in shapes.values():
        me.materials.append(None)
    cam_data = bpy.data.cameras.new('Camera')
    cam = bpy.data.objects.new('Camera', cam_data)
    sc.collection.objects.link(cam)
    cam.parent = root
    sc.camera = cam
    light_data = bpy.data.lights.new('Light', 'POINT')
    light_data.color = K.LIGHT_COLOR
    try:
        light_data.cycles.is_caustics_light = not a.no_mnee
    except AttributeError:
        pass
    light = bpy.data.objects.new('Light', light_data)
    sc.collection.objects.link(light)
    light.parent = root
    light.visible_camera = False
    water_mat = glass_material('Water', K.WATER_TINT, K.WATER_IOR)
    from mathutils.bvhtree import BVHTree
    dragon_bvh = BVHTree.FromPolygons([tuple(v) for v in low_dragon[0]], [tuple(t) for t in low_dragon[2]])
    return dict(root=root, shapes=shapes, cam=cam, light=light, water_mat=water_mat, water_tris=meshes['water'][2], dragon_bvh=dragon_bvh)


def inside_mesh(bvh, local, extent):
    """Points inside a closed mesh: the rays along +x from them cross it an odd number of times
    (only points in its bounds are cast)."""
    from mathutils import Vector
    out = np.zeros(len(local), bool)
    near = np.all(np.abs(local) <= extent, axis=1)
    for k in np.nonzero(near)[0]:
        o, hits = Vector(local[k]), 0
        while hits < 64:
            hit = bvh.ray_cast(o, Vector((1.0, 0.0, 0.0)))
            if hit[0] is None:
                break
            hits += 1
            o = hit[0] + Vector((1e-5, 0.0, 0.0))
        out[k] = hits % 2 == 1
    return out


def inside(shape, local, ctx=None):
    """Points (n, 3) in a unit shape's local space: inside it?"""
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    if shape == 'dragon' and ctx is not None:
        return inside_mesh(ctx['dragon_bvh'], local, np.array([1.0, 0.71, 0.45]))
    if shape == 'sphere':
        return x * x + y * y + z * z < 1.0
    if shape == 'box':
        return (np.abs(x) < 0.5) & (np.abs(y) < 0.5) & (np.abs(z) < 0.5)
    if shape == 'cylinder':
        return (x * x + z * z < 1.0) & (np.abs(y) < 0.5)
    if shape == 'torus':
        r = np.sqrt(x * x + z * z) - 1.0
        return r * r + y * y < K.TORUS_TUBE ** 2
    if shape == 'capsule':
        yc = np.clip(y, -0.5, 0.5)
        return x * x + (y - yc) ** 2 + z * z < 0.25
    if shape in ('gem', 'chunk'):
        return x * x + y * y + z * z < 0.8
    if shape in ('crystal', 'cluster'):
        return (x * x + z * z < 0.12) & (np.abs(y) < 0.9)
    return np.zeros(len(local), bool)


def water_surface(rec, heights, tris, bodies, ctx=None):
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
        ins = inside(b['shape'], local, ctx)
        keep &= ~ins[tris].any(1)
    return pos, nor, tris[keep]


def render_frame(a, ctx, rec, frames_dir, out_path):
    from mathutils import Matrix
    sc = bpy.context.scene
    # bodies and the water: made for this frame, removed after
    made_obs, made_mats, made_meshes = [], [], []
    body_matrices = []
    for k, b in enumerate(rec['frame']['bodies'] if 'bodies' not in a.skip else []):
        from_scene = body_matrix(b)
        ob = link(f'Body{k}', ctx['shapes'][b['shape']], ctx['root'], mat4(from_scene.T.ravel()))
        if b['finish'] in ('clay', 'stone'):
            mat = diffuse_material(f'Diffuse{k}', b['color'])
            caustics(ob, receiver=not a.no_mnee)
        elif b['finish'] == 'metal':
            mat = metal_material(f'Metal{k}', b['color'], max(b['roughness'], 0.0))
            caustics(ob, receiver=False)
        else:
            mat = glass_material(f'Glass{k}', b['color'], b.get('ior', 1.5), max(b['roughness'], 0.0))
            caustics(ob, caster=not a.no_mnee)
        # the shape's mesh is shared: the material goes on the object's slot
        ob.material_slots[0].link = 'OBJECT'
        ob.material_slots[0].material = mat
        made_obs.append(ob)
        made_mats.append(mat)
        body_matrices.append(dict(shape=b['shape'], finish=b['finish'], matrix=from_scene.T.ravel().tolist()))
    heights = np.fromfile(os.path.join(frames_dir, rec['name'] + '.h.f32'), np.float32)
    pos, nor, tris = water_surface(rec, heights, ctx['water_tris'], body_matrices, ctx)
    wme = make_mesh('water', pos, nor, tris)
    wme.materials.append(ctx['water_mat'])
    water = link('Water', wme, ctx['root'])
    water.hide_render = 'water' in a.skip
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
    # irradiance KEY_IRRADIANCE at the origin facing the light, wherever it is
    ctx['light'].data.energy = 4.0 * math.pi * float(np.dot(L['position'], L['position'])) * K.KEY_IRRADIANCE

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
