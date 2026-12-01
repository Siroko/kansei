//! The scene in Kansei: its meshes, and the materials that draw the network's inputs instead of
//! light. Two scenes are drawn each frame, each into a `GBuffer` of its own:
//!
//! - the **opaque layer** ([`World::opaque`]): the pool, its coping, the deck, the wall, the
//!   gravel and the bodies, writing world position and surface id, world normal and roughness,
//!   albedo (the mosaic's and the pavers' patterns included) and glass's index of refraction into
//!   the GBuffer's four targets;
//! - the **water layer** ([`World::water`]): the water's surface alone (`water::Water`'s grid,
//!   written on the GPU), writing its world position and normal the same way.
//!
//! Nothing here shades: no light, shadow, reflection, refraction or caustic. `inputs::Inputs`
//! turns the two layers into the network's input tensor.
//!
//! The meshes are also written out for Blender ([`export_meshes`]), so the reference renders see
//! exactly these triangles; Blender's node groups draw the same patterns.

use std::io::Write;
use std::sync::OnceLock;

use glam::{Mat4, Quat, Vec3 as GVec3};
use kansei_core::geometries::{BoxGeometry, CylinderGeometry, Geometry, SphereGeometry, Vertex};
use kansei_core::materials::{Binding, CullMode, Material, MaterialOptions, ShaderStages};
use kansei_core::math::Vec3;
use kansei_core::objects::{Renderable, Scene, SceneNode};

use crate::scene::*;
use crate::sponza::{Sponza, SponzaMaterial};

/// The opaque layer's material: position and id, glass's index, normal and roughness, albedo.
const INPUT_WGSL: &str = r#"
// albedo; id, roughness, pattern, index of refraction; alpha cut-off (0: opaque)
struct Surface { albedo: vec4f, params: vec4f, extra: vec4f };
@group(0) @binding(0) var<uniform> surface: Surface;
@group(0) @binding(1) var albedo_map: texture_2d<f32>;
@group(0) @binding(2) var albedo_sampler: sampler;
@group(1) @binding(0) var<uniform> view_matrix: mat4x4f;
@group(1) @binding(1) var<uniform> projection_matrix: mat4x4f;
@group(2) @binding(0) var<uniform> normal_matrix: mat4x4f;
@group(2) @binding(1) var<uniform> world_matrix: mat4x4f;

struct VOut { @builtin(position) clip: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f };

@vertex
fn vertex_main(@location(0) position: vec4f, @location(1) normal: vec3f, @location(2) uv: vec2f) -> VOut {
    let w = world_matrix * position;
    var out: VOut;
    out.clip = projection_matrix * view_matrix * w;
    out.world = w.xyz;
    out.normal = (normal_matrix * vec4f(normal, 0.0)).xyz;
    out.uv = uv;
    return out;
}

struct LayerOut {
    @location(0) position: vec4f,
    @location(1) spare: vec4f,
    @location(2) normal: vec4f,
    @location(3) albedo: vec4f,
};

KANSEI_CONSTANTS

// The pool's mosaic: grout every MOSAIC metres on the face's plane (x-z on the floor, z-y and x-y
// on the walls), box-filtered over the pixel, each tile's shade varied a little. Blender's mosaic
// node group draws the same.
fn mosaic(p: vec3f, n: vec3f) -> vec3f {
    let a = abs(n);
    var uv = p.xz;
    if (a.x > a.y && a.x >= a.z) {
        uv = p.zy;
    } else if (a.z > a.y && a.z > a.x) {
        uv = p.xy;
    }
    let q = uv / MOSAIC;
    let cell = floor(q);
    let d = abs(fract(q + 0.5) - 0.5) * MOSAIC;
    let w = max(fwidth(uv), vec2f(1e-5));
    let line = 1.0 - smoothstep(vec2f(MOSAIC_GROUT) - w, vec2f(MOSAIC_GROUT) + w, d);
    let v = 1.0 + TILE_VARIATION * sin(cell.x * 2.1 + cell.y * 1.3) * cos(cell.x * 0.7 - cell.y * 1.9);
    return mix(TILE_COLOR * v, GROUT_COLOR, max(line.x, line.y));
}

// The basin's stone: blocks in a running bond on the face's plane (as the mosaic picks it), every
// other course shifted half a block, joints box-filtered, each block's shade varied a little.
// Blender's stone node group draws the same.
fn stone(p: vec3f, n: vec3f) -> vec3f {
    let a = abs(n);
    var uv = p.xz;
    if (a.x > a.y && a.x >= a.z) {
        uv = p.zy;
    } else if (a.z > a.y && a.z > a.x) {
        uv = p.xy;
    }
    let row = floor(uv.y / STONE.y);
    let x = uv.x + 0.5 * STONE.x * (row - 2.0 * floor(row * 0.5));
    let col = floor(x / STONE.x);
    let d = vec2f(abs(fract(x / STONE.x + 0.5) - 0.5) * STONE.x, abs(fract(uv.y / STONE.y + 0.5) - 0.5) * STONE.y);
    let w = max(fwidth(uv), vec2f(1e-5));
    let joint = 1.0 - smoothstep(vec2f(STONE_JOINT) - w, vec2f(STONE_JOINT) + w, d);
    let v = 1.0 + STONE_VARIATION * sin(col * 1.7 + row * 2.9) * cos(col * 0.9 - row * 1.3);
    return mix(STONE_COLOR * v, JOINT_COLOR, max(joint.x, joint.y));
}

@fragment
fn fragment_main(in: VOut, @builtin(front_facing) front: bool) -> LayerOut {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    var albedo = surface.albedo.rgb;
    let pattern = u32(round(surface.params.z));
    // (sampled before any discard, in uniform control flow)
    let texel = textureSample(albedo_map, albedo_sampler, in.uv);
    if (pattern == 1u) {
        albedo = mosaic(in.world, n);
    } else if (pattern == 2u) {
        albedo = stone(in.world, n);
    } else if (pattern == 3u) {
        if (texel.a < surface.extra.x) {
            discard;
        }
        albedo = albedo * texel.rgb;
    }
    var out: LayerOut;
    out.position = vec4f(in.world, surface.params.x);
    out.spare = vec4f(surface.params.w, 0.0, 0.0, 0.0);
    out.normal = vec4f(n, surface.params.y);
    out.albedo = vec4f(albedo, 1.0);
    return out;
}
"#;

/// The water layer's material: the surface's world position (w = 1 where it is) and normal.
const WATER_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> view_matrix: mat4x4f;
@group(1) @binding(1) var<uniform> projection_matrix: mat4x4f;

struct VOut { @builtin(position) clip: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f };

@vertex
fn vertex_main(@location(0) position: vec4f, @location(1) normal: vec3f) -> VOut {
    var out: VOut;
    out.clip = projection_matrix * view_matrix * vec4f(position.xyz, 1.0);
    out.world = position.xyz;
    out.normal = normal;
    return out;
}

struct LayerOut {
    @location(0) position: vec4f,
    @location(1) spare: vec4f,
    @location(2) normal: vec4f,
    @location(3) albedo: vec4f,
};

@fragment
fn fragment_main(in: VOut) -> LayerOut {
    var out: LayerOut;
    out.position = vec4f(in.world, 1.0);
    out.spare = vec4f(0.0);
    out.normal = vec4f(normalize(in.normal), 0.0);
    out.albedo = vec4f(0.0);
    return out;
}
"#;

fn wgsl_vec3(c: [f32; 3]) -> String {
    format!("vec3f({:?}, {:?}, {:?})", c[0], c[1], c[2])
}

/// The input material's WGSL with the scene's pattern constants in.
fn input_wgsl() -> String {
    let constants = [
        format!("const MOSAIC: f32 = {MOSAIC:?};"),
        format!("const MOSAIC_GROUT: f32 = {MOSAIC_GROUT:?};"),
        format!("const TILE_COLOR: vec3f = {};", wgsl_vec3(TILE_COLOR)),
        format!("const GROUT_COLOR: vec3f = {};", wgsl_vec3(GROUT_COLOR)),
        format!("const TILE_VARIATION: f32 = {TILE_VARIATION:?};"),
        format!("const STONE: vec2f = vec2f({:?}, {:?});", STONE[0], STONE[1]),
        format!("const STONE_JOINT: f32 = {STONE_JOINT:?};"),
        format!("const STONE_COLOR: vec3f = {};", wgsl_vec3(STONE_COLOR)),
        format!("const JOINT_COLOR: vec3f = {};", wgsl_vec3(JOINT_COLOR)),
        format!("const STONE_VARIATION: f32 = {STONE_VARIATION:?};"),
    ];
    INPUT_WGSL.replace("KANSEI_CONSTANTS", &constants.join("\n"))
}

/// What a surface is for the network: id, albedo, roughness, pattern, index of refraction, and
/// for a textured one (`PATTERN_TEXTURE`) its texture and alpha cut-off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub id: u32,
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub pattern: u32,
    pub ior: f32,
    pub texture: Option<usize>,
    pub cutoff: f32,
}

impl Look {
    pub fn of(b: &Body) -> Self {
        let (roughness, ior) = match b.finish {
            Finish::Metal => (b.roughness, 0.0),
            Finish::Glass => (b.roughness, b.ior),
            _ => (0.0, 0.0),
        };
        Self { id: b.finish.id(), albedo: b.color, roughness, pattern: PATTERN_PLAIN, ior, texture: None, cutoff: 0.0 }
    }

    fn stone(albedo: [f32; 3], pattern: u32) -> Self {
        Self { id: ID_STONE, albedo, roughness: 0.0, pattern, ior: 0.0, texture: None, cutoff: 0.0 }
    }

    fn sponza(m: &SponzaMaterial) -> Self {
        let [r, g, b, _] = m.base_color;
        Self { id: ID_STONE, albedo: [r, g, b], roughness: 0.0, pattern: if m.texture.is_some() { PATTERN_TEXTURE } else { PATTERN_PLAIN }, ior: 0.0, texture: m.texture, cutoff: m.alpha_cutoff.unwrap_or(0.0) }
    }
}

/// A texture view or sampler bound to a material as it is.
enum Bound {
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
}

impl kansei_core::buffers::Bindable for Bound {
    fn ensure_ready(&mut self, _device: &wgpu::Device, _queue: &wgpu::Queue) {}
    fn binding_resource(&self) -> Option<kansei_core::materials::BindingResource<'_>> {
        Some(match self {
            Bound::View(v) => kansei_core::materials::BindingResource::TextureView(v),
            Bound::Sampler(s) => kansei_core::materials::BindingResource::Sampler(s),
        })
    }
}

/// The textures the input materials sample: a white one for the untextured, and Sponza's.
struct Textures {
    white: wgpu::TextureView,
    sampler: wgpu::Sampler,
    sponza: Vec<wgpu::TextureView>,
}

fn input_material(label: &str, look: Look, textures: &Textures) -> Material {
    let bindings = vec![Binding::uniform(0, ShaderStages::FRAGMENT), Binding::texture_2d(1, ShaderStages::FRAGMENT), Binding::sampler(2, ShaderStages::FRAGMENT)];
    let options = MaterialOptions { mrt_output_count: Some(4), cull_mode: if look.pattern == PATTERN_TEXTURE { CullMode::None } else { CullMode::Back }, ..Default::default() };
    let mut m = Material::new(label, &input_wgsl(), bindings, options);
    let [r, g, b] = look.albedo;
    let ior = if look.ior > 0.0 { look.ior - 1.0 } else { 0.0 };
    m.set_uniform_bindable(0, label, &[r, g, b, 1.0, look.id as f32, look.roughness, look.pattern as f32, ior, look.cutoff, 0.0, 0.0, 0.0]);
    let view = look.texture.and_then(|t| textures.sponza.get(t)).unwrap_or(&textures.white).clone();
    m.set_bindable(1, Bound::View(view));
    m.set_bindable(2, Bound::Sampler(textures.sampler.clone()));
    m
}

fn mesh(label: &str, positions: &[[f32; 3]], normals: &[[f32; 3]], indices: Vec<u32>) -> Geometry {
    let vertices = positions.iter().zip(normals).map(|(p, n)| Vertex { position: [p[0], p[1], p[2], 1.0], normal: *n, uv: [p[0], p[2]] }).collect();
    Geometry::new(label, vertices, indices)
}

/// Quads (corners counter-clockwise seen from their normal's side) as one mesh.
fn quads(label: &str, quads: &[([f32; 3], [[f32; 3]; 4])]) -> Geometry {
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for (n, corners) in quads {
        let k = positions.len() as u32;
        positions.extend_from_slice(corners);
        normals.extend_from_slice(&[*n; 4]);
        indices.extend_from_slice(&[k, k + 1, k + 2, k, k + 2, k + 3]);
    }
    mesh(label, &positions, &normals, indices)
}

/// The four walls of a box `[x0, x1] × [y0, y1] × [z0, z1]`, facing in (`inward`) or out.
fn ring_walls(x: [f32; 2], y: [f32; 2], z: [f32; 2], inward: bool) -> Vec<([f32; 3], [[f32; 3]; 4])> {
    let ([x0, x1], [y0, y1], [z0, z1]) = (x, y, z);
    let walls = [
        ([1.0, 0.0, 0.0], [[x0, y0, z1], [x0, y0, z0], [x0, y1, z0], [x0, y1, z1]]),
        ([-1.0, 0.0, 0.0], [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]]),
        ([0.0, 0.0, 1.0], [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]]),
        ([0.0, 0.0, -1.0], [[x1, y0, z1], [x0, y0, z1], [x0, y1, z1], [x1, y1, z1]]),
    ];
    walls
        .into_iter()
        .map(|(n, c)| if inward { (n, c) } else { ([-n[0], -n[1], -n[2]], [c[1], c[0], c[3], c[2]]) })
        .collect()
}

/// The flat ring between rectangles `inner` and `outer` (half sizes) at height `y`, facing up.
fn ring_top(inner: [f32; 2], outer: [f32; 2], y: f32) -> Vec<([f32; 3], [[f32; 3]; 4])> {
    let up = [0.0, 1.0, 0.0];
    let quad = |x0: f32, z0: f32, x1: f32, z1: f32| (up, [[x0, y, z1], [x1, y, z1], [x1, y, z0], [x0, y, z0]]);
    let ([ix, iz], [ox, oz]) = (inner, outer);
    vec![quad(-ox, -oz, ox, -iz), quad(-ox, iz, ox, oz), quad(-ox, -iz, -ix, iz), quad(ix, -iz, ox, iz)]
}

/// The pool's inside: its floor and four walls of mosaic, facing in, up to `TILE_TOP`.
pub fn pool_mesh() -> Geometry {
    let [x, z] = POOL_HALF;
    let mut q = vec![([0.0, 1.0, 0.0], [[-x, POOL_FLOOR, z], [x, POOL_FLOOR, z], [x, POOL_FLOOR, -z], [-x, POOL_FLOOR, -z]])];
    q.extend(ring_walls([-x, x], [POOL_FLOOR, TILE_TOP], [-z, z], true));
    quads("NeuralFluid/Pool", &q)
}

/// The basin's rim: its lip over the tiles, its top, and its outer walls down to the floor round
/// it (the pool stands in Sponza's nave as a raised basin).
pub fn coping_mesh() -> Geometry {
    let [x, z] = POOL_HALF;
    let (ox, oz) = (x + COPING_WIDTH, z + COPING_WIDTH);
    let mut q = ring_walls([-x, x], [TILE_TOP, COPING_TOP], [-z, z], true);
    q.extend(ring_top([x, z], [ox, oz], COPING_TOP));
    q.extend(ring_walls([-ox, ox], [FLOOR_Y, COPING_TOP], [-oz, oz], false));
    quads("NeuralFluid/Coping", &q)
}

/// A plain floor round the basin, for when Sponza is not there.
pub fn floor_mesh() -> Geometry {
    let edge = [POOL_HALF[0] + COPING_WIDTH, POOL_HALF[1] + COPING_WIDTH];
    quads("NeuralFluid/Floor", &ring_top(edge, [12.0, 12.0], FLOOR_Y))
}

/// Flat-shaded triangles (counter-clockwise from outside), each with its face's normal.
fn faceted(label: &str, triangles: &[[GVec3; 3]]) -> Geometry {
    let (mut positions, mut normals) = (Vec::new(), Vec::new());
    for t in triangles {
        let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero().to_array();
        for p in t {
            positions.push(p.to_array());
            normals.push(n);
        }
    }
    let indices = (0..positions.len() as u32).collect();
    mesh(label, &positions, &normals, indices)
}

/// A torus round the y axis: ring radius 1, tube radius `TORUS_TUBE`.
fn torus_mesh() -> Geometry {
    let (ring, tube) = (96u32, 32u32);
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..=ring {
        let a = i as f32 / ring as f32 * std::f32::consts::TAU;
        for j in 0..=tube {
            let b = j as f32 / tube as f32 * std::f32::consts::TAU;
            normals.push([b.cos() * a.cos(), b.sin(), b.cos() * a.sin()]);
            positions.push([(1.0 + TORUS_TUBE * b.cos()) * a.cos(), TORUS_TUBE * b.sin(), (1.0 + TORUS_TUBE * b.cos()) * a.sin()]);
        }
    }
    let row = tube + 1;
    for i in 0..ring {
        for j in 0..tube {
            let (a, b, c, d) = (i * row + j, i * row + j + 1, (i + 1) * row + j, (i + 1) * row + j + 1);
            indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }
    mesh("NeuralFluid/Torus", &positions, &normals, indices)
}

/// A capsule round the y axis: radius 0.5, from y = -1 to 1.
fn capsule_mesh() -> Geometry {
    let (around, rings) = (48u32, 16u32);
    // the profile: a quarter circle down, the straight side, a quarter circle up
    let mut profile = Vec::new();
    for k in 0..=rings {
        let a = std::f32::consts::FRAC_PI_2 * (1.0 - k as f32 / rings as f32);
        profile.push((0.5 * a.cos(), 0.5 + 0.5 * a.sin(), a.cos(), a.sin()));
    }
    for k in 0..=rings {
        let a = -std::f32::consts::FRAC_PI_2 * k as f32 / rings as f32;
        profile.push((0.5 * a.cos(), -0.5 + 0.5 * a.sin(), a.cos(), a.sin()));
    }
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for &(r, y, nr, ny) in &profile {
        for s in 0..=around {
            let t = s as f32 / around as f32 * std::f32::consts::TAU;
            positions.push([r * t.cos(), y, r * t.sin()]);
            normals.push([nr * t.cos(), ny, nr * t.sin()]);
        }
    }
    let row = around + 1;
    for k in 0..profile.len() as u32 - 1 {
        for s in 0..around {
            let (a, b, c, d) = (k * row + s, k * row + s + 1, (k + 1) * row + s, (k + 1) * row + s + 1);
            indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }
    mesh("NeuralFluid/Capsule", &positions, &normals, indices)
}

/// The ice crystal's facets: a hexagonal prism 0.4 across its corners, its flat base at y = -1,
/// its six sides up to 0.55, then a pointed tip at y = 1.
fn crystal_triangles(m: Mat4) -> Vec<[GVec3; 3]> {
    let r = 0.4;
    let corner = |k: u32, y: f32| {
        let a = k as f32 * std::f32::consts::TAU / 6.0;
        m.transform_point3(GVec3::new(r * a.cos(), y, r * a.sin()))
    };
    let (base, apex) = (m.transform_point3(GVec3::new(0.0, -1.0, 0.0)), m.transform_point3(GVec3::new(0.0, 1.0, 0.0)));
    let mut t = Vec::new();
    for k in 0..6 {
        let (a0, a1) = (corner(k, -1.0), corner(k + 1, -1.0));
        let (b0, b1) = (corner(k, 0.55), corner(k + 1, 0.55));
        t.push([base, a0, a1]);
        t.push([a0, b1, a1]);
        t.push([a0, b0, b1]);
        t.push([b0, apex, b1]);
    }
    t
}

/// Five crystals growing out of one base, tilted outward.
fn cluster_triangles() -> Vec<[GVec3; 3]> {
    let mut t = crystal_triangles(Mat4::IDENTITY);
    for (k, (tilt, scale, at)) in [(0.45f32, 0.72f32, 0.18f32), (0.62, 0.55, 0.2), (0.38, 0.62, 0.16), (0.7, 0.45, 0.22)].into_iter().enumerate() {
        let around = k as f32 * std::f32::consts::TAU / 4.0 + 0.4;
        let dir = GVec3::new(around.cos(), 0.0, around.sin());
        let axis = GVec3::Y.cross(dir).normalize();
        // the crystal's base at the pivot, leaning out by `tilt`
        let m = Mat4::from_translation(GVec3::new(at * dir.x, -0.98, at * dir.z)) * Mat4::from_quat(Quat::from_axis_angle(axis, tilt)) * Mat4::from_scale(GVec3::splat(scale)) * Mat4::from_translation(GVec3::new(0.0, 1.0, 0.0));
        t.extend(crystal_triangles(m));
    }
    t
}

/// An icosahedron's twelve corners (radius 1) and twenty faces.
fn icosahedron() -> (Vec<GVec3>, Vec<[usize; 3]>) {
    let g = (1.0 + 5f32.sqrt()) / 2.0;
    let v: Vec<GVec3> = [[-1.0, g, 0.0], [1.0, g, 0.0], [-1.0, -g, 0.0], [1.0, -g, 0.0], [0.0, -1.0, g], [0.0, 1.0, g], [0.0, -1.0, -g], [0.0, 1.0, -g], [g, 0.0, -1.0], [g, 0.0, 1.0], [-g, 0.0, -1.0], [-g, 0.0, 1.0]].iter().map(|p| GVec3::from_array(*p).normalize()).collect();
    let f = vec![[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    (v, f)
}

/// A faceted chunk of ice: an icosahedron split once (80 faces), each corner pushed in or out.
fn chunk_triangles() -> Vec<[GVec3; 3]> {
    let (v, f) = icosahedron();
    let bump = |p: GVec3| p.normalize() * (1.0 + 0.16 * (12.9 * p.x + 7.3 * p.y).sin() * (9.1 * p.z - 4.7 * p.x).cos());
    let mut t = Vec::new();
    for [a, b, c] in f {
        let (a, b, c) = (v[a], v[b], v[c]);
        let (ab, bc, ca) = ((a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5);
        for tri in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
            t.push(tri.map(bump));
        }
    }
    t
}

/// A (2, 3) torus knot, its tube 0.13 thick.
fn knot_mesh() -> Geometry {
    let (along, around, tube) = (320u32, 24u32, 0.13f32);
    let curve = |t: f32| GVec3::new((2.0 + (3.0 * t).cos()) * (2.0 * t).cos(), (3.0 * t).sin(), (2.0 + (3.0 * t).cos()) * (2.0 * t).sin()) * 0.38;
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..=along {
        let t = i as f32 / along as f32 * std::f32::consts::TAU;
        let (p, next) = (curve(t), curve(t + 1e-3));
        let tangent = (next - p).normalize();
        // a frame round the tangent from the curve's outward direction
        let out = GVec3::new(p.x, 0.0, p.z).normalize();
        let n = (out - tangent * out.dot(tangent)).normalize();
        let b = tangent.cross(n);
        for j in 0..=around {
            let a = j as f32 / around as f32 * std::f32::consts::TAU;
            let d = n * a.cos() + b * a.sin();
            positions.push((p + d * tube).to_array());
            normals.push(d.to_array());
        }
    }
    let row = around + 1;
    for i in 0..along {
        for j in 0..around {
            let (a, b, c, d) = (i * row + j, i * row + j + 1, (i + 1) * row + j, (i + 1) * row + j + 1);
            indices.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }
    mesh("NeuralFluid/Knot", &positions, &normals, indices)
}

/// A unit mesh of each shape (see `Shape`).
pub fn shape_mesh(shape: Shape) -> Geometry {
    match shape {
        Shape::Sphere => SphereGeometry::new(1.0, 96, 48),
        Shape::Box => BoxGeometry::new(1.0, 1.0, 1.0),
        Shape::Torus => torus_mesh(),
        Shape::Cylinder => {
            let mut g = CylinderGeometry::new(1.0, 1.0, 1.0, 64, 1);
            for v in &mut g.vertices {
                v.position[1] -= 0.5;
            }
            g
        }
        Shape::Capsule => capsule_mesh(),
        Shape::Crystal => faceted("NeuralFluid/Crystal", &crystal_triangles(Mat4::IDENTITY)),
        Shape::Cluster => faceted("NeuralFluid/Cluster", &cluster_triangles()),
        Shape::Gem => {
            let (v, f) = icosahedron();
            faceted("NeuralFluid/Gem", &f.iter().map(|&[a, b, c]| [v[a], v[b], v[c]]).collect::<Vec<_>>())
        }
        Shape::Chunk => faceted("NeuralFluid/Chunk", &chunk_triangles()),
        Shape::Knot => knot_mesh(),
        Shape::Dragon => read_mesh("NeuralFluid/Dragon", DRAGON_LOW),
    }
}

/// The low-poly Stanford dragon (`training/dragon.py` wrote it from the Sketchfab model the other
/// examples load), in `export_meshes`' format.
const DRAGON_LOW: &[u8] = include_bytes!("../assets/dragon_low.bin");

/// A mesh in `export_meshes`' format.
fn read_mesh(label: &str, bytes: &[u8]) -> Geometry {
    assert_eq!(&bytes[..4], b"NFM1");
    let count = |k: usize| u32::from_le_bytes(bytes[4 + 4 * k..8 + 4 * k].try_into().unwrap()) as usize;
    let (nv, ni) = (count(0), count(1));
    let floats = |at: usize, n: usize| -> Vec<f32> { bytes[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let positions = floats(12, 3 * nv);
    let normals = floats(12 + 12 * nv, 3 * nv);
    let indices = bytes[12 + 24 * nv..12 + 24 * nv + 4 * ni].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let p: Vec<[f32; 3]> = positions.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let n: Vec<[f32; 3]> = normals.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    mesh(label, &p, &n, indices)
}

fn shape_index(shape: Shape) -> usize {
    Shape::ALL.iter().position(|s| *s == shape).unwrap()
}

/// Each unit mesh's volume and half extents (from its triangles), worked out once.
fn shape_stats() -> &'static [(f32, [f32; 3]); 11] {
    static STATS: OnceLock<[(f32, [f32; 3]); 11]> = OnceLock::new();
    STATS.get_or_init(|| {
        Shape::ALL.map(|s| {
            let g = shape_mesh(s);
            let p = |i: u32| GVec3::from_slice(&g.vertices[i as usize].position[..3]);
            let volume: f32 = g.indices.chunks(3).map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0).sum();
            let (lo, hi) = g.bounds();
            (volume.abs(), lo.abs().max(hi.abs()).to_array())
        })
    })
}

/// A unit mesh's volume (m³ at scale 1).
pub fn unit_volume(shape: Shape) -> f32 {
    shape_stats()[shape_index(shape)].0
}

/// A unit mesh's half extents along x, y and z.
pub fn shape_extent(shape: Shape) -> [f32; 3] {
    shape_stats()[shape_index(shape)].1
}

/// The water grid's triangles (vertex `j * GRID[0] + i` at column i along x, row j along z),
/// counter-clockwise seen from above.
pub fn water_indices() -> Vec<u32> {
    let [nx, nz] = GRID;
    let mut indices = Vec::with_capacity(((nx - 1) * (nz - 1) * 6) as usize);
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let (a, b, c, d) = (j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i);
            indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    indices
}

/// The pool and its basin: (name, mesh, look) for each, as Blender builds them too.
pub fn set_pieces() -> Vec<(&'static str, Geometry, Look)> {
    vec![
        ("pool", pool_mesh(), Look { id: ID_TILES, ..Look::stone(TILE_COLOR, PATTERN_MOSAIC) }),
        ("coping", coping_mesh(), Look::stone(STONE_COLOR, PATTERN_STONE)),
    ]
}

/// The two layers' scenes, and where the bodies are in the opaque one.
pub struct World {
    pub opaque: Scene,
    pub water: Scene,
    bodies: Vec<usize>,
    /// What the bodies are (shape and look): a different set rebuilds the opaque scene.
    kinds: Vec<(Shape, [u32; 8])>,
    sponza: Option<Sponza>,
    textures: Textures,
}

impl World {
    /// The layers, the water's surface drawn from `water_vertices` (`water::Water::vertex_buffer`),
    /// the pool standing in `sponza`'s nave (or on a plain floor without it).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, water_vertices: wgpu::Buffer, sponza: Option<Sponza>) -> Self {
        let mut water = Scene::new();
        let geometry = Geometry::from_gpu_vertices("NeuralFluid/Water", water_vertices, water_indices());
        let material = Material::new("NeuralFluid/Water", WATER_WGSL, Vec::new(), MaterialOptions { mrt_output_count: Some(4), cull_mode: CullMode::None, ..Default::default() });
        let mut r = Renderable::new(geometry, material);
        r.cast_shadow = false;
        water.add(SceneNode::Renderable(r));
        let textures = Textures {
            white: crate::sponza::mipmapped_texture(device, queue, "NeuralFluid/White", 1, 1, &[255; 4]),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("NeuralFluid/Albedo"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 8,
                ..Default::default()
            }),
            sponza: sponza.as_ref().map_or(Vec::new(), |s| s.textures.iter().map(|t| crate::sponza::mipmapped_texture(device, queue, &t.uri, t.width, t.height, &t.rgba)).collect()),
        };
        let mut world = Self { opaque: Scene::new(), water, bodies: Vec::new(), kinds: Vec::new(), sponza, textures };
        world.rebuild(&[]);
        world
    }

    pub fn sponza(&self) -> Option<&Sponza> {
        self.sponza.as_ref()
    }

    fn rebuild(&mut self, bodies: &[Body]) {
        let mut scene = Scene::new();
        let add = |scene: &mut Scene, label: &str, geometry: Geometry, look: Look| {
            let mut r = Renderable::new(geometry, input_material(label, look, &self.textures));
            r.cast_shadow = false;
            scene.add(SceneNode::Renderable(r))
        };
        for (name, geometry, look) in set_pieces() {
            add(&mut scene, &format!("NeuralFluid/{name}"), geometry, look);
        }
        match &self.sponza {
            Some(sponza) => {
                for (k, part) in sponza.parts.iter().enumerate() {
                    add(&mut scene, &format!("NeuralFluid/Sponza{k}"), Geometry::new("NeuralFluid/Sponza", part.geometry.vertices.clone(), part.geometry.indices.clone()), Look::sponza(&sponza.materials[part.material]));
                }
            }
            None => {
                add(&mut scene, "NeuralFluid/Floor", floor_mesh(), Look::stone(COPING_COLOR, PATTERN_PLAIN));
            }
        }
        self.bodies.clear();
        self.kinds.clear();
        for (k, b) in bodies.iter().enumerate() {
            self.bodies.push(add(&mut scene, &format!("NeuralFluid/Body{k}"), shape_mesh(b.shape), Look::of(b)));
            self.kinds.push(Self::kind(b));
        }
        self.opaque = scene;
    }

    fn kind(b: &Body) -> (Shape, [u32; 8]) {
        let l = Look::of(b);
        (b.shape, [l.id, l.albedo[0].to_bits(), l.albedo[1].to_bits(), l.albedo[2].to_bits(), l.roughness.to_bits(), l.pattern, l.ior.to_bits(), 0])
    }

    /// Place the bodies (a different set of them rebuilds the opaque scene).
    pub fn set_bodies(&mut self, bodies: &[Body]) {
        if bodies.len() != self.kinds.len() || bodies.iter().zip(&self.kinds).any(|(b, k)| Self::kind(b) != *k) {
            self.rebuild(bodies);
        }
        for (b, &idx) in bodies.iter().zip(&self.bodies) {
            let r = self.opaque.get_renderable_mut(idx).expect("body renderable");
            r.object.position = Vec3::new(b.position[0], b.position[1], b.position[2]);
            r.object.rotation = Vec3::new(b.rotation[0], b.rotation[1], b.rotation[2]);
            r.object.scale = Vec3::new(b.scale[0], b.scale[1], b.scale[2]);
        }
    }
}

fn write_mesh(path: &std::path::Path, g: &Geometry, uvs: bool) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(if uvs { b"NFM2" } else { b"NFM1" })?;
    f.write_all(&(g.vertices.len() as u32).to_le_bytes())?;
    f.write_all(&(g.indices.len() as u32).to_le_bytes())?;
    for v in &g.vertices {
        f.write_all(bytemuck::cast_slice(&v.position[..3]))?;
    }
    for v in &g.vertices {
        f.write_all(bytemuck::cast_slice(&v.normal))?;
    }
    if uvs {
        for v in &g.vertices {
            f.write_all(bytemuck::cast_slice(&v.uv))?;
        }
    }
    f.write_all(bytemuck::cast_slice(&g.indices))
}

/// Write the meshes Blender builds the scene from into `dir`: the pool and its basin, a unit mesh
/// of each shape, the water grid (flat; each frame's heights lift it), and Sponza's parts in the
/// scene's frame (`sponza/<k>.bin`, with uvs) with `sponza.json` (each part's material: base
/// colour, texture file in `texture_dir`, alpha cut-off), or the plain floor without it. Each
/// mesh is `NFM1` (`NFM2` with uvs), vertex and index counts (u32), positions and normals (f32 ×
/// 3 each), uvs (f32 × 2, `NFM2`), indices (u32).
pub fn export_meshes(dir: &std::path::Path, sponza: Option<(&Sponza, &std::path::Path)>) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for (name, g, _) in set_pieces() {
        write_mesh(&dir.join(format!("{name}.bin")), &g, false)?;
    }
    for s in Shape::ALL {
        write_mesh(&dir.join(format!("{}.bin", s.name())), &shape_mesh(s), false)?;
    }
    let [nx, nz] = GRID;
    let flat: Vec<[f32; 3]> = (0..nz).flat_map(|j| (0..nx).map(move |i| water_vertex(i, j, 0.0))).collect();
    write_mesh(&dir.join("water.bin"), &mesh("water", &flat, &vec![[0.0, 1.0, 0.0]; flat.len()], water_indices()), false)?;
    match sponza {
        Some((sponza, texture_dir)) => {
            std::fs::create_dir_all(dir.join("sponza"))?;
            let mut parts = Vec::new();
            for (k, part) in sponza.parts.iter().enumerate() {
                write_mesh(&dir.join("sponza").join(format!("{k}.bin")), &part.geometry, true)?;
                let m = &sponza.materials[part.material];
                parts.push(serde_json::json!({
                    "file": format!("sponza/{k}.bin"),
                    "base_color": m.base_color,
                    "texture": m.texture.map(|t| sponza.textures[t].uri.clone()),
                    "alpha_cutoff": m.alpha_cutoff,
                }));
            }
            let json = serde_json::json!({ "texture_dir": texture_dir.to_string_lossy(), "parts": parts });
            std::fs::write(dir.join("sponza.json"), serde_json::to_string_pretty(&json).unwrap())?;
        }
        None => write_mesh(&dir.join("floor.bin"), &floor_mesh(), false)?,
    }
    Ok(())
}

/// The water grid's vertex (i, j) at height `h`.
pub fn water_vertex(i: u32, j: u32, h: f32) -> [f32; 3] {
    let [nx, nz] = GRID;
    let x = -POOL_HALF[0] + 2.0 * POOL_HALF[0] * i as f32 / (nx - 1) as f32;
    let z = -POOL_HALF[1] + 2.0 * POOL_HALF[1] * j as f32 / (nz - 1) as f32;
    [x, h, z]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(code: &str) {
        let module = naga::front::wgsl::parse_str(code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("valid WGSL");
    }

    #[test]
    fn materials_are_valid_wgsl() {
        validate(&input_wgsl());
        validate(WATER_WGSL);
    }

    /// Triangles face where their vertices' normals point (all but a sliver of degenerate ones).
    fn faces_out(g: &Geometry) -> f32 {
        let p = |i: u32| GVec3::from_slice(&g.vertices[i as usize].position[..3]);
        let (mut good, mut all) = (0, 0);
        for t in g.indices.chunks(3) {
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            if n.length() < 1e-9 {
                continue;
            }
            all += 1;
            let vn = GVec3::from(g.vertices[t[0] as usize].normal) + GVec3::from(g.vertices[t[1] as usize].normal) + GVec3::from(g.vertices[t[2] as usize].normal);
            if n.dot(vn) > 0.0 {
                good += 1;
            }
        }
        good as f32 / all as f32
    }

    #[test]
    fn set_pieces_face_their_normals() {
        for (name, g, _) in set_pieces() {
            assert_eq!(faces_out(&g), 1.0, "{name}");
        }
    }

    #[test]
    fn shapes_face_out_and_close() {
        for s in Shape::ALL {
            let g = shape_mesh(s);
            assert!(faces_out(&g) > 0.999, "{} faces in", s.name());
            // outward normals: the vertices' normals point away from the centre on average
            let out: f32 = g.vertices.iter().map(|v| GVec3::from_slice(&v.position[..3]).dot(GVec3::from(v.normal))).sum();
            assert!(out > 0.0, "{} normals point in", s.name());
            assert!(unit_volume(s) > 0.01, "{} has no volume", s.name());
        }
        // the sphere's and the box's volumes as they should be
        assert!((unit_volume(Shape::Sphere) - 4.18879).abs() < 0.01);
        assert!((unit_volume(Shape::Box) - 1.0).abs() < 1e-4);
        assert!(shape_extent(Shape::Crystal)[1] > 0.99 && shape_extent(Shape::Crystal)[1] < 1.01);
        // the dragon's half height as the scene places it
        assert!((shape_extent(Shape::Dragon)[1] - DRAGON_HALF_HEIGHT).abs() < 0.002, "{:?}", shape_extent(Shape::Dragon));
    }

    #[test]
    fn water_triangles_face_up() {
        let idx = water_indices();
        for t in idx.chunks(3).take(64) {
            let p = |i: u32| {
                let (i, j) = (i % GRID[0], i / GRID[0]);
                GVec3::from(water_vertex(i, j, 0.0))
            };
            assert!((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).y > 0.0);
        }
    }
}
