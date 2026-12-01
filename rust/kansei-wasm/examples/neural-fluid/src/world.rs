//! The pool in Kansei: its meshes, and the materials that draw the network's inputs instead of
//! light. Two scenes are drawn each frame, each into a `GBuffer` of its own:
//!
//! - the **opaque layer** ([`World::opaque`]): the pool's tiles, the deck and the bodies, writing
//!   world position and surface id, world normal and roughness, and albedo (the tiles' pattern
//!   included) into the GBuffer's colour, normal and albedo targets;
//! - the **water layer** ([`World::water`]): the water's surface alone (`water::Water`'s grid,
//!   written on the GPU), writing its world position and normal the same way.
//!
//! Nothing here shades: no light, shadow, reflection, refraction or caustic. `inputs::Inputs`
//! turns the two layers into the network's input tensor.
//!
//! The meshes are also written out for Blender ([`export_meshes`]), so the reference renders see
//! exactly these triangles.

use std::io::Write;

use kansei_core::geometries::{BoxGeometry, CylinderGeometry, Geometry, SphereGeometry, Vertex};
use kansei_core::materials::{Binding, CullMode, Material, MaterialOptions, ShaderStages};
use kansei_core::math::Vec3;
use kansei_core::objects::{Renderable, Scene, SceneNode};

use crate::scene::*;

/// The opaque layer's material: position and id, normal and roughness, albedo.
const INPUT_WGSL: &str = r#"
struct Surface { albedo: vec4f, params: vec4f };
@group(0) @binding(0) var<uniform> surface: Surface;
@group(1) @binding(0) var<uniform> view_matrix: mat4x4f;
@group(1) @binding(1) var<uniform> projection_matrix: mat4x4f;
@group(2) @binding(0) var<uniform> normal_matrix: mat4x4f;
@group(2) @binding(1) var<uniform> world_matrix: mat4x4f;

struct VOut { @builtin(position) clip: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f };

@vertex
fn vertex_main(@location(0) position: vec4f, @location(1) normal: vec3f) -> VOut {
    let w = world_matrix * position;
    var out: VOut;
    out.clip = projection_matrix * view_matrix * w;
    out.world = w.xyz;
    out.normal = (normal_matrix * vec4f(normal, 0.0)).xyz;
    return out;
}

struct LayerOut {
    @location(0) position: vec4f,
    @location(1) spare: vec4f,
    @location(2) normal: vec4f,
    @location(3) albedo: vec4f,
};

const TILE: f32 = KANSEI_TILE;
const GROUT: f32 = KANSEI_GROUT;
const TILE_COLOR: vec3f = vec3f(KANSEI_TILE_COLOR);
const GROUT_COLOR: vec3f = vec3f(KANSEI_GROUT_COLOR);

// The pool's tiles: grout lines every TILE metres on the face's plane (x-z on the floor, z-y and
// x-y on the walls), box-filtered over the pixel. Blender's tile node group draws the same.
fn tiles(p: vec3f, n: vec3f) -> vec3f {
    let a = abs(n);
    var uv = p.xz;
    if (a.x > a.y && a.x >= a.z) {
        uv = p.zy;
    } else if (a.z > a.y && a.z > a.x) {
        uv = p.xy;
    }
    let d = abs(fract(uv / TILE + 0.5) - 0.5) * TILE;
    let w = max(fwidth(uv), vec2f(1e-5));
    let line = 1.0 - smoothstep(vec2f(GROUT) - w, vec2f(GROUT) + w, d);
    return mix(TILE_COLOR, GROUT_COLOR, max(line.x, line.y));
}

@fragment
fn fragment_main(in: VOut, @builtin(front_facing) front: bool) -> LayerOut {
    var n = normalize(in.normal);
    if (!front) {
        n = -n;
    }
    var albedo = surface.albedo.rgb;
    if (surface.params.z > 0.5) {
        albedo = tiles(in.world, n);
    }
    var out: LayerOut;
    out.position = vec4f(in.world, surface.params.x);
    out.spare = vec4f(0.0);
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
    format!("{:?}, {:?}, {:?}", c[0], c[1], c[2])
}

fn input_material(label: &str, id: u32, albedo: [f32; 3], roughness: f32, tiled: bool) -> Material {
    let code = INPUT_WGSL
        .replace("KANSEI_TILE_COLOR", &wgsl_vec3(TILE_COLOR))
        .replace("KANSEI_GROUT_COLOR", &wgsl_vec3(GROUT_COLOR))
        .replace("KANSEI_TILE", &format!("{TILE:?}"))
        .replace("KANSEI_GROUT", &format!("{GROUT:?}"));
    let mut m = Material::new(label, &code, vec![Binding::uniform(0, ShaderStages::FRAGMENT)], MaterialOptions { mrt_output_count: Some(4), ..Default::default() });
    m.set_uniform_bindable(0, label, &[albedo[0], albedo[1], albedo[2], 1.0, id as f32, roughness, if tiled { 1.0 } else { 0.0 }, 0.0]);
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

/// The pool's inside: its floor and four walls, facing in, from the floor up to the deck.
pub fn pool_mesh() -> Geometry {
    let ([x, z], (f, d)) = (POOL_HALF, (POOL_FLOOR, DECK_HEIGHT));
    quads(
        "NeuralFluid/Pool",
        &[
            ([0.0, 1.0, 0.0], [[-x, f, z], [x, f, z], [x, f, -z], [-x, f, -z]]),
            ([1.0, 0.0, 0.0], [[-x, f, z], [-x, f, -z], [-x, d, -z], [-x, d, z]]),
            ([-1.0, 0.0, 0.0], [[x, f, -z], [x, f, z], [x, d, z], [x, d, -z]]),
            ([0.0, 0.0, 1.0], [[-x, f, -z], [x, f, -z], [x, d, -z], [-x, d, -z]]),
            ([0.0, 0.0, -1.0], [[x, f, z], [-x, f, z], [-x, d, z], [x, d, z]]),
        ],
    )
}

/// The deck round the pool, out to `DECK_HALF`.
pub fn deck_mesh() -> Geometry {
    let ([x, z], (e, d)) = (POOL_HALF, (DECK_HALF, DECK_HEIGHT));
    let up = [0.0, 1.0, 0.0];
    let quad = |x0: f32, z0: f32, x1: f32, z1: f32| (up, [[x0, d, z1], [x1, d, z1], [x1, d, z0], [x0, d, z0]]);
    quads("NeuralFluid/Deck", &[quad(-e, -e, e, -z), quad(-e, z, e, e), quad(-e, -z, -x, z), quad(x, -z, e, z)])
}

/// A torus round the y axis: ring radius 1, tube radius `TORUS_TUBE`.
fn torus_mesh() -> Geometry {
    let (ring, tube) = (96u32, 32u32);
    let (mut positions, mut normals, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..=ring {
        let a = i as f32 / ring as f32 * std::f32::consts::TAU;
        for j in 0..=tube {
            let b = j as f32 / tube as f32 * std::f32::consts::TAU;
            let n = [b.cos() * a.cos(), b.sin(), b.cos() * a.sin()];
            positions.push([(1.0 + TORUS_TUBE * b.cos()) * a.cos(), TORUS_TUBE * b.sin(), (1.0 + TORUS_TUBE * b.cos()) * a.sin()]);
            normals.push(n);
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
    }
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

/// The two layers' scenes, and where the bodies are in the opaque one.
pub struct World {
    pub opaque: Scene,
    pub water: Scene,
    bodies: Vec<usize>,
    /// What the bodies are (shape, finish, colour): a different set rebuilds the opaque scene.
    kinds: Vec<(Shape, Finish, [f32; 3], u32)>,
}

impl World {
    /// The layers, the water's surface drawn from `water_vertices` (`water::Water::vertex_buffer`).
    pub fn new(water_vertices: wgpu::Buffer) -> Self {
        let mut water = Scene::new();
        let geometry = Geometry::from_gpu_vertices("NeuralFluid/Water", water_vertices, water_indices());
        let material = Material::new("NeuralFluid/Water", WATER_WGSL, Vec::new(), MaterialOptions { mrt_output_count: Some(4), cull_mode: CullMode::None, ..Default::default() });
        let mut r = Renderable::new(geometry, material);
        r.cast_shadow = false;
        water.add(SceneNode::Renderable(r));
        let mut world = Self { opaque: Scene::new(), water, bodies: Vec::new(), kinds: Vec::new() };
        world.rebuild(&[]);
        world
    }

    fn rebuild(&mut self, bodies: &[Body]) {
        let mut scene = Scene::new();
        for (geometry, material) in [
            (pool_mesh(), input_material("NeuralFluid/Tiles", ID_TILES, TILE_COLOR, 0.0, true)),
            (deck_mesh(), input_material("NeuralFluid/Deck", ID_DECK, DECK_COLOR, 0.0, false)),
        ] {
            let mut r = Renderable::new(geometry, material);
            r.cast_shadow = false;
            scene.add(SceneNode::Renderable(r));
        }
        self.bodies.clear();
        self.kinds.clear();
        for (k, b) in bodies.iter().enumerate() {
            let roughness = if b.finish == Finish::Metal { b.roughness } else { 0.0 };
            let material = input_material(&format!("NeuralFluid/Body{k}"), b.finish.id(), b.color, roughness, false);
            let mut r = Renderable::new(shape_mesh(b.shape), material);
            r.cast_shadow = false;
            self.bodies.push(scene.add(SceneNode::Renderable(r)));
            self.kinds.push(Self::kind(b));
        }
        self.opaque = scene;
    }

    fn kind(b: &Body) -> (Shape, Finish, [f32; 3], u32) {
        (b.shape, b.finish, b.color, b.roughness.to_bits())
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

/// Write the meshes Blender builds the scene from into `dir`: the pool, the deck, a unit mesh of
/// each shape and the water grid (flat; each frame's heights lift it). Each file is
/// `NFM1`, vertex and index counts (u32), positions and normals (f32 × 3 each), indices (u32).
pub fn export_meshes(dir: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let write = |name: &str, g: &Geometry| -> std::io::Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(dir.join(format!("{name}.bin")))?);
        f.write_all(b"NFM1")?;
        f.write_all(&(g.vertices.len() as u32).to_le_bytes())?;
        f.write_all(&(g.indices.len() as u32).to_le_bytes())?;
        for v in &g.vertices {
            f.write_all(bytemuck::cast_slice(&v.position[..3]))?;
        }
        for v in &g.vertices {
            f.write_all(bytemuck::cast_slice(&v.normal))?;
        }
        f.write_all(bytemuck::cast_slice(&g.indices))
    };
    write("pool", &pool_mesh())?;
    write("deck", &deck_mesh())?;
    for s in Shape::ALL {
        write(s.name(), &shape_mesh(s))?;
    }
    let [nx, nz] = GRID;
    let flat: Vec<[f32; 3]> = (0..nz).flat_map(|j| (0..nx).map(move |i| water_vertex(i, j, 0.0))).collect();
    write("water", &mesh("water", &flat, &vec![[0.0, 1.0, 0.0]; flat.len()], water_indices()))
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
        let code = INPUT_WGSL
            .replace("KANSEI_TILE_COLOR", &wgsl_vec3(TILE_COLOR))
            .replace("KANSEI_GROUT_COLOR", &wgsl_vec3(GROUT_COLOR))
            .replace("KANSEI_TILE", &format!("{TILE:?}"))
            .replace("KANSEI_GROUT", &format!("{GROUT:?}"));
        validate(&code);
        validate(WATER_WGSL);
    }

    #[test]
    fn pool_quads_face_their_normals() {
        for g in [pool_mesh(), deck_mesh()] {
            for t in g.indices.chunks(3) {
                let p = |i: u32| glam::Vec3::from_slice(&g.vertices[i as usize].position[..3]);
                let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
                assert!(n.dot(glam::Vec3::from(g.vertices[t[0] as usize].normal)) > 0.0);
            }
        }
    }

    #[test]
    fn water_triangles_face_up() {
        let idx = water_indices();
        for t in idx.chunks(3).take(64) {
            let p = |i: u32| {
                let (i, j) = (i % GRID[0], i / GRID[0]);
                glam::Vec3::from(water_vertex(i, j, 0.0))
            };
            assert!((p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).y > 0.0);
        }
    }
}
