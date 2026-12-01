//! The pool's water: a height field on the GPU, a centimetre between samples (`scene::GRID`
//! over the pool's inside), moved by the wave equation with damping and a little diffusion, and
//! pushed by the bodies: as a body's sphere of equal volume (`Body::displacement_sphere`) goes
//! deeper under the still water, the surface over it drops by the volume it displaced, spread
//! smoothly over its footprint, and rises as it comes out (after Evan Wallace's WebGL Water). Drops push it down here and
//! there. The pool's walls reflect the waves. On the page, a fingertip the pointer drags through
//! the water (`Finger`) pushes it as a body does.
//!
//! It steps at a fixed 240 Hz, at most `MAX_SUBSTEPS` steps a frame, all in one submit: each
//! step's parameters have a slot of their own in one uniform buffer (dynamic offsets), since
//! `queue.write_buffer` lands before the submit. The heights ping-pong between two buffers, so no
//! step reads what it writes. A last pass writes the surface's vertices (`world::World::water`
//! draws them) with normals from the heights round each.

use bytemuck::{Pod, Zeroable};

use crate::scene::{Body, Rng, Script, GRID, POOL_HALF};

/// Seconds a step.
pub const STEP: f32 = 1.0 / 240.0;
/// Steps a frame at most (the simulation falls behind real time below 30 frames a second).
pub const MAX_SUBSTEPS: usize = 8;
/// Bodies that push the water (those far from it push nothing: see `displaced`).
pub const MAX_BODIES: usize = 16;
const MAX_DROPS: usize = 4;
/// Wave speed (m/s), the pull back to the still level (1/s²), damping (1/s), the heights'
/// diffusion (m²/s), the coupling's share of the volume displaced, and the highest wave (m).
const WAVE_SPEED: f32 = 0.45;
const SPRING: f32 = 0.25;
const DAMPING: f32 = 0.35;
const DIFFUSION: f32 = 0.00006;
const COUPLING: f32 = 0.35;
const MAX_HEIGHT: f32 = 0.04;
/// A step's parameters' slot (WebGPU's dynamic offset alignment).
const SLOT: u64 = 768;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StepParams {
    dims: [u32; 2],
    bodies: u32,
    drops: u32,
    origin: [f32; 2],
    cell: f32,
    dt: f32,
    c2: f32,
    spring: f32,
    diffusion: f32,
    damping: f32,
    coupling: f32,
    max_height: f32,
    _pad: [f32; 2],
    /// The finger's sphere at the step's start, then at its end (radius 0: none).
    finger_before: [f32; 4],
    finger_after: [f32; 4],
    /// The bodies' spheres (centre, radius) at the step's start, then at its end.
    old: [[f32; 4]; MAX_BODIES],
    new: [[f32; 4]; MAX_BODIES],
    /// x, z, radius, strength (m/s down at the centre).
    drop: [[f32; 4]; MAX_DROPS],
}

pub const WATER_WGSL: &str = r#"
struct Step {
    dims: vec2u,
    bodies: u32,
    drops: u32,
    origin: vec2f,
    cell: f32,
    dt: f32,
    c2: f32,
    spring: f32,
    diffusion: f32,
    damping: f32,
    coupling: f32,
    max_height: f32,
    pad: vec2f,
    finger_before: vec4f,
    finger_after: vec4f,
    before: array<vec4f, 16>,
    after: array<vec4f, 16>,
    drop: array<vec4f, 4>,
};
@group(0) @binding(0) var<uniform> params: Step;
const PI: f32 = 3.14159265;
@group(0) @binding(1) var<storage, read> h_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> h_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> velocity: array<f32>;
@group(0) @binding(4) var<storage, read_write> vertices: array<f32>;

fn at(i: i32, j: i32) -> u32 {
    let d = vec2i(params.dims);
    return u32(clamp(j, 0, d.y - 1) * d.x + clamp(i, 0, d.x - 1));
}

fn laplacian(i: i32, j: i32) -> f32 {
    let h = h_in[at(i, j)];
    return (h_in[at(i - 1, j)] + h_in[at(i + 1, j)] + h_in[at(i, j - 1)] + h_in[at(i, j + 1)] - 4.0 * h) / (params.cell * params.cell);
}

fn cell_position(i: i32, j: i32) -> vec2f {
    return params.origin + vec2f(f32(i), f32(j)) * params.cell;
}

// What the sphere s (centre, radius) pushes out of the column at p: its volume under the still
// water, spread over its footprint by a smooth kernel (zero with zero slope at its edge), and
// weighed by how near the surface its top is (a body deep down hardly stirs the surface).
fn displaced(s: vec4f, p: vec2f) -> f32 {
    let r = s.w;
    let cap = clamp(r - s.y, 0.0, 2.0 * r);
    let volume = PI * cap * cap * (3.0 * r - cap) / 3.0;
    let near = smoothstep(-0.3, 0.0, s.y + r);
    let reach = r + 0.04;
    let e = p - s.xz;
    let q = 1.0 - dot(e, e) / (reach * reach);
    if (q <= 0.0) {
        return 0.0;
    }
    return volume * near * 3.0 / (PI * reach * reach) * q * q;
}

@compute @workgroup_size(16, 16)
fn velocity_main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.dims.x || id.y >= params.dims.y) {
        return;
    }
    let i = i32(id.x);
    let j = i32(id.y);
    let k = at(i, j);
    var v = velocity[k] + (params.c2 * laplacian(i, j) - params.spring * h_in[k]) * params.dt;
    let p = cell_position(i, j);
    for (var d = 0u; d < params.drops; d++) {
        let q = params.drop[d];
        let e = p - q.xy;
        v -= q.w * exp(-dot(e, e) / (q.z * q.z));
    }
    velocity[k] = v * params.damping;
}

@compute @workgroup_size(16, 16)
fn height_main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.dims.x || id.y >= params.dims.y) {
        return;
    }
    let i = i32(id.x);
    let j = i32(id.y);
    let k = at(i, j);
    let p = cell_position(i, j);
    var moved = 0.0;
    for (var b = 0u; b < params.bodies; b++) {
        moved += displaced(params.before[b], p) - displaced(params.after[b], p);
    }
    moved += displaced(params.finger_before, p) - displaced(params.finger_after, p);
    let h = h_in[k] + velocity[k] * params.dt + params.diffusion * laplacian(i, j) * params.dt + params.coupling * moved;
    h_out[k] = clamp(h, -params.max_height, params.max_height);
}

// The surface's vertices (position, normal, uv: `Vertex`'s nine floats) from the heights.
@compute @workgroup_size(16, 16)
fn vertices_main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.dims.x || id.y >= params.dims.y) {
        return;
    }
    let i = i32(id.x);
    let j = i32(id.y);
    let k = at(i, j);
    let p = cell_position(i, j);
    let dx = (h_in[at(i + 1, j)] - h_in[at(i - 1, j)]) / (f32(min(i + 1, i32(params.dims.x) - 1) - max(i - 1, 0)) * params.cell);
    let dz = (h_in[at(i, j + 1)] - h_in[at(i, j - 1)]) / (f32(min(j + 1, i32(params.dims.y) - 1) - max(j - 1, 0)) * params.cell);
    let n = normalize(vec3f(-dx, 1.0, -dz));
    let o = k * 9u;
    vertices[o] = p.x;
    vertices[o + 1u] = h_in[k];
    vertices[o + 2u] = p.y;
    vertices[o + 3u] = 1.0;
    vertices[o + 4u] = n.x;
    vertices[o + 5u] = n.y;
    vertices[o + 6u] = n.z;
    vertices[o + 7u] = f32(i) / f32(params.dims.x - 1u);
    vertices[o + 8u] = f32(j) / f32(params.dims.y - 1u);
}
"#;

pub struct Water {
    heights: [wgpu::Buffer; 2],
    velocity: wgpu::Buffer,
    vertices: wgpu::Buffer,
    params: wgpu::Buffer,
    velocity_pipeline: wgpu::ComputePipeline,
    height_pipeline: wgpu::ComputePipeline,
    vertices_pipeline: wgpu::ComputePipeline,
    /// [k]: reads heights[k], writes heights[1 - k].
    groups: [wgpu::BindGroup; 2],
    /// Which heights buffer is current.
    current: usize,
    /// The simulation's time (s), and the bodies' spheres at it.
    pub time: f32,
    spheres: Vec<[f32; 4]>,
    rng: Rng,
    /// Where the next `advance` takes the finger's sphere (radius 0: no finger), from where the
    /// last one left it.
    pub finger: [f32; 4],
    finger_at: [f32; 4],
}

fn cells() -> u64 {
    (GRID[0] * GRID[1]) as u64
}

impl Water {
    pub fn new(device: &wgpu::Device) -> Self {
        let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra, mapped_at_creation: false })
        };
        let heights = [
            storage("NeuralFluid/WaterHeightsA", cells() * 4, wgpu::BufferUsages::COPY_SRC),
            storage("NeuralFluid/WaterHeightsB", cells() * 4, wgpu::BufferUsages::COPY_SRC),
        ];
        let velocity = storage("NeuralFluid/WaterVelocity", cells() * 4, wgpu::BufferUsages::empty());
        let vertices = storage("NeuralFluid/WaterVertices", cells() * 36, wgpu::BufferUsages::VERTEX);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("NeuralFluid/WaterSteps"),
            size: SLOT * (MAX_SUBSTEPS as u64 + 1),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("NeuralFluid/Water"), source: wgpu::ShaderSource::Wgsl(WATER_WGSL.into()) });
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let buffer = |read_only: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("NeuralFluid/Water"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<StepParams>() as u64) }),
                entry(1, buffer(true)),
                entry(2, buffer(false)),
                entry(3, buffer(false)),
                entry(4, buffer(false)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("NeuralFluid/Water"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = |entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("NeuralFluid/Water/{entry_point}")),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let group = |k: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("NeuralFluid/Water"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<StepParams>() as u64) }) },
                    wgpu::BindGroupEntry { binding: 1, resource: heights[k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: heights[1 - k].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: velocity.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vertices.as_entire_binding() },
                ],
            })
        };
        let groups = [group(0), group(1)];
        Self {
            velocity_pipeline: pipeline("velocity_main"),
            height_pipeline: pipeline("height_main"),
            vertices_pipeline: pipeline("vertices_main"),
            heights,
            velocity,
            vertices,
            params,
            groups,
            current: 0,
            time: 0.0,
            spheres: Vec::new(),
            rng: Rng::new(17),
            finger: [0.0; 4],
            finger_at: [0.0; 4],
        }
    }

    /// The surface's vertex buffer (laid out as `Vertex`), for `world::World::new`.
    pub fn vertex_buffer(&self) -> wgpu::Buffer {
        self.vertices.clone()
    }

    /// The current heights (f32 per cell, row by row along x), for the inputs and the dump.
    pub fn heights(&self) -> &wgpu::Buffer {
        &self.heights[self.current]
    }

    /// Still water at `time`, the bodies where `bodies` puts them; `seed` picks the drops.
    pub fn reset(&mut self, queue: &wgpu::Queue, time: f32, bodies: &[Body], seed: u64) {
        let zeros = vec![0u8; (cells() * 4) as usize];
        for b in self.heights.iter().chain([&self.velocity]) {
            queue.write_buffer(b, 0, &zeros);
        }
        self.time = time;
        self.spheres = spheres(bodies);
        self.rng = Rng::new(seed);
        self.finger_at = self.finger;
    }

    /// Heights given whole (a still frame's), at rest.
    pub fn set_heights(&mut self, queue: &wgpu::Queue, heights: &[f32]) {
        queue.write_buffer(&self.heights[self.current], 0, bytemuck::cast_slice(heights));
        queue.write_buffer(&self.velocity, 0, &vec![0u8; (cells() * 4) as usize]);
    }

    fn params(&self, dt: f32, old: &[[f32; 4]], new: &[[f32; 4]], drops: &[[f32; 4]], finger: [[f32; 4]; 2]) -> StepParams {
        let mut p = StepParams {
            dims: GRID,
            bodies: old.len().min(MAX_BODIES) as u32,
            drops: drops.len().min(MAX_DROPS) as u32,
            origin: [-POOL_HALF[0], -POOL_HALF[1]],
            cell: 2.0 * POOL_HALF[0] / (GRID[0] - 1) as f32,
            dt,
            c2: WAVE_SPEED * WAVE_SPEED,
            spring: SPRING,
            diffusion: DIFFUSION,
            damping: (-DAMPING * dt).exp(),
            coupling: COUPLING,
            max_height: MAX_HEIGHT,
            _pad: [0.0; 2],
            finger_before: finger[0],
            finger_after: finger[1],
            old: [[0.0; 4]; MAX_BODIES],
            new: [[0.0; 4]; MAX_BODIES],
            drop: [[0.0; 4]; MAX_DROPS],
        };
        for (k, s) in old.iter().take(MAX_BODIES).enumerate() {
            p.old[k] = *s;
        }
        for (k, s) in new.iter().take(MAX_BODIES).enumerate() {
            p.new[k] = *s;
        }
        for (k, d) in drops.iter().take(MAX_DROPS).enumerate() {
            p.drop[k] = *d;
        }
        p
    }

    /// Advance by `dt` (at most `MAX_SUBSTEPS` steps; the rest is dropped), the bodies moving as
    /// `script` moves them and the finger from where it was to `finger`, and write the surface's
    /// vertices. Returns the steps taken.
    pub fn advance(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, script: &Script, dt: f32) -> usize {
        let steps = ((dt / STEP).round() as usize).min(MAX_SUBSTEPS);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("NeuralFluid/Water") });
        let groups = GRID.map(|n| n.div_ceil(16));
        let (from, to) = (self.finger_at, self.finger);
        let finger = |k: usize| -> [f32; 4] {
            let a = k as f32 / steps.max(1) as f32;
            std::array::from_fn(|i| from[i] + (to[i] - from[i]) * a)
        };
        for s in 0..steps {
            let t = self.time + STEP;
            let new = spheres(&script.bodies(t));
            let old = if self.spheres.len() == new.len() { self.spheres.clone() } else { new.clone() };
            let mut drops = Vec::new();
            if script.drops > 0.0 && self.rng.chance(script.drops * STEP) {
                let x = self.rng.range(-POOL_HALF[0], POOL_HALF[0]);
                let z = self.rng.range(-POOL_HALF[1], POOL_HALF[1]);
                drops.push([x, z, self.rng.range(0.012, 0.025), script.drop_strength * self.rng.range(0.5, 1.0)]);
            }
            queue.write_buffer(&self.params, SLOT * s as u64, bytemuck::bytes_of(&self.params(STEP, &old, &new, &drops, [finger(s), finger(s + 1)])));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("NeuralFluid/WaterStep"), timestamp_writes: None });
            pass.set_bind_group(0, &self.groups[self.current], &[(SLOT * s as u64) as u32]);
            pass.set_pipeline(&self.velocity_pipeline);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
            pass.set_pipeline(&self.height_pipeline);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
            drop(pass);
            self.current = 1 - self.current;
            self.spheres = new;
            self.time = t;
        }
        if steps == 0 {
            self.spheres = spheres(&script.bodies(self.time));
        } else {
            self.finger_at = to;
        }
        self.encode_vertices(queue, &mut encoder);
        queue.submit(Some(encoder.finish()));
        steps
    }

    /// Write the surface's vertices from the current heights (after `set_heights`).
    pub fn write_vertices(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("NeuralFluid/WaterVertices") });
        self.encode_vertices(queue, &mut encoder);
        queue.submit(Some(encoder.finish()));
    }

    fn encode_vertices(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let slot = SLOT * MAX_SUBSTEPS as u64;
        queue.write_buffer(&self.params, slot, bytemuck::bytes_of(&self.params(STEP, &[], &[], &[], [[0.0; 4]; 2])));
        let groups = GRID.map(|n| n.div_ceil(16));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("NeuralFluid/WaterVertices"), timestamp_writes: None });
        pass.set_bind_group(0, &self.groups[self.current], &[slot as u32]);
        pass.set_pipeline(&self.vertices_pipeline);
        pass.dispatch_workgroups(groups[0], groups[1], 1);
    }
}

/// The finger's radius (m), its centre's height in the water and lifted out (where it pushes
/// nothing), how fast it wades across (m/s) and dips in and out (m/s), and how long the pointer
/// may rest before it lifts out (s).
pub const FINGER_RADIUS: f32 = 0.05;
const FINGER_DEPTH: f32 = -0.035;
const FINGER_LIFTED: f32 = 0.2;
const FINGER_SPEED: f32 = 1.2;
const FINGER_DIP: f32 = 0.5;
const FINGER_REST: f32 = 0.6;

/// A fingertip the pointer drags through the water (`Water::finger`): dipped in while the pointer
/// moves over the pool, wading after it no faster than `FINGER_SPEED` (a flick leaves a wake,
/// not a jump), lifted out when the pointer leaves the pool or rests.
pub struct Finger {
    pub sphere: [f32; 4],
    rest: f32,
}

impl Default for Finger {
    fn default() -> Self {
        Self { sphere: [0.0, FINGER_LIFTED, 0.0, FINGER_RADIUS], rest: f32::INFINITY }
    }
}

impl Finger {
    /// Follow the pointer's point on the still water (`None`: off the pool, or the pointer busy
    /// turning the camera) for `dt`; `moved`: the pointer moved this frame.
    pub fn follow(&mut self, target: Option<[f32; 2]>, moved: bool, dt: f32) {
        self.rest = if moved { 0.0 } else { self.rest + dt };
        let s = &mut self.sphere;
        let lifted = s[1] >= FINGER_LIFTED - 1e-4;
        if let Some([x, z]) = target {
            let (dx, dz) = (x - s[0], z - s[2]);
            let d = (dx * dx + dz * dz).sqrt();
            if lifted {
                (s[0], s[2]) = (x, z);
            } else if d > 0.0 {
                let k = (FINGER_SPEED * dt / d).min(1.0);
                s[0] += dx * k;
                s[2] += dz * k;
            }
        }
        let goal = if target.is_some() && self.rest < FINGER_REST { FINGER_DEPTH } else { FINGER_LIFTED };
        let step = FINGER_DIP * dt;
        s[1] = if goal < s[1] { (s[1] - step).max(goal) } else { (s[1] + step).min(goal) };
    }
}

fn spheres(bodies: &[Body]) -> Vec<[f32; 4]> {
    bodies
        .iter()
        .map(|b| {
            let (c, r) = b.displacement_sphere();
            [c[0], c[1], c[2], r]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn water_wgsl_is_valid() {
        let module = naga::front::wgsl::parse_str(super::WATER_WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(super::WATER_WGSL)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("valid WGSL");
    }

    #[test]
    fn finger_dips_in_wades_and_lifts_out() {
        use super::*;
        let mut f = Finger::default();
        f.follow(Some([0.3, 0.1]), true, 1.0 / 60.0);
        assert_eq!((f.sphere[0], f.sphere[2]), (0.3, 0.1), "lifted out, it goes straight to the pointer");
        for _ in 0..60 {
            f.follow(Some([0.3, 0.1]), true, 1.0 / 60.0);
        }
        assert_eq!(f.sphere[1], FINGER_DEPTH);
        f.follow(Some([1.0, 0.1]), true, 1.0 / 60.0);
        assert!((f.sphere[0] - (0.3 + FINGER_SPEED / 60.0)).abs() < 1e-5, "in the water, it wades");
        for _ in 0..120 {
            f.follow(Some([1.0, 0.1]), false, 1.0 / 60.0);
        }
        assert_eq!(f.sphere[1], FINGER_LIFTED, "a resting pointer lifts it out");
    }

    #[test]
    fn step_params_match_wgsl_size() {
        // 4 vec4-sized rows of scalars, the finger's 2 vec4s, then 16 + 16 + 4 vec4s
        assert_eq!(std::mem::size_of::<super::StepParams>(), 16 * 4 + 16 * 2 + 16 * 36);
        assert!(std::mem::size_of::<super::StepParams>() as u64 <= super::SLOT);
    }
}
