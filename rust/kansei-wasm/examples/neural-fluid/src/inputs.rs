//! The network's inputs: the two layers `world::World` draws, at the network's resolution, and
//! the water's heights, packed by one compute pass into a tensor of `CHANNELS` channels, four to
//! a `vec4<f32>`, group by group (`[group][y][x]`), each normalised by the statistics the network
//! was trained with (`unet::Network::mean`, `inv_std`; none for the dump).
//!
//! Where the view ray meets the water first, the opaque layer is read where the ray, bent by the
//! water's surface, lands (marched in screen space against the opaque layer's positions; the
//! straight ray's point when the march leaves the screen or something above the water hides the
//! landing): groups 0 to 3, 5, 7 and 9 describe the surface seen through the water.
//!
//! | group | channels |
//! |---|---|
//! | 0 | opaque layer's world position (0 for the sky), glass's index of refraction less 1 (0 elsewhere) |
//! | 1 | its world normal, a metal's or glass's roughness |
//! | 2 | its surface, one-hot: tiles, stone, clay, metal |
//! | 3 | glass (one-hot), albedo (the mosaic's and pavers' patterns; a metal's F0; glass's tint) |
//! | 4 | water mask (the surface in front of the opaque layer), the water's normal there |
//! | 5 | the view ray's path through the water to the opaque layer (m); the water's depth over the opaque point (the height field at its x, z, less its height); the height field's normal there (x, z) |
//! | 6 | view direction (world), the light's radius |
//! | 7 | direction to the light from the opaque point, and its distance |
//! | 8 | direction to the light from the water's surface, and its distance |
//! | 9 | where the line from an underwater opaque point to the light meets the still water's level: the height field's normal there (x, z) and height, and the line's length under water (0 above water) |
//! | 10 | the height field's curvature (its Laplacian, 1/m) there, over 1 and over 3 cells; whether the bent view ray landed (1) or the straight ray's point stands in (0, and 0 off the water); how far the bending moved the point seen (m) |
//!
//! These are positions, directions and ids: nothing is lit, shadowed or reflected, and no light
//! is refracted (the bent view ray only picks which surface the pixel describes).

use bytemuck::{Pod, Zeroable};
use kansei_core::cameras::Camera;
use kansei_core::renderers::{GBuffer, Renderer};

use crate::scene::{Light, GRID, POOL_HALF};
use crate::world::World;

pub const CHANNELS: usize = 44;
pub const GROUPS: usize = CHANNELS / 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackParams {
    inv_view_proj: [[f32; 4]; 4],
    view_proj: [[f32; 4]; 4],
    camera: [f32; 4],
    light: [f32; 4],
    grid: [f32; 4],
    dims: [u32; 4],
}

pub const PACK_WGSL: &str = r#"
struct Pack {
    inv_view_proj: mat4x4f,
    view_proj: mat4x4f,
    camera: vec4f,
    light: vec4f,
    // origin x, origin z, cell, pool half x
    grid: vec4f,
    // width, height, grid columns, grid rows
    dims: vec4u,
};
@group(0) @binding(0) var<uniform> pack: Pack;
@group(0) @binding(1) var a_position: texture_2d<f32>;
@group(0) @binding(2) var a_normal: texture_2d<f32>;
@group(0) @binding(3) var a_albedo: texture_2d<f32>;
@group(0) @binding(4) var b_position: texture_2d<f32>;
@group(0) @binding(5) var b_normal: texture_2d<f32>;
@group(0) @binding(6) var<storage, read> heights: array<f32>;
// mean then 1 / std, a vec4 per group each
@group(0) @binding(7) var<storage, read> norm: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> tensor: array<vec4f>;
@group(0) @binding(9) var a_spare: texture_2d<f32>;

const POOL_HALF_Z: f32 = KANSEI_POOL_HALF_Z;

fn height_at(i: i32, j: i32) -> f32 {
    let n = vec2i(pack.dims.zw);
    return heights[u32(clamp(j, 0, n.y - 1) * n.x + clamp(i, 0, n.x - 1))];
}

// The height field at (x, z), bilinear.
fn height(p: vec2f) -> f32 {
    let g = (p - pack.grid.xy) / pack.grid.z;
    let i = floor(g);
    let f = g - i;
    let a = i32(i.x);
    let b = i32(i.y);
    return mix(mix(height_at(a, b), height_at(a + 1, b), f.x), mix(height_at(a, b + 1), height_at(a + 1, b + 1), f.x), f.y);
}

// The height field's Laplacian at (x, z) over `s` (m).
fn curvature(e: vec2f, s: f32) -> f32 {
    return (height(e + vec2f(s, 0.0)) + height(e - vec2f(s, 0.0)) + height(e + vec2f(0.0, s)) + height(e - vec2f(0.0, s)) - 4.0 * height(e)) / (s * s);
}

// Water's index of refraction; the bent ray's march: steps, their length (m), bisections.
const WATER_IOR: f32 = 1.333;
const MARCH_STEPS: i32 = 72;
const MARCH_STEP: f32 = 0.03;
const MARCH_BISECT: i32 = 6;

// The pixel (or -1) a world point projects to, and its distance from the camera.
fn project(q: vec3f) -> vec2i {
    let clip = pack.view_proj * vec4f(q, 1.0);
    if (clip.w <= 1e-4) {
        return vec2i(-1);
    }
    let ndc = clip.xy / clip.w;
    let px = vec2f((ndc.x * 0.5 + 0.5) * f32(pack.dims.x), (0.5 - ndc.y * 0.5) * f32(pack.dims.y));
    if (px.x < 0.0 || px.y < 0.0 || px.x >= f32(pack.dims.x) || px.y >= f32(pack.dims.y)) {
        return vec2i(-1);
    }
    return vec2i(px);
}

// Whether the bent ray at q has gone behind what the opaque layer shows at q's pixel: 1 behind
// an underwater surface, 0 not yet, -1 hidden by something above the water or off the screen.
fn behind(q: vec3f, c: vec2i) -> i32 {
    if (c.x < 0) {
        return -1;
    }
    let s = textureLoad(a_position, c, 0);
    if (u32(round(s.w)) == 0u) {
        return 0;
    }
    if (distance(q, pack.camera.xyz) < distance(s.xyz, pack.camera.xyz)) {
        return 0;
    }
    return select(-1, 1, s.y < 0.01);
}

// Where the view ray, bent at the water's surface point w (normal wn), lands on the opaque layer:
// its pixel and the length under water, or a pixel of -1.
fn land(w: vec3f, wn: vec3f, view: vec3f) -> vec3f {
    var n = normalize(wn);
    if (dot(n, view) > 0.0) {
        n = -n;
    }
    let r = refract(view, n, 1.0 / WATER_IOR);
    if (dot(r, r) < 0.5) {
        return vec3f(-1.0);
    }
    var t0 = 0.0;
    for (var k = 1; k <= MARCH_STEPS; k++) {
        let t = f32(k) * MARCH_STEP;
        let q = w + r * t;
        let b = behind(q, project(q));
        if (b < 0) {
            return vec3f(-1.0);
        }
        if (b > 0) {
            var lo = t0;
            var hi = t;
            for (var i = 0; i < MARCH_BISECT; i++) {
                let mid = 0.5 * (lo + hi);
                let m = w + r * mid;
                if (behind(m, project(m)) > 0) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let c = project(w + r * hi);
            if (c.x < 0) {
                return vec3f(-1.0);
            }
            return vec3f(vec2f(c), hi);
        }
        t0 = t;
    }
    return vec3f(-1.0);
}

fn put(g: u32, pixel: u32, v: vec4f) {
    let count = pack.dims.x * pack.dims.y;
    tensor[g * count + pixel] = (v - norm[g]) * norm[KANSEI_GROUPS + g];
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= pack.dims.x || id.y >= pack.dims.y) {
        return;
    }
    let pixel = id.y * pack.dims.x + id.x;
    var c = vec2i(id.xy);
    let b_p = textureLoad(b_position, c, 0);
    let b_n = textureLoad(b_normal, c, 0);

    // the view ray through the pixel's centre
    let ndc = vec2f((f32(id.x) + 0.5) / f32(pack.dims.x) * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) / f32(pack.dims.y) * 2.0);
    let far = pack.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let view = normalize(far.xyz / far.w - pack.camera.xyz);

    // the water in front of the opaque layer, and the opaque point the straight ray meets
    let straight = textureLoad(a_position, c, 0);
    let d_straight = select(1e9, distance(straight.xyz, pack.camera.xyz), u32(round(straight.w)) > 0u);
    let d_water = distance(b_p.xyz, pack.camera.xyz);
    let water = select(0.0, 1.0, b_p.w > 0.5 && d_water < d_straight - 1e-3);

    // seen through the water: the surface the bent ray lands on
    var landed = 0.0;
    var under = 0.0;
    if (water > 0.5) {
        let l = land(b_p.xyz, b_n.xyz, view);
        if (l.x >= 0.0) {
            c = vec2i(l.xy);
            landed = 1.0;
            under = l.z;
        }
    }
    let a_p = textureLoad(a_position, c, 0);
    let a_n = textureLoad(a_normal, c, 0);
    let a_s = textureLoad(a_spare, c, 0);
    let a_c = textureLoad(a_albedo, c, 0);

    let id_ = u32(round(a_p.w));
    let geometry = select(0.0, 1.0, id_ > 0u);
    let p = a_p.xyz * geometry;
    let n = a_n.xyz * geometry;
    let d_opaque = select(1e9, distance(p, pack.camera.xyz), id_ > 0u);

    var onehot = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    if (id_ > 0u && id_ <= 5u) {
        onehot[id_] = 1.0;
    }

    // the water over the opaque point: its depth there and the field's normal
    var depth = 0.0;
    var n_above = vec2f(0.0);
    let inside = abs(p.x) <= pack.grid.w && abs(p.z) <= POOL_HALF_Z && geometry > 0.5;
    if (inside) {
        depth = clamp(height(p.xz) - p.y, -1.0, 1.0);
        let e = pack.grid.z;
        let dx = (height(p.xz + vec2f(e, 0.0)) - height(p.xz - vec2f(e, 0.0))) / (2.0 * e);
        let dz = (height(p.xz + vec2f(0.0, e)) - height(p.xz - vec2f(0.0, e))) / (2.0 * e);
        n_above = normalize(vec3f(-dx, 1.0, -dz)).xz;
    }
    let path = select(0.0, min(select(d_opaque - d_water, under, landed > 0.5), 3.0), water > 0.5);
    let shift = select(0.0, min(distance(p, straight.xyz), 1.0), landed > 0.5);

    // the line from an underwater opaque point toward the light, where it meets the still water
    var entry = vec4f(0.0);
    var focus = vec2f(0.0);
    let l = normalize(pack.light.xyz - p);
    if (inside && depth > 0.005 && l.y > 0.05) {
        let along = -p.y / l.y;
        let e = p.xz + l.xz * along;
        if (abs(e.x) <= pack.grid.w && abs(e.y) <= POOL_HALF_Z) {
            let s = pack.grid.z;
            let ex = (height(e + vec2f(s, 0.0)) - height(e - vec2f(s, 0.0))) / (2.0 * s);
            let ez = (height(e + vec2f(0.0, s)) - height(e - vec2f(0.0, s))) / (2.0 * s);
            entry = vec4f(normalize(vec3f(-ex, 1.0, -ez)).xz, height(e), along);
            focus = vec2f(curvature(e, s), curvature(e, 3.0 * s));
        }
    }

    let to_light = pack.light.xyz - p;
    let l_opaque = select(vec4f(0.0), vec4f(normalize(to_light), length(to_light)), geometry > 0.5);
    let to_light_w = pack.light.xyz - b_p.xyz;
    let l_water = select(vec4f(0.0), vec4f(normalize(to_light_w), length(to_light_w)), water > 0.5);

    put(0u, pixel, vec4f(p, a_s.x * geometry));
    put(1u, pixel, vec4f(n, a_n.w * geometry));
    put(2u, pixel, vec4f(onehot[1], onehot[2], onehot[3], onehot[4]));
    put(3u, pixel, vec4f(onehot[5], a_c.rgb * geometry));
    put(4u, pixel, vec4f(water, b_n.xyz * water));
    put(5u, pixel, vec4f(path, depth, n_above));
    put(6u, pixel, vec4f(view, pack.light.w));
    put(7u, pixel, l_opaque);
    put(8u, pixel, l_water);
    put(9u, pixel, entry);
    put(10u, pixel, vec4f(focus, landed, shift));
}
"#;

fn pack_wgsl() -> String {
    PACK_WGSL.replace("KANSEI_POOL_HALF_Z", &format!("{:?}", POOL_HALF[1])).replace("KANSEI_GROUPS", &format!("{GROUPS}u"))
}

/// The layers' GBuffers and the packing pass, at one resolution.
pub struct Inputs {
    pub width: u32,
    pub height: u32,
    pub opaque: GBuffer,
    pub water: GBuffer,
    params: wgpu::Buffer,
    norm: wgpu::Buffer,
    /// The packed, normalised inputs (`GROUPS × height × width` vec4s).
    pub tensor: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    group: Option<wgpu::BindGroup>,
    heights_id: Option<wgpu::Buffer>,
}

impl Inputs {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let params = device.create_buffer(&wgpu::BufferDescriptor { label: Some("NeuralFluid/Pack"), size: std::mem::size_of::<PackParams>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let norm = device.create_buffer(&wgpu::BufferDescriptor { label: Some("NeuralFluid/InputNorm"), size: (GROUPS * 2 * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let tensor = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("NeuralFluid/InputTensor"),
            size: (GROUPS as u64) * width as u64 * height as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("NeuralFluid/Pack"), source: wgpu::ShaderSource::Wgsl(pack_wgsl().into()) });
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let texture = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let storage = |read_only: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("NeuralFluid/Pack"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, texture),
                entry(2, texture),
                entry(3, texture),
                entry(4, texture),
                entry(5, texture),
                entry(6, storage(true)),
                entry(7, storage(true)),
                entry(8, storage(false)),
                entry(9, texture),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("NeuralFluid/Pack"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("NeuralFluid/Pack"), layout: Some(&pipeline_layout), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        Self {
            width,
            height,
            opaque: GBuffer::new(device, width, height, 1),
            water: GBuffer::new(device, width, height, 1),
            params,
            norm,
            tensor,
            pipeline,
            layout,
            group: None,
            heights_id: None,
        }
    }

    /// Normalise by these (per channel; the identity for the dump).
    pub fn set_normalisation(&self, queue: &wgpu::Queue, mean: &[f32], inv_std: &[f32]) {
        let data: Vec<f32> = mean.iter().chain(inv_std).copied().collect();
        queue.write_buffer(&self.norm, 0, bytemuck::cast_slice(&data));
    }

    /// Draw both layers from `camera` and pack them with `heights` and `light`.
    pub fn render(&mut self, renderer: &mut Renderer, world: &mut World, camera: &mut Camera, heights: &wgpu::Buffer, light: &Light) {
        renderer.render_scene_offscreen(&mut world.opaque, camera, &self.opaque);
        renderer.render_scene_offscreen(&mut world.water, camera, &self.water);
        let device = renderer.device();
        if self.heights_id.as_ref() != Some(heights) {
            self.group = None;
        }
        if self.group.is_none() {
            self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("NeuralFluid/Pack"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.opaque.color_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.opaque.normal_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.opaque.albedo_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.water.color_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.water.normal_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: heights.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.norm.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.tensor.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&self.opaque.emissive_view) },
                ],
            }));
            self.heights_id = Some(heights.clone());
        }
        let vp = camera.projection_matrix.to_glam() * camera.view_matrix.to_glam();
        let c = camera.position();
        let p = PackParams {
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            view_proj: vp.to_cols_array_2d(),
            camera: [c.x, c.y, c.z, 1.0],
            light: [light.position[0], light.position[1], light.position[2], light.radius],
            grid: [-POOL_HALF[0], -POOL_HALF[1], 2.0 * POOL_HALF[0] / (GRID[0] - 1) as f32, POOL_HALF[0]],
            dims: [self.width, self.height, GRID[0], GRID[1]],
        };
        let queue = renderer.queue();
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("NeuralFluid/Pack") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("NeuralFluid/Pack"), timestamp_writes: kansei_core::profiling::gpu_pass("NeuralFluid/Pack").as_ref().map(kansei_core::profiling::PassStamp::compute) });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, self.group.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn channels_match_the_python_side() {
        let py = include_str!("../training/nf/data.py");
        let line = py.lines().find(|l| l.starts_with("CHANNELS = ")).expect("CHANNELS in data.py");
        assert_eq!(line["CHANNELS = ".len()..].trim().parse::<usize>().unwrap(), super::CHANNELS);
    }

    #[test]
    fn pack_wgsl_is_valid() {
        let code = super::pack_wgsl();
        let module = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("valid WGSL");
    }

    #[test]
    fn pack_params_size() {
        // two matrices, then four vec4s, as `Pack` lays them out
        assert_eq!(std::mem::size_of::<super::PackParams>(), 2 * 64 + 16 * 4);
    }
}
