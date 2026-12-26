//! Many small lights with ray-traced soft shadows: [`RtLocalLightsEffect`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::cameras::Camera;
use crate::postprocessing::PostProcessingEffect;
use crate::renderers::GBuffer;

use super::{RtBackend, RtGridHandle, RT_OPAQUE_WGSL};

/// The lights that may reach one tile of 8 x 8 pixels; past it the rest are left out there (the
/// tile view shows how many do).
pub const RT_LOCAL_TILE_LIGHTS: usize = 64;

const COMMON_WGSL: &str = include_str!("shaders/rt_local_lights.wgsl");

pub(crate) fn trace_wgsl(backend: RtBackend) -> String {
    super::hoist_wgsl_enables(&format!(
        "{}\n{}\n{RT_OPAQUE_WGSL}\n{COMMON_WGSL}\n{}",
        backend.wgsl(),
        backend.bindings_wgsl(1, 0),
        include_str!("shaders/rt_local_lights_trace.wgsl")
    ))
}

pub(crate) fn filter_wgsl() -> String {
    format!("{COMMON_WGSL}\n{}", include_str!("shaders/rt_local_lights_filter.wgsl"))
}

pub(crate) fn composite_wgsl() -> String {
    format!("{COMMON_WGSL}\n{}", include_str!("shaders/rt_local_lights_composite.wgsl"))
}

/// A small light: a sphere that shines all round, or in a cone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtLocalLight {
    pub position: Vec3,
    /// Its colour times its intensity (cd). A lamp of a bulb of `radius` r and radiance L (cd/m²)
    /// is π r² L.
    pub color: [f32; 3],
    /// The emitter's radius (m): its shadows' softness.
    pub radius: f32,
    /// Where its light fades to nothing (m), smoothly; the fewer lights reach a tile the cheaper.
    pub range: f32,
    /// How far from its centre its rays stop (m; at least `radius`): the lamp's own glass and
    /// fitting, if they are in the grid.
    pub clearance: f32,
    /// The way a cone's light travels and its half angles (radians): full strength within the
    /// inner, none past the outer. `None` shines all round.
    pub cone: Option<(Vec3, f32, f32)>,
}

impl RtLocalLight {
    /// A bulb that shines all round: its colour times its intensity (cd), its radius (m); it
    /// reaches 3 m (`with_range`).
    pub fn bulb(position: Vec3, color: [f32; 3], radius: f32) -> Self {
        Self { position, color, radius, range: 3.0, clearance: radius, cone: None }
    }

    pub fn with_range(self, range: f32) -> Self {
        Self { range, ..self }
    }

    pub fn with_clearance(self, clearance: f32) -> Self {
        Self { clearance, ..self }
    }

    pub fn with_cone(self, direction: Vec3, inner: f32, outer: f32) -> Self {
        Self { cone: Some((direction, inner, outer)), ..self }
    }
}

/// A ball of clear glass (a grid surface made `RtSurface::glass`, which the rays pass): the lights
/// cast its shadow with the bright focus a ball lens makes, from a table, up to twelve radii behind
/// it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtGlassSphere {
    pub centre: Vec3,
    pub radius: f32,
    /// The share of the light left after crossing it.
    pub tint: [f32; 3],
}

/// What the effect shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RtLocalLightsView {
    /// The lit image.
    #[default]
    Lit,
    /// The share of their light that arrives (white all of it, black none).
    Arrives,
    /// Their light alone.
    Direct,
    /// How many lights reach each tile (red 32, yellow 64).
    Tiles,
}

/// The WGSL `LocalParams`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsGpu {
    inv_proj: [f32; 16],
    inv_view: [f32; 16],
    prev_view_proj: [f32; 16],
    full_size: [f32; 2],
    trace_size: [f32; 2],
    frame: u32,
    downscale: u32,
    num_lights: u32,
    num_spheres: u32,
    flags: u32,
    rays: u32,
    view: u32,
    step_width: u32,
    temporal_alpha: f32,
    max_history: f32,
    phi_depth: f32,
    phi_normal: f32,
    intensity: f32,
    mirror: f32,
    phi_share: f32,
    pad0: f32,
}

/// The WGSL `LocalLight`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub(super) struct LightGpu {
    position: [f32; 3],
    radius: f32,
    color: [f32; 3],
    range: f32,
    direction: [f32; 3],
    cos_outer: f32,
    cos_inner: f32,
    clearance: f32,
    pad: [f32; 2],
}

/// The WGSL `LocalSphere`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct SphereGpu {
    centre: [f32; 3],
    radius: f32,
    tint: [f32; 3],
    pad: f32,
}

/// The WGSL structs' sizes, for the tests.
#[cfg(test)]
pub(crate) fn gpu_sizes() -> [usize; 3] {
    [std::mem::size_of::<ParamsGpu>(), std::mem::size_of::<LightGpu>(), std::mem::size_of::<SphereGpu>()]
}

impl From<&RtLocalLight> for LightGpu {
    fn from(l: &RtLocalLight) -> Self {
        let (direction, inner, outer) = l.cone.map_or((Vec3::NEG_Y, 0.0, -2.0), |(d, inner, outer)| (d.normalize_or(Vec3::NEG_Y), inner.cos(), outer.cos()));
        Self {
            position: l.position.to_array(),
            radius: l.radius.max(1e-4),
            color: l.color,
            range: l.range.max(1e-3),
            direction: direction.to_array(),
            cos_outer: outer,
            cos_inner: inner,
            clearance: l.clearance.max(0.0),
            pad: [0.0; 2],
        }
    }
}

// the glass ball's table (rt_local_lights.wgsl): across 0 to 2 radii, behind 0 to 12 (by the
// square root), blurred by 0.04, 0.12, 0.36 and 1.08 radii
const TABLE_X: usize = 64;
const TABLE_Z: usize = 32;
const TABLE_BLURS: [f32; 4] = [0.04, 0.12, 0.36, 1.08];
const SPHERE_REACH: f32 = 12.0;

/// How a beam falls behind a ball of glass of index `ior` (its radius 1), in a plane across the
/// beam `z` behind its centre: for `bins` rings of equal width out to `reach` radii, the light that
/// went through the glass and the light that went past it, over the open beam's.
fn behind_a_ball(ior: f32, z: f32, bins: usize, reach: f32) -> Vec<[f32; 2]> {
    const RAYS: usize = 8192;
    let ring = |k: usize| {
        let (a, b) = (k as f32 / bins as f32 * reach, (k + 1) as f32 / bins as f32 * reach);
        b * b - a * a
    };
    let mut through = vec![0.0f32; bins];
    for k in 0..RAYS {
        // rays of equal shares of the disk's area
        let h2 = (k as f32 + 0.5) / RAYS as f32;
        let (sin_i, cos_i) = (h2.sqrt(), (1.0 - h2).sqrt());
        let sin_t = sin_i / ior;
        let cos_t = (1.0 - sin_t * sin_t).sqrt();
        let (rs, rp) = ((cos_i - ior * cos_t) / (cos_i + ior * cos_t), (ior * cos_i - cos_t) / (ior * cos_i + cos_t));
        let pass = 1.0 - 0.5 * (rs * rs + rp * rp);
        // in the ray's plane, the beam along +x: in at pi - i round the ball, out after a chord of
        // pi - 2 t, turned toward the axis by 2 (i - t)
        let (i, t) = (sin_i.asin(), sin_t.asin());
        let out = 2.0 * t - i;
        let (x, y) = (out.cos(), out.sin());
        let turn = 2.0 * (i - t);
        // (the outermost are turned back past a right angle and never reach the plane)
        if turn >= std::f32::consts::FRAC_PI_2 {
            continue;
        }
        if x > z {
            // (not out yet at this plane: nothing there but the ball)
            continue;
        }
        let land = (y - (z - x) * turn.tan()).abs();
        let bin = (land / reach * bins as f32) as usize;
        if bin < bins {
            through[bin] += pass * pass / RAYS as f32;
        }
    }
    (0..bins).map(|k| [through[k] / ring(k), if (k as f32 + 0.5) / bins as f32 * reach > 1.0 { 1.0 } else { 0.0 }]).collect()
}

/// The table `localTable` holds, for glass of index `ior`.
pub(crate) fn sphere_table(ior: f32) -> Vec<[f32; 2]> {
    const FINE: usize = 192;
    const FINE_REACH: f32 = 5.0;
    let planes: Vec<Vec<[f32; 2]>> = (0..TABLE_Z)
        .map(|z| {
            let s = (z as f32 + 0.5) / TABLE_Z as f32;
            behind_a_ball(ior, s * s * SPHERE_REACH, FINE, FINE_REACH)
        })
        .collect();
    let mut table = Vec::with_capacity(TABLE_X * TABLE_Z * TABLE_BLURS.len());
    for blur in TABLE_BLURS {
        for plane in &planes {
            for x in 0..TABLE_X {
                let at = (x as f32 + 0.5) / TABLE_X as f32 * 2.0;
                // the mean over the disk the light's size blurs a point to
                const SPOTS: usize = 96;
                let mut sum = [0.0f32; 2];
                for k in 0..SPOTS {
                    let r = blur * ((k as f32 + 0.5) / SPOTS as f32).sqrt();
                    let a = k as f32 * 2.399_963;
                    let d = ((at + r * a.cos()).powi(2) + (r * a.sin()).powi(2)).sqrt();
                    let bin = (d / FINE_REACH * FINE as f32) as usize;
                    let v = plane.get(bin).copied().unwrap_or([0.0, 1.0]);
                    sum = [sum[0] + v[0], sum[1] + v[1]];
                }
                table.push(sum.map(|s| s / SPOTS as f32));
            }
        }
    }
    table
}

const FLAG_HISTORY: u32 = 1;
const FLAG_ALL_SURFACES: u32 = 2;
const ITERATIONS: usize = 4;

struct Targets {
    size: (u32, u32),
    trace_size: (u32, u32),
    /// this frame's lights seen and drawn, and the guide
    raw: [wgpu::TextureView; 3],
    /// the accumulated ones, ping-ponged by frame
    history: [[wgpu::TextureView; 3]; 2],
    /// the wavelet's ping-pong
    filtered: [[wgpu::TextureView; 2]; 2],
}

struct Gpu {
    /// the trace, the temporal pass and the composite's (0), then each wavelet step's
    params: Vec<wgpu::Buffer>,
    lights: wgpu::Buffer,
    spheres: wgpu::Buffer,
    table: wgpu::Buffer,
    trace_bgl: wgpu::BindGroupLayout,
    grid_bgl: wgpu::BindGroupLayout,
    temporal_bgl: wgpu::BindGroupLayout,
    atrous_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    grid_group: Option<(u64, wgpu::BindGroup)>,
    targets: Option<Targets>,
    backend: RtBackend,
}

/// The light of many small lamps (`set_lights`: bulbs, tubes as rows of them, glowing things;
/// hundreds), each with its soft ray-traced shadow, on the surfaces whose material leaves its
/// direct light to the ray-traced effects (`RT_SHADOWS_GBUFFER_WGSL`'s `kansei_gbuffer_out_rt_lit`),
/// beside [`super::RtShadowsEffect`], which traces every one of its up to eight lights at every
/// pixel. Here the cost hardly grows with the lights: each tile lists those that reach it, the sum
/// of their light with nothing in the way is exact at every pixel (Lambert and GGX), and `rays`
/// shadow rays a texel, toward lights drawn at random by the share of the light they give there,
/// find the share of it that arrives, accumulated over frames and filtered. Where every light is
/// seen or none is, the result has no noise.
///
/// `set_glass_spheres` gives the shadow and the bright focus of balls of clear glass, from a table.
/// Its lights are its own: they are not in the scene's lights, the shadow maps, the voxel GI or
/// the fog. Off until it has lights. Put it beside `RtShadowsEffect`, before the GI.
pub struct RtLocalLightsEffect {
    pub enabled: bool,
    pub view: RtLocalLightsView,
    /// Trace one texel in each 2 x 2 (true, the default) or every pixel.
    pub half_resolution: bool,
    /// Shadow rays a texel (1 to 8).
    pub rays: u32,
    /// Light the surfaces whose material lit itself too (a room past the grid's box): Lambert on
    /// their albedo, without shadows. Off by default.
    pub all_surfaces: bool,
    /// On reflective surfaces (`kansei_gbuffer_out_specular`) the lamps' highlights are added where
    /// they are rougher than this; smoother ones see the lamps themselves in their traced
    /// reflections.
    pub mirror_roughness: f32,
    /// The temporal blend's floor, the longest history, and the wavelet's edge stops: depth,
    /// normal, and how many times its remaining error the share may differ.
    pub temporal_alpha: f32,
    pub max_history: f32,
    pub phi_depth: f32,
    pub phi_normal: f32,
    pub phi_share: f32,
    /// Wavelet steps (0 to 4).
    pub iterations: u32,
    /// Scale of their light (1 is physical).
    pub intensity: f32,
    grid: RtGridHandle,
    lights: Vec<LightGpu>,
    spheres: Vec<SphereGpu>,
    table: Vec<[f32; 2]>,
    frame: u32,
    prev_view_proj: Option<glam::Mat4>,
    last_camera_frame: Option<u32>,
    gpu: Option<Gpu>,
    bind_groups: crate::renderers::BindGroupCache,
}

impl RtLocalLightsEffect {
    /// Shadows traced through `grid` (`SceneRtGrid::handle`).
    pub fn new(grid: RtGridHandle) -> Self {
        Self {
            enabled: true,
            view: RtLocalLightsView::Lit,
            half_resolution: true,
            rays: 2,
            all_surfaces: false,
            mirror_roughness: 0.1,
            temporal_alpha: 0.06,
            max_history: 32.0,
            phi_depth: 1.0,
            phi_normal: 32.0,
            phi_share: 4.0,
            iterations: 3,
            intensity: 1.0,
            grid,
            lights: Vec::new(),
            spheres: Vec::new(),
            table: Vec::new(),
            frame: 0,
            prev_view_proj: None,
            last_camera_frame: None,
            gpu: None,
            bind_groups: Default::default(),
        }
    }

    /// The lamps, each frame they change; dark ones (a lamp off) cost nothing.
    pub fn set_lights<'a>(&mut self, lights: impl IntoIterator<Item = &'a RtLocalLight>) {
        self.lights.clear();
        self.lights.extend(lights.into_iter().filter(|l| l.color.iter().any(|c| *c > 0.0)).map(LightGpu::from));
    }

    /// The lamps that shine (those of `set_lights` that aren't dark).
    pub fn light_count(&self) -> usize {
        self.lights.len()
    }

    /// The balls of clear glass of index `ior` near the lights, each frame they move.
    pub fn set_glass_spheres(&mut self, ior: f32, spheres: &[RtGlassSphere]) {
        if self.table.is_empty() && !spheres.is_empty() {
            self.table = sphere_table(ior);
            // (made with the table: again with it)
            self.gpu = None;
        }
        self.spheres.clear();
        self.spheres.extend(spheres.iter().map(|s| SphereGpu { centre: s.centre.to_array(), radius: s.radius.max(1e-4), tint: s.tint, pad: 0.0 }));
    }

    /// Start the accumulation over (after a cut).
    pub fn reset_history(&mut self) {
        self.prev_view_proj = None;
    }

    fn init_gpu(&mut self, device: &wgpu::Device) {
        use wgpu::util::DeviceExt;
        let compute = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: compute, ty, count: None };
        let uniform = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let storage_ro = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let d2 = wgpu::TextureViewDimension::D2;
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: d2, multisampled: false };
        let depth = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: d2, multisampled: false };
        let storage = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: d2 };
        let (f16, f32x4) = (wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float);
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let lit = |rest: &[wgpu::BindGroupLayoutEntry]| [&[entry(0, uniform), entry(1, storage_ro), entry(2, storage_ro), entry(3, storage_ro), entry(4, depth)], rest].concat();
        let backend = self.grid.backend();
        let trace_bgl = layout("RtLocalLights/Trace", &lit(&[entry(5, tex), entry(6, tex), entry(7, storage(f16)), entry(8, storage(f16)), entry(9, storage(f32x4))]));
        let grid_bgl = layout("RtLocalLights/Grid", &backend.layout_entries(0, compute));
        let mut temporal = vec![entry(0, uniform), entry(4, depth)];
        temporal.extend((5..=11).map(|k| entry(k, tex)));
        temporal.extend([entry(12, storage(f16)), entry(13, storage(f16)), entry(14, storage(f32x4))]);
        let temporal_bgl = layout("RtLocalLights/Temporal", &temporal);
        let atrous_bgl = layout("RtLocalLights/Atrous", &[entry(0, uniform), entry(15, tex), entry(16, tex), entry(17, tex), entry(18, storage(f16)), entry(19, storage(f16))]);
        let mut composite: Vec<_> = (5..=11).map(|k| entry(k, tex)).collect();
        composite.push(entry(12, storage(f16)));
        let composite_bgl = layout("RtLocalLights/Composite", &lit(&composite));
        let pipeline = |label: &str, code: &str, entry_point: &str, layouts: &[&wgpu::BindGroupLayout]| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(code.into()) });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &layouts.iter().copied().map(Some).collect::<Vec<_>>(), immediate_size: 0 });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&pl), module: &module, entry_point: Some(entry_point), compilation_options: Default::default(), cache: None })
        };
        let filter = filter_wgsl();
        let trace = pipeline("RtLocalLights/Trace", &trace_wgsl(backend), "main", &[&trace_bgl, &grid_bgl]);
        let temporal = pipeline("RtLocalLights/Temporal", &filter, "temporal", &[&temporal_bgl]);
        let atrous = pipeline("RtLocalLights/Atrous", &filter, "atrous", &[&atrous_bgl]);
        let composite = pipeline("RtLocalLights/Composite", &composite_wgsl(), "main", &[&composite_bgl]);
        let uniform_buffer = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RtLocalLights/Params"),
                size: std::mem::size_of::<ParamsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let table = if self.table.is_empty() { &[[0.0f32, 1.0]][..] } else { &self.table };
        let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("RtLocalLights/Table"), contents: bytemuck::cast_slice(table), usage: wgpu::BufferUsages::STORAGE });
        self.gpu = Some(Gpu {
            params: (0..=ITERATIONS).map(|_| uniform_buffer()).collect(),
            lights: list_buffer(device, "RtLocalLights/Lights", std::mem::size_of::<LightGpu>(), 64),
            spheres: list_buffer(device, "RtLocalLights/Spheres", std::mem::size_of::<SphereGpu>(), 16),
            table,
            trace_bgl,
            grid_bgl,
            temporal_bgl,
            atrous_bgl,
            composite_bgl,
            trace,
            temporal,
            atrous,
            composite,
            grid_group: None,
            targets: None,
            backend,
        });
    }

    fn make_targets(device: &wgpu::Device, size: (u32, u32), trace_size: (u32, u32)) -> Targets {
        let texture = |label, format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: trace_size.0, height: trace_size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let (f16, f32x4) = (wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float);
        let set = |label| [texture(label, f16), texture(label, f16), texture(label, f32x4)];
        let pair = || [texture("RtLocalLights/Filtered", f16), texture("RtLocalLights/Filtered", f16)];
        Targets { size, trace_size, raw: set("RtLocalLights/Raw"), history: [set("RtLocalLights/History"), set("RtLocalLights/History")], filtered: [pair(), pair()] }
    }
}

/// A storage buffer for a list of at least `len` items of `size` bytes, some to spare.
fn list_buffer(device: &wgpu::Device, label: &str, size: usize, len: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: (size * len.next_power_of_two()) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

impl PostProcessingEffect for RtLocalLightsEffect {
    fn initialize(&mut self, _device: &wgpu::Device, _gbuffer: &GBuffer, _camera: &Camera) {}

    fn is_active(&self) -> bool {
        self.enabled && !self.lights.is_empty()
    }

    fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        gbuffer: &GBuffer,
        input: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        output: &wgpu::TextureView,
        camera: &Camera,
        width: u32,
        height: u32,
    ) {
        // made again for a grid whose backend changed (the effect's handle follows its grid)
        if self.gpu.as_ref().is_none_or(|g| g.backend != self.grid.backend()) {
            self.init_gpu(device);
            self.prev_view_proj = None;
        }
        // the hardware backend's TLAS over a rebuilt BLAS
        self.grid.prepare_trace(device, queue);
        let downscale = if self.half_resolution { 2 } else { 1 };
        let (tw, th) = (width.div_ceil(downscale), height.div_ceil(downscale));
        let gpu = self.gpu.as_mut().unwrap();
        if gpu.targets.as_ref().is_none_or(|t| t.size != (width, height) || t.trace_size != (tw, th)) {
            gpu.targets = Some(Self::make_targets(device, (width, height), (tw, th)));
            self.prev_view_proj = None;
        }
        // the lists, in buffers that grow
        if (self.lights.len() * std::mem::size_of::<LightGpu>()) as u64 > gpu.lights.size() {
            gpu.lights = list_buffer(device, "RtLocalLights/Lights", std::mem::size_of::<LightGpu>(), self.lights.len());
        }
        if (self.spheres.len() * std::mem::size_of::<SphereGpu>()) as u64 > gpu.spheres.size() {
            gpu.spheres = list_buffer(device, "RtLocalLights/Spheres", std::mem::size_of::<SphereGpu>(), self.spheres.len());
        }
        if !self.lights.is_empty() {
            queue.write_buffer(&gpu.lights, 0, bytemuck::cast_slice(&self.lights));
        }
        if !self.spheres.is_empty() {
            queue.write_buffer(&gpu.spheres, 0, bytemuck::cast_slice(&self.spheres));
        }

        let camera_frame = camera.frame();
        if self.last_camera_frame.is_some_and(|f| camera_frame != f && camera_frame != f.wrapping_add(1)) {
            self.prev_view_proj = None;
        }
        self.last_camera_frame = Some(camera_frame);
        let proj = camera.projection_matrix.to_glam();
        let view = camera.view_matrix.to_glam();
        let view_proj = proj * view;
        let mut flags = 0;
        if self.prev_view_proj.is_some() {
            flags |= FLAG_HISTORY;
        }
        if self.all_surfaces {
            flags |= FLAG_ALL_SURFACES;
        }
        let base = ParamsGpu {
            inv_proj: proj.inverse().to_cols_array(),
            inv_view: view.inverse().to_cols_array(),
            prev_view_proj: self.prev_view_proj.unwrap_or(view_proj).to_cols_array(),
            full_size: [width as f32, height as f32],
            trace_size: [tw as f32, th as f32],
            frame: self.frame,
            downscale,
            num_lights: self.lights.len() as u32,
            num_spheres: self.spheres.len() as u32,
            flags,
            rays: self.rays.clamp(1, 8),
            view: self.view as u32,
            step_width: 1,
            temporal_alpha: self.temporal_alpha.clamp(0.02, 1.0),
            max_history: self.max_history.max(1.0),
            phi_depth: self.phi_depth.max(1e-3),
            phi_normal: self.phi_normal.max(0.0),
            intensity: self.intensity.max(0.0),
            mirror: self.mirror_roughness.max(1e-3),
            phi_share: self.phi_share.max(0.0),
            pad0: 0.0,
        };
        for (k, buffer) in gpu.params.iter().enumerate() {
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&ParamsGpu { step_width: 1 << k.saturating_sub(1), ..base }));
        }

        // the grid's group, made anew when its buffers (or its acceleration structure) are
        let (bindings, generation) = self.grid.bindings();
        if gpu.grid_group.as_ref().is_none_or(|(g, _)| *g != generation) {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("RtLocalLights/Grid"), layout: &gpu.grid_bgl, entries: &bindings.entries(0) });
            gpu.grid_group = Some((generation, group));
        }
        let cur = (self.frame % 2) as usize;
        let prev = 1 - cur;
        let t = gpu.targets.as_ref().unwrap();
        let p0 = gpu.params[0].as_entire_binding();
        // the lists, the depth and the normals, which the trace and the composite both read
        let lit = [b(0, p0.clone()), b(1, gpu.lights.as_entire_binding()), b(2, gpu.spheres.as_entire_binding()), b(3, gpu.table.as_entire_binding()), b(4, tex(depth)), b(5, tex(&gbuffer.normal_view))];
        let trace_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RtLocalLights/Trace"),
            layout: &gpu.trace_bgl,
            entries: &[&lit[..], &[b(6, tex(&gbuffer.emissive_view)), b(7, tex(&t.raw[0])), b(8, tex(&t.raw[1])), b(9, tex(&t.raw[2]))]].concat(),
        });
        let temporal_group = self.bind_groups.get(device, &wgpu::BindGroupDescriptor {
            label: Some("RtLocalLights/Temporal"),
            layout: &gpu.temporal_bgl,
            entries: &[
                b(0, p0.clone()),
                b(4, tex(depth)),
                b(5, tex(&gbuffer.velocity_view)),
                b(6, tex(&t.raw[0])),
                b(7, tex(&t.raw[1])),
                b(8, tex(&t.raw[2])),
                b(9, tex(&t.history[prev][0])),
                b(10, tex(&t.history[prev][1])),
                b(11, tex(&t.history[prev][2])),
                b(12, tex(&t.history[cur][0])),
                b(13, tex(&t.history[cur][1])),
                b(14, tex(&t.history[cur][2])),
            ],
        });
        let (gx, gy) = (tw.div_ceil(8), th.div_ceil(8));
        let pass = |encoder: &mut wgpu::CommandEncoder, label: &'static str, pipeline: &wgpu::ComputePipeline, groups: &[&wgpu::BindGroup], size: (u32, u32)| {
            let stamp = crate::profiling::gpu_pass(label);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: stamp.as_ref().map(crate::profiling::PassStamp::compute) });
            pass.set_pipeline(pipeline);
            for (i, g) in groups.iter().enumerate() {
                pass.set_bind_group(i as u32, *g, &[]);
            }
            pass.dispatch_workgroups(size.0, size.1, 1);
        };
        pass(encoder, "RtLocalLights/Trace", &gpu.trace, &[&trace_group, &gpu.grid_group.as_ref().unwrap().1], (gx, gy));
        pass(encoder, "RtLocalLights/Temporal", &gpu.temporal, &[&temporal_group], (gx, gy));
        // the wavelet: from the history into the ping-pong
        let mut source: [&wgpu::TextureView; 2] = [&t.history[cur][0], &t.history[cur][1]];
        const LABELS: [&str; ITERATIONS] = ["RtLocalLights/Atrous1", "RtLocalLights/Atrous2", "RtLocalLights/Atrous3", "RtLocalLights/Atrous4"];
        for (i, label) in LABELS.iter().enumerate().take(self.iterations as usize) {
            let dst = &t.filtered[i % 2];
            let group = self.bind_groups.get(device, &wgpu::BindGroupDescriptor {
                label: Some("RtLocalLights/Atrous"),
                layout: &gpu.atrous_bgl,
                entries: &[b(0, gpu.params[i + 1].as_entire_binding()), b(15, tex(source[0])), b(16, tex(source[1])), b(17, tex(&t.history[cur][2])), b(18, tex(&dst[0])), b(19, tex(&dst[1]))],
            });
            pass(encoder, label, &gpu.atrous, &[&group], (gx, gy));
            source = [&dst[0], &dst[1]];
        }
        let composite_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RtLocalLights/Composite"),
            layout: &gpu.composite_bgl,
            entries: &[
                &lit[..],
                &[
                    b(6, tex(&gbuffer.albedo_view)),
                    b(7, tex(&gbuffer.emissive_view)),
                    b(8, tex(input)),
                    b(9, tex(source[0])),
                    b(10, tex(source[1])),
                    b(11, tex(&t.history[cur][2])),
                    b(12, tex(output)),
                ],
            ]
            .concat(),
        });
        pass(encoder, "RtLocalLights/Composite", &gpu.composite, &[&composite_group], (width.div_ceil(8), height.div_ceil(8)));
        self.frame = self.frame.wrapping_add(1);
        self.prev_view_proj = Some(view_proj);
    }

    fn resize(&mut self, _width: u32, _height: u32, _gbuffer: &GBuffer) {}

    fn destroy(&mut self) {
        self.gpu = None;
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn tex(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

fn b(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Glass bends a beam to a focus: behind the ball, at about n / (2 (n - 1)) = 1.46 radii from
    /// its centre for rays near the axis, the middle is far brighter than the open beam, the ring
    /// round it dark, and past the ball's edge the beam is as it was; no light is made.
    #[test]
    fn a_ball_of_glass_focuses_and_shades() {
        let (bins, reach) = (100, 4.0);
        let light = |z: f32| -> Vec<f32> { behind_a_ball(1.52, z, bins, reach).iter().map(|v| v[0] + v[1]).collect() };
        let focus = light(1.45);
        assert!(focus[0] > 20.0, "the focus: {}", focus[0]);
        assert!(focus[15..24].iter().all(|v| *v < 0.6), "the shadow round it: {:?}", &focus[15..24]);
        assert!(focus[30..].iter().all(|v| *v >= 1.0 && *v < 1.1), "past the ball, open but for the little its rim throws there: {:?}", &focus[30..40]);
        // the light that comes out is at most what went in (its reflections lost)
        for z in [1.1, 1.45, 2.0, 5.0] {
            let sum: f32 = behind_a_ball(1.52, z, 400, 40.0).iter().enumerate().map(|(k, v)| v[0] * (((k + 1) as f32 * 0.1).powi(2) - (k as f32 * 0.1).powi(2))).sum();
            assert!(sum > 0.7 && sum < 1.0, "{sum} of the light at {z}");
        }
    }

    #[test]
    fn the_table_is_whole_and_far_from_the_ball_open() {
        let table = sphere_table(1.52);
        assert_eq!(table.len(), TABLE_X * TABLE_Z * TABLE_BLURS.len());
        assert!(table.iter().flatten().all(|v| v.is_finite() && *v >= 0.0));
        // sharp, right under it: the edge's outside open, the inside only the glass's
        let at = |x: usize, z: usize, b: usize| table[(b * TABLE_Z + z) * TABLE_X + x];
        assert!(at(TABLE_X - 1, 6, 0)[1] > 0.99 && at(4, 6, 0)[1] < 0.01, "{:?} {:?}", at(TABLE_X - 1, 6, 0), at(4, 6, 0));
    }

    #[test]
    fn lights_pack_their_cones_and_dark_ones_are_left_out() {
        let bulb = RtLocalLight::bulb(Vec3::new(1.0, 2.0, 3.0), [4.0, 2.0, 1.0], 0.01);
        let g = LightGpu::from(&bulb);
        assert_eq!((g.position, g.color, g.radius, g.cos_outer), ([1.0, 2.0, 3.0], [4.0, 2.0, 1.0], 0.01, -2.0));
        let spot = LightGpu::from(&bulb.with_cone(Vec3::new(0.0, -3.0, 0.0), 0.3, 0.6).with_range(1.5).with_clearance(0.02));
        assert_eq!((spot.direction, spot.range, spot.clearance), ([0.0, -1.0, 0.0], 1.5, 0.02));
        assert!((spot.cos_inner - 0.3f32.cos()).abs() < 1e-6 && (spot.cos_outer - 0.6f32.cos()).abs() < 1e-6);
    }
}
