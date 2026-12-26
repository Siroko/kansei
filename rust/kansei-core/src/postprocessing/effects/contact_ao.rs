//! A stylised contact darkening over the lit image (`contact_ao.wgsl`). It began as the
//! caustics-box demo's ambient occlusion, which the showroom's room
//! (`rust/kansei-wasm/demos/motion-matching`) and the Kansei Marbles game
//! (Siroko/kansei-marbles, `crates/marble/src/render/ao.rs`, which keeps what surfaces emit out of
//! the darkening) carried on.

use bytemuck::{Pod, Zeroable};

use crate::cameras::Camera;
use crate::postprocessing::PostProcessingEffect;
use crate::renderers::GBuffer;

const CONTACT_AO_WGSL: &str = include_str!("../../shaders/contact_ao.wgsl");

/// The most samples a pixel takes.
const MAX_SAMPLES: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactAoOptions {
    /// How far the occlusion reaches, in world units: a few times the size of the creases and
    /// gaps that should darken (0.6 in a room in metres, 0.06 on a tabletop of marbles).
    /// [`ContactAoOptions::for_scale`] gives the defaults in other units.
    pub radius: f32,
    /// The exponent on the unoccluded share: 0 leaves the image as it is, higher darkens the
    /// creases harder.
    pub strength: f32,
    /// How tight the darkening hugs the contacts: the exponent on each sample's weight by its
    /// reach (0 every sample alike, higher the near ones count most).
    pub falloff: f32,
    /// Samples a pixel, 1 to 32 (the pattern turns every frame for TAA to resolve).
    pub samples: u32,
    /// How much nearer than a sample a surface must be to occlude it, as a share of `radius`.
    pub bias: f32,
    /// Find the occlusion at one pixel of each 2 x 2 (false, the default: at every one) and spread it to
    /// the others on the same surface, by depth and normal: about a third of the cost, the darkening a
    /// touch softer.
    pub half_resolution: bool,
}

impl Default for ContactAoOptions {
    /// The showroom's room, in metres: a reach of 0.6, strength 2.5, falloff 1, 12 samples and a
    /// bias of 1% of the reach.
    fn default() -> Self {
        Self { radius: 0.6, strength: 2.5, falloff: 1.0, samples: 12, bias: 0.01, half_resolution: false }
    }
}

impl ContactAoOptions {
    /// The defaults for a world of `units_per_metre` units a metre (100 in centimetres): the
    /// reach scaled, the rest as it is (the bias is a share of the reach already).
    pub fn for_scale(units_per_metre: f32) -> Self {
        let d = Self::default();
        Self { radius: d.radius * units_per_metre, ..d }
    }
}

/// `ContactAoParams` in contact_ao.wgsl (240 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactAoParams {
    view: [f32; 16],
    proj: [f32; 16],
    inv_proj: [f32; 16],
    size: [f32; 2],
    radius: f32,
    strength: f32,
    falloff: f32,
    samples: u32,
    frame: u32,
    debug: u32,
    white: f32,
    bias: f32,
    _pad: [f32; 2],
}

struct Gpu {
    params: wgpu::Buffer,
    /// at every pixel; or at half resolution, then spread
    full: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    trace: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    apply: (wgpu::ComputePipeline, wgpu::BindGroupLayout),
    /// the half resolution's shares, for an image of this size
    half: Option<((u32, u32), wgpu::TextureView)>,
}

/// Contact ambient occlusion: a game's darkening in creases and where objects meet, multiplied
/// into the lit colour. Each pixel casts a hemisphere of samples round its GBuffer normal, up to
/// [`ContactAoOptions::radius`] world units out, against the depth buffer; the share left open,
/// to the power [`ContactAoOptions::strength`], scales the light the surface reflects. What it
/// emits (the GBuffer's emissive target) keeps its glow, and the sky, glass and the fluid's
/// surface pass through.
///
/// Unlike [`super::SSAOEffect`], which takes the occluded share out of the ambient light alone
/// and goes first in the chain, this darkens all the reflected light, direct and indirect: a
/// look rather than a measure, for scenes lit mostly by direct light whose GI barely shows
/// contact. Put it after the GI, the reflections and the glass ([`crate::rt::RtReflectionsEffect`],
/// [`super::ScreenSpaceGlassEffect`]) and before the fog, the distance fade and TAA, which
/// resolves its noise. It takes one pass ("ContactAO" in the profiler), at half resolution two
/// ("ContactAO/Trace" before it).
pub struct ContactAoEffect {
    pub options: ContactAoOptions,
    /// Debug view: the occlusion alone, `debug_white` where nothing occludes, in place of the
    /// image.
    pub show_occlusion: bool,
    /// The radiance (cd/m²) the debug view shows where nothing occludes: about mid grey after
    /// the tone map at `0.5 / exposure`.
    pub debug_white: f32,
    frame: u32,
    gpu: Option<Gpu>,
    /// the bind groups its passes make from the frame's resources, kept
    bind_groups: crate::renderers::BindGroupCache,
}

impl ContactAoEffect {
    pub fn new(options: ContactAoOptions) -> Self {
        Self { bind_groups: Default::default(), options, show_occlusion: false, debug_white: 1.0, frame: 0, gpu: None }
    }

    #[cfg(test)]
    pub(crate) fn shader_source() -> &'static str {
        CONTACT_AO_WGSL
    }

    fn init_gpu(&mut self, device: &wgpu::Device) {
        let compute = wgpu::ShaderStages::COMPUTE;
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let uniform = wgpu::BindGroupLayoutEntry { binding: 0, visibility: compute, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let depth = wgpu::BindGroupLayoutEntry { binding: 1, visibility: compute, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let storage = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: compute, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: GBuffer::COLOR_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }, count: None };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ContactAO"), source: wgpu::ShaderSource::Wgsl(CONTACT_AO_WGSL.into()) });
        let pipeline = |entry: &str, last: &[wgpu::BindGroupLayoutEntry]| {
            let entries: Vec<_> = [uniform, depth, texture(2), texture(3), texture(4)].iter().chain(last).copied().collect();
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ContactAO/BGL"), entries: &entries });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("ContactAO"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("ContactAO"), layout: Some(&layout), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
            (pipeline, bgl)
        };
        let full = pipeline("main", &[texture(5), storage(6)]);
        let trace = pipeline("trace", &[storage(7)]);
        let apply = pipeline("apply", &[texture(5), storage(6), texture(8)]);
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ContactAO/Params"),
            size: std::mem::size_of::<ContactAoParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.gpu = Some(Gpu { params, full, trace, apply, half: None });
    }

    /// The parameters the shader gets for the next frame: the options clamped to what it takes.
    fn params(&self, camera: &Camera, width: u32, height: u32) -> ContactAoParams {
        let o = &self.options;
        let radius = o.radius.max(f32::MIN_POSITIVE);
        let proj = camera.projection_matrix.to_glam();
        ContactAoParams {
            view: camera.view_matrix.to_glam().to_cols_array(),
            proj: proj.to_cols_array(),
            inv_proj: proj.inverse().to_cols_array(),
            size: [width as f32, height as f32],
            radius,
            strength: o.strength.max(0.0),
            falloff: o.falloff.max(0.0),
            samples: o.samples.clamp(1, MAX_SAMPLES),
            frame: self.frame,
            debug: self.show_occlusion as u32,
            white: self.debug_white,
            bias: o.bias.max(0.0) * radius,
            _pad: [0.0; 2],
        }
    }
}

impl PostProcessingEffect for ContactAoEffect {
    fn initialize(&mut self, device: &wgpu::Device, _gbuffer: &GBuffer, _camera: &Camera) {
        if self.gpu.is_none() {
            self.init_gpu(device);
        }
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
        if self.gpu.is_none() {
            self.init_gpu(device);
        }
        self.frame = self.frame.wrapping_add(1);
        let params = self.params(camera, width, height);
        let half = self.options.half_resolution;
        let gpu = self.gpu.as_mut().unwrap();
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));
        let half_size = (width.div_ceil(2), height.div_ceil(2));
        if !half {
            gpu.half = None;
        } else if gpu.half.as_ref().is_none_or(|h| h.0 != (width, height)) {
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("ContactAO/Half"),
                    size: wgpu::Extent3d { width: half_size.0, height: half_size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: GBuffer::COLOR_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            gpu.half = Some(((width, height), view));
        }
        let bind_groups = &mut self.bind_groups;
        let mut pass = |label: &'static str, (pipeline, bgl): &(wgpu::ComputePipeline, wgpu::BindGroupLayout), last: &[(u32, &wgpu::TextureView)], size: (u32, u32)| {
            let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: gpu.params.as_entire_binding() }];
            let shared = [(1, depth), (2, &gbuffer.normal_view), (3, &gbuffer.albedo_view), (4, &gbuffer.emissive_view)];
            entries.extend(shared.iter().chain(last).map(|&(binding, view)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }));
            let group = bind_groups.get(device, &wgpu::BindGroupDescriptor { label: Some("ContactAO/BindGroup"), layout: bgl, entries: &entries });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: crate::profiling::gpu_pass(label).as_ref().map(crate::profiling::PassStamp::compute) });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
        };
        match &gpu.half {
            Some((_, shares)) => {
                pass("ContactAO/Trace", &gpu.trace, &[(7, shares)], half_size);
                pass("ContactAO", &gpu.apply, &[(5, input), (6, output), (8, shares)], (width, height));
            }
            None => pass("ContactAO", &gpu.full, &[(5, input), (6, output)], (width, height)),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader parses and validates with naga, and its ContactAoParams is the 240 bytes the
    /// effect writes.
    #[test]
    fn shaders_validate_and_the_params_match() {
        let code = ContactAoEffect::shader_source();
        let module = naga::front::wgsl::parse_str(code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
        let span = module
            .types
            .iter()
            .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
                (Some(n), naga::TypeInner::Struct { span, .. }) if n == "ContactAoParams" => Some(*span as usize),
                _ => None,
            })
            .unwrap();
        assert_eq!(span, std::mem::size_of::<ContactAoParams>());
        assert_eq!(std::mem::size_of::<ContactAoParams>(), 240);
    }

    /// The defaults are the showroom's, `for_scale` scales only the reach, and the parameters
    /// clamp to what the shader takes, the bias following the reach.
    #[test]
    fn defaults_scale_and_clamp() {
        let d = ContactAoOptions::default();
        assert_eq!(d, ContactAoOptions { radius: 0.6, strength: 2.5, falloff: 1.0, samples: 12, bias: 0.01, half_resolution: false });
        let cm = ContactAoOptions::for_scale(100.0);
        assert!((cm.radius - 60.0).abs() < 1e-4);
        assert_eq!(ContactAoOptions { radius: d.radius, ..cm }, d);

        let mut camera = Camera::new(45.0, 0.1, 100.0, 1.0);
        camera.update_projection_matrix();
        let mut effect = ContactAoEffect::new(ContactAoOptions { radius: 0.06, strength: -1.0, falloff: -2.0, samples: 0, bias: 0.01, ..d });
        let p = effect.params(&camera, 64, 32);
        assert_eq!((p.size, p.strength, p.falloff, p.samples, p.debug), ([64.0, 32.0], 0.0, 0.0, 1, 0));
        assert!((p.bias - 0.0006).abs() < 1e-7);
        effect.options.samples = 100;
        effect.options.radius = 0.0;
        effect.show_occlusion = true;
        let p = effect.params(&camera, 64, 32);
        assert_eq!((p.samples, p.debug), (MAX_SAMPLES, 1));
        assert!(p.radius > 0.0);
    }
}
